"""Command-line entry point for training the English-Spanish Transformer."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.models.transformer import Transformer
from src.tokenizer.tokenizer_manager import TokenizerManager
from src.training.loss import TranslationLoss
from src.training.trainer import Trainer


class TranslationDataset(Dataset[tuple[list[int], list[int]]]):
    """Read parallel JSONL sentences and tokenize them on demand."""

    def __init__(
        self,
        jsonl_path: str | Path,
        source_tokenizer: TokenizerManager,
        target_tokenizer: TokenizerManager,
        max_sequence_length: int,
    ) -> None:
        if max_sequence_length < 2:
            raise ValueError("max_sequence_length must be at least 2 for BOS and EOS")

        self.path = Path(jsonl_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Processed dataset split not found: {self.path}")

        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer
        self.max_sequence_length = max_sequence_length
        self.records: list[dict[str, str]] = []

        with self.path.open("r", encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                record = json.loads(line)
                if not isinstance(record.get("en"), str) or not isinstance(
                    record.get("es"), str
                ):
                    raise ValueError(
                        f"Invalid en/es fields in {self.path} at line {line_number}"
                    )
                self.records.append(record)

        if not self.records:
            raise ValueError(f"Processed dataset split is empty: {self.path}")

    def __len__(self) -> int:
        return len(self.records)

    def _encode_truncated(
        self,
        sentence: str,
        tokenizer: TokenizerManager,
    ) -> list[int]:
        token_ids = tokenizer.encode(sentence)
        if len(token_ids) > self.max_sequence_length:
            token_ids = token_ids[: self.max_sequence_length - 1]
            token_ids.append(tokenizer.eos_id)
        return token_ids

    def __getitem__(self, index: int) -> tuple[list[int], list[int]]:
        record = self.records[index]
        source_ids = self._encode_truncated(record["en"], self.source_tokenizer)
        target_ids = self._encode_truncated(record["es"], self.target_tokenizer)
        return source_ids, target_ids


class TranslationCollator:
    """Pad language sequences and shift Spanish targets for teacher forcing."""

    def __init__(self, source_pad_id: int, target_pad_id: int) -> None:
        self.source_pad_id = source_pad_id
        self.target_pad_id = target_pad_id

    def __call__(
        self,
        examples: list[tuple[list[int], list[int]]],
    ) -> dict[str, torch.Tensor | int]:
        if not examples:
            raise ValueError("Cannot collate an empty batch")

        source_sequences = [
            torch.tensor(source, dtype=torch.long) for source, _ in examples
        ]
        target_sequences = [
            torch.tensor(target, dtype=torch.long) for _, target in examples
        ]
        source_batch = pad_sequence(
            source_sequences,
            batch_first=True,
            padding_value=self.source_pad_id,
        )
        target_batch = pad_sequence(
            target_sequences,
            batch_first=True,
            padding_value=self.target_pad_id,
        )

        return {
            "source": source_batch,
            "target_input": target_batch[:, :-1],
            "target_labels": target_batch[:, 1:],
            "source_pad_id": self.source_pad_id,
        }


def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_setting: str) -> torch.device:
    if device_setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_setting)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def build_dataloaders(
    config: dict[str, Any],
    data_dir: str | Path,
    tokenizer_dir: str | Path,
) -> tuple[DataLoader, DataLoader, TokenizerManager, TokenizerManager]:
    """Load tokenizers and construct the training/validation data loaders."""
    data_path = Path(data_dir)
    tokenizer_path = Path(tokenizer_dir)
    source_tokenizer = TokenizerManager(
        tokenizer_path / "en" / "tokenizer.json"
    )
    target_tokenizer = TokenizerManager(
        tokenizer_path / "es" / "tokenizer.json"
    )
    max_length = int(config["data"]["max_sequence_length"])
    collator = TranslationCollator(
        source_pad_id=source_tokenizer.pad_id,
        target_pad_id=target_tokenizer.pad_id,
    )
    train_dataset = TranslationDataset(
        data_path / "train.jsonl",
        source_tokenizer,
        target_tokenizer,
        max_length,
    )
    validation_dataset = TranslationDataset(
        data_path / "validation.jsonl",
        source_tokenizer,
        target_tokenizer,
        max_length,
    )

    generator = torch.Generator()
    generator.manual_seed(int(config["seed"]))
    batch_size = int(config["training"]["batch_size"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    return train_loader, validation_loader, source_tokenizer, target_tokenizer


def train(
    config_path: str | Path = "configs/config.yaml",
    data_dir: str | Path = "data/processed",
    tokenizer_dir: str | Path = "models/tokenizers",
    checkpoint_dir: str | Path = "checkpoints",
    epochs: int | None = None,
    config_overrides: dict[str, dict[str, int | float]] | None = None,
) -> dict[str, list[float]]:
    """Construct the configured model and run training/validation."""
    config = load_config(config_path)
    if config_overrides:
        allowed_overrides = {
            "model": {
                "d_model",
                "num_heads",
                "d_ff",
                "encoder_layers",
                "decoder_layers",
                "dropout",
            },
            "training": {"batch_size", "learning_rate", "epochs"},
        }
        for section, values in config_overrides.items():
            if section not in allowed_overrides:
                raise ValueError(f"Unsupported configuration override section: {section}")
            for key, value in values.items():
                if key not in allowed_overrides[section]:
                    raise ValueError(f"Unsupported configuration override: {section}.{key}")
                config[section][key] = value
    set_random_seed(int(config["seed"]))
    device = resolve_device(str(config.get("device", "auto")))
    train_loader, validation_loader, source_tokenizer, target_tokenizer = (
        build_dataloaders(config, data_dir, tokenizer_dir)
    )

    model_config = config["model"]
    model = Transformer(
        src_vocab_size=source_tokenizer.tokenizer.get_vocab_size(),
        tgt_vocab_size=target_tokenizer.tokenizer.get_vocab_size(),
        d_model=int(model_config["d_model"]),
        num_heads=int(model_config["num_heads"]),
        d_ff=int(model_config["d_ff"]),
        encoder_layers=int(model_config["encoder_layers"]),
        decoder_layers=int(model_config["decoder_layers"]),
        max_sequence_length=int(config["data"]["max_sequence_length"]),
        dropout=float(model_config["dropout"]),
        src_pad_id=source_tokenizer.pad_id,
        tgt_pad_id=target_tokenizer.pad_id,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
    )
    criterion = TranslationLoss(pad_id=target_tokenizer.pad_id)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        pad_id=target_tokenizer.pad_id,
        gradient_clip_norm=float(config["training"]["gradient_clip_norm"]),
        checkpoint_dir=checkpoint_dir,
        config=config,
    )
    num_epochs = int(epochs if epochs is not None else config["training"]["epochs"])
    print(f"Training on {device} for {num_epochs} epochs")
    return trainer.fit(train_loader, validation_loader, num_epochs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the English-to-Spanish Transformer."
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--tokenizer-dir", default="models/tokenizers")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        config_path=args.config,
        data_dir=args.data_dir,
        tokenizer_dir=args.tokenizer_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
    )
