"""Greedy autoregressive inference for the English-to-Spanish Transformer."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn
import yaml

from src.models.transformer import Transformer
from src.tokenizer.tokenizer_manager import TokenizerManager
from src.training.train import resolve_device


class Translator:
    """Translate sentences using a loaded Transformer and language tokenizers."""

    def __init__(
        self,
        model: nn.Module,
        source_tokenizer: TokenizerManager,
        target_tokenizer: TokenizerManager,
        device: torch.device,
        max_sequence_length: int,
    ) -> None:
        if max_sequence_length < 2:
            raise ValueError("max_sequence_length must be at least 2")
        self.model = model.to(device)
        self.model.eval()
        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer
        self.device = device
        self.max_sequence_length = max_sequence_length

    @torch.no_grad()
    def translate_batch(self, source_ids: Tensor) -> list[str]:
        """Greedily decode a batch of padded English token-ID sequences."""
        if source_ids.ndim != 2:
            raise ValueError("source_ids must have shape [batch, source_length]")
        source_ids = source_ids.to(self.device)
        source_padding_mask = source_ids.eq(self.source_tokenizer.pad_id)

        generated = torch.full(
            (source_ids.size(0), 1),
            fill_value=self.target_tokenizer.bos_id,
            dtype=torch.long,
            device=self.device,
        )
        finished = torch.zeros(source_ids.size(0), dtype=torch.bool, device=self.device)

        for _ in range(self.max_sequence_length - 1):
            output = self.model(
                source_ids,
                generated,
                src_mask=source_padding_mask,
            )
            if not isinstance(output, Tensor):
                raise TypeError("model must return logits when attention is not requested")

            next_ids = output[:, -1, :].argmax(dim=-1)
            next_ids = torch.where(
                finished,
                torch.full_like(next_ids, self.target_tokenizer.pad_id),
                next_ids,
            )
            generated = torch.cat((generated, next_ids.unsqueeze(1)), dim=1)
            finished |= next_ids.eq(self.target_tokenizer.eos_id)
            if bool(finished.all()):
                break

        return [
            self.target_tokenizer.decode(
                sequence[1:].tolist(),
                skip_special_tokens=True,
            )
            for sequence in generated
        ]

    @torch.no_grad()
    def translate(self, sentence: str) -> str:
        """Translate one English sentence with greedy autoregressive decoding."""
        source_ids = self.source_tokenizer.encode(sentence)
        if len(source_ids) > self.max_sequence_length:
            source_ids = source_ids[: self.max_sequence_length - 1]
            source_ids.append(self.source_tokenizer.eos_id)
        source_tensor = torch.tensor([source_ids], dtype=torch.long)
        return self.translate_batch(source_tensor)[0]


def load_trained_model(
    config_path: str | Path = "configs/config.yaml",
    checkpoint_path: str | Path = "checkpoints/best.pt",
    tokenizer_dir: str | Path = "models/tokenizers",
    device: torch.device | None = None,
) -> tuple[Transformer, TokenizerManager, TokenizerManager, torch.device, dict]:
    """Load configuration, both tokenizers, and the best model checkpoint."""
    config_file = Path(config_path)
    if not config_file.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")
    with config_file.open("r", encoding="utf-8") as input_file:
        config = yaml.safe_load(input_file)

    selected_device = device or resolve_device(str(config.get("device", "auto")))
    source_tokenizer = TokenizerManager(
        Path(tokenizer_dir) / "en" / "tokenizer.json"
    )
    target_tokenizer = TokenizerManager(
        Path(tokenizer_dir) / "es" / "tokenizer.json"
    )
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.is_file():
        raise FileNotFoundError(
            f"Best model checkpoint not found: {checkpoint_file}. "
            "Train the model first with `python -m src.training.train`."
        )

    try:
        checkpoint = torch.load(
            checkpoint_file,
            map_location=selected_device,
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_file, map_location=selected_device)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid model checkpoint format: {checkpoint_file}")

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
    ).to(selected_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, source_tokenizer, target_tokenizer, selected_device, config


_default_translator: Translator | None = None


def translate(sentence: str) -> str:
    """Translate using the default best checkpoint and cache the loaded model."""
    global _default_translator
    if _default_translator is None:
        model, source_tokenizer, target_tokenizer, device, config = load_trained_model()
        _default_translator = Translator(
            model,
            source_tokenizer,
            target_tokenizer,
            device,
            max_sequence_length=int(config["data"]["max_sequence_length"]),
        )
    return _default_translator.translate(sentence)


if __name__ == "__main__":
    print(translate("I love machine learning."))
