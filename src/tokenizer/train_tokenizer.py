"""Train separate English and Spanish Byte-Pair Encoding tokenizers."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer


SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load project configuration from YAML."""
    with Path(config_path).open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def read_training_sentences(
    train_path: str | Path,
    language_field: str,
) -> Iterator[str]:
    """Read one language column only from the training JSONL split."""
    with Path(train_path).open("r", encoding="utf-8") as input_file:
        for line in input_file:
            record = json.loads(line)
            sentence = record.get(language_field)
            if isinstance(sentence, str) and sentence.strip():
                yield sentence.strip()


def train_bpe_tokenizer(
    sentences: Iterable[str],
    vocab_size: int,
    output_path: str | Path,
) -> tuple[Tokenizer, dict[str, int]]:
    """Train a BPE tokenizer and save it to a local JSON file."""
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        show_progress=False,
    )
    tokenizer.train_from_iterator(sentences, trainer=trainer)

    special_ids = {
        token: tokenizer.token_to_id(token)
        for token in SPECIAL_TOKENS
    }
    invalid_ids = {
        token: token_id
        for token, token_id in special_ids.items()
        if token_id is None or token_id < 0
    }
    if invalid_ids:
        raise RuntimeError(f"Invalid special-token IDs: {invalid_ids}")

    destination = Path(output_path)
    destination.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(destination / "tokenizer.json"))
    return tokenizer, {token: int(token_id) for token, token_id in special_ids.items()}


def train_project_tokenizers(
    config_path: str | Path = "configs/config.yaml",
    train_path: str | Path = "data/processed/train.jsonl",
    output_dir: str | Path = "models/tokenizers",
) -> dict[str, dict[str, int]]:
    """Train English and Spanish tokenizers exclusively from the training split."""
    config = load_config(config_path)
    vocab_size = int(config["data"]["tokenizer_vocab_size"])
    base_output = Path(output_dir)

    english_ids = train_bpe_tokenizer(
        read_training_sentences(train_path, "en"),
        vocab_size,
        base_output / "en",
    )[1]
    spanish_ids = train_bpe_tokenizer(
        read_training_sentences(train_path, "es"),
        vocab_size,
        base_output / "es",
    )[1]

    print(f"Trained English tokenizer: {base_output / 'en' / 'tokenizer.json'}")
    print(f"Special-token IDs: {english_ids}")
    print(f"Trained Spanish tokenizer: {base_output / 'es' / 'tokenizer.json'}")
    print(f"Special-token IDs: {spanish_ids}")
    return {"en": english_ids, "es": spanish_ids}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train separate English and Spanish BPE tokenizers."
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--train-file", default="data/processed/train.jsonl")
    parser.add_argument("--output-dir", default="models/tokenizers")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    train_project_tokenizers(
        arguments.config,
        arguments.train_file,
        arguments.output_dir,
    )
