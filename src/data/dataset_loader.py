"""Load the OPUS Books English-Spanish dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml
from datasets import load_dataset

from src.data.preprocessing import (
    clean_sentence_pairs,
    print_dataset_statistics,
    save_splits,
    split_sentence_pairs,
)


DEFAULT_DATASET_ID = "Helsinki-NLP/opus_books"
DEFAULT_CONFIG = "en-es"
COMPATIBLE_ALTERNATIVE = "Helsinki-NLP/opus-100 (configuration: en-es)"


class DatasetUnavailableError(RuntimeError):
    """Raised when the requested Hugging Face dataset or configuration is unavailable."""


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load project configuration from YAML."""
    with Path(config_path).open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def extract_sentence_pairs(
    records: Iterable[Mapping[str, Any]],
) -> list[tuple[str, str]]:
    """Extract English-Spanish pairs from the OPUS translation field."""
    pairs: list[tuple[str, str]] = []

    for record in records:
        translation = record.get("translation")
        if not isinstance(translation, Mapping):
            continue

        english = translation.get("en")
        spanish = translation.get("es")
        if isinstance(english, str) and isinstance(spanish, str):
            pairs.append((english, spanish))

    return pairs


def load_opus_books(
    dataset_id: str = DEFAULT_DATASET_ID,
    config: str = DEFAULT_CONFIG,
) -> tuple[list[tuple[str, str]], Any]:
    """Load OPUS Books and return sentence pairs plus dataset metadata."""
    try:
        dataset = load_dataset(dataset_id, config)
    except Exception as exc:
        raise DatasetUnavailableError(
            f"Could not load dataset '{dataset_id}' with configuration '{config}'. "
            f"A compatible alternative is {COMPATIBLE_ALTERNATIVE}. "
            f"Original error: {exc}"
        ) from exc

    available_splits = list(dataset.keys())
    if "train" not in dataset:
        raise DatasetUnavailableError(
            f"Dataset '{dataset_id}/{config}' has no train split. "
            f"Available splits: {available_splits}. "
            f"A compatible alternative is {COMPATIBLE_ALTERNATIVE}."
        )

    train_split = dataset["train"]
    features = getattr(train_split, "features", None)
    if features is None or "translation" not in features:
        raise DatasetUnavailableError(
            f"Dataset '{dataset_id}/{config}' does not expose the expected "
            "'translation' field. Available fields: "
            f"{list(features) if features is not None else 'unknown'}."
        )

    pairs = extract_sentence_pairs(train_split)
    print(
        f"Loaded dataset: {dataset_id}/{config}\n"
        f"Available splits: {available_splits}\n"
        f"Translation fields: en, es\n"
        f"Raw train pairs: {len(pairs)}"
    )
    return pairs, train_split.features


def prepare_dataset(
    config_path: str | Path = "configs/config.yaml",
    output_dir: str | Path = "data/processed",
) -> dict[str, list[tuple[str, str]]]:
    """Load, clean, split, save, and summarize the OPUS Books dataset."""
    config = load_config(config_path)
    seed = int(config["seed"])
    data_config = config["data"]

    pairs, _ = load_opus_books()
    cleaned_pairs = clean_sentence_pairs(pairs)
    splits = split_sentence_pairs(
        cleaned_pairs,
        seed=seed,
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        test_ratio=float(data_config["test_ratio"]),
    )
    save_splits(splits, output_dir)
    print_dataset_statistics(splits)
    return splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the OPUS Books English-Spanish dataset."
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output-dir", default="data/processed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset(args.config, args.output_dir)
