"""Cleaning, splitting, saving, and reporting utilities for sentence pairs."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Iterable


SplitName = str
SentencePair = tuple[str, str]


def clean_sentence_pairs(pairs: Iterable[SentencePair]) -> list[SentencePair]:
    """Remove empty, invalid, and exact duplicate English-Spanish pairs."""
    cleaned: list[SentencePair] = []
    seen: set[SentencePair] = set()

    for english, spanish in pairs:
        if not isinstance(english, str) or not isinstance(spanish, str):
            continue

        english = english.strip()
        spanish = spanish.strip()
        if not english or not spanish:
            continue
        if "\x00" in english or "\x00" in spanish:
            continue

        pair = (english, spanish)
        if pair in seen:
            continue

        seen.add(pair)
        cleaned.append(pair)

    return cleaned


def split_sentence_pairs(
    pairs: Sequence[SentencePair],
    seed: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
) -> dict[SplitName, list[SentencePair]]:
    """Shuffle once and partition pairs reproducibly without replacement."""
    ratios = (train_ratio, validation_ratio, test_ratio)
    if any(ratio < 0.0 for ratio in ratios) or abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("Train, validation, and test ratios must be non-negative and sum to 1.")
    if not pairs:
        raise ValueError("Cannot split an empty sentence-pair dataset.")

    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)

    train_end = int(len(shuffled) * train_ratio)
    validation_end = train_end + int(len(shuffled) * validation_ratio)
    train = shuffled[:train_end]
    validation = shuffled[train_end:validation_end]
    test = shuffled[validation_end:]

    if not train or not validation or not test:
        raise ValueError("Split ratios produced an empty split; use a larger dataset.")

    return {
        "train": train,
        "validation": validation,
        "test": test,
    }


def save_splits(
    splits: Mapping[SplitName, Sequence[SentencePair]],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save each split as one JSON object per line."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    for split_name, pairs in splits.items():
        path = destination / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as output_file:
            for english, spanish in pairs:
                json.dump(
                    {"en": english, "es": spanish},
                    output_file,
                    ensure_ascii=False,
                )
                output_file.write("\n")
        paths[split_name] = path

    print("Saved processed splits:")
    for split_name, path in paths.items():
        print(f"  {split_name}: {path}")
    return paths


def sentence_word_lengths(pairs: Sequence[SentencePair]) -> tuple[list[int], list[int]]:
    """Count words as whitespace-separated tokens for English and Spanish."""
    english_lengths = [len(english.split()) for english, _ in pairs]
    spanish_lengths = [len(spanish.split()) for _, spanish in pairs]
    return english_lengths, spanish_lengths


def print_dataset_statistics(splits: Mapping[SplitName, Sequence[SentencePair]]) -> None:
    """Print counts, sentence-length statistics, and example translations."""
    all_pairs = [pair for pairs in splits.values() for pair in pairs]
    english_lengths, spanish_lengths = sentence_word_lengths(all_pairs)

    print("\nDataset statistics:")
    print(f"  Number of sentence pairs: {len(all_pairs)}")
    print(f"  Average English sentence length: {sum(english_lengths) / len(english_lengths):.2f} words")
    print(f"  Average Spanish sentence length: {sum(spanish_lengths) / len(spanish_lengths):.2f} words")
    print(f"  Maximum English sentence length: {max(english_lengths)} words")
    print(f"  Maximum Spanish sentence length: {max(spanish_lengths)} words")

    for split_name in ("train", "validation", "test"):
        pairs = splits[split_name]
        print(f"  {split_name.capitalize()} pairs: {len(pairs)}")

    print("\n  Example translations:")
    for english, spanish in all_pairs[:5]:
        print(f"    EN: {english}")
        print(f"    ES: {spanish}")
