"""Held-out test evaluation with corpus-level SacreBLEU."""

from __future__ import annotations

import argparse
from pathlib import Path

from sacrebleu import corpus_bleu
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.inference.translate import Translator, load_trained_model
from src.training.train import TranslationCollator, TranslationDataset


def evaluate(
    config_path: str | Path = "configs/config.yaml",
    checkpoint_path: str | Path = "checkpoints/best.pt",
    data_dir: str | Path = "data/processed",
    tokenizer_dir: str | Path = "models/tokenizers",
    device=None,
    num_examples: int = 5,
) -> float:
    """Evaluate the best checkpoint against the held-out test split."""
    model, source_tokenizer, target_tokenizer, selected_device, config = (
        load_trained_model(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            tokenizer_dir=tokenizer_dir,
            device=device,
        )
    )
    if num_examples < 0:
        raise ValueError("num_examples must not be negative")

    dataset = TranslationDataset(
        Path(data_dir) / "test.jsonl",
        source_tokenizer,
        target_tokenizer,
        max_sequence_length=int(config["data"]["max_sequence_length"]),
    )
    collator = TranslationCollator(
        source_pad_id=source_tokenizer.pad_id,
        target_pad_id=target_tokenizer.pad_id,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        collate_fn=collator,
    )
    translator = Translator(
        model,
        source_tokenizer,
        target_tokenizer,
        selected_device,
        max_sequence_length=int(config["data"]["max_sequence_length"]),
    )

    predictions: list[str] = []
    references: list[str] = []
    sample_count = 0
    for batch in tqdm(loader, desc="test", leave=False):
        batch_predictions = translator.translate_batch(batch["source"])
        labels = batch["target_labels"]
        batch_references = [
            target_tokenizer.decode(
                [
                    token_id
                    for token_id in row.tolist()
                    if token_id != target_tokenizer.pad_id
                ],
                skip_special_tokens=True,
            )
            for row in labels
        ]

        predictions.extend(batch_predictions)
        references.extend(batch_references)

        for index, prediction in enumerate(batch_predictions):
            if sample_count >= num_examples:
                break
            source_ids = batch["source"][index].tolist()
            source = source_tokenizer.decode(
                [
                    token_id
                    for token_id in source_ids
                    if token_id != source_tokenizer.pad_id
                ],
                skip_special_tokens=True,
            )
            print(f"\nSource: {source}")
            print(f"Reference: {batch_references[index]}")
            print(f"Prediction: {prediction}")
            sample_count += 1

    score = corpus_bleu(predictions, [references])
    print(f"\nTest corpus BLEU: {score.score:.2f}")
    return float(score.score)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the best checkpoint on the held-out test data."
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--tokenizer-dir", default="models/tokenizers")
    parser.add_argument("--examples", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        tokenizer_dir=args.tokenizer_dir,
        num_examples=args.examples,
    )
