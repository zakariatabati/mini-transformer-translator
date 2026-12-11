"""Run training with command-line model and optimizer overrides."""

from __future__ import annotations

import argparse

from src.training.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--tokenizer-dir", default="models/tokenizers")
    parser.add_argument("--checkpoint-dir", default="checkpoints/experiment")
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--num-heads", type=int)
    parser.add_argument("--d-ff", type=int)
    parser.add_argument("--encoder-layers", type=int)
    parser.add_argument("--decoder-layers", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()

    model_overrides = {
        key: value
        for key, value in {
            "d_model": args.d_model,
            "num_heads": args.num_heads,
            "d_ff": args.d_ff,
            "encoder_layers": args.encoder_layers,
            "decoder_layers": args.decoder_layers,
            "dropout": args.dropout,
        }.items()
        if value is not None
    }
    training_overrides = {
        key: value
        for key, value in {
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
        }.items()
        if value is not None
    }
    overrides = {}
    if model_overrides:
        overrides["model"] = model_overrides
    if training_overrides:
        overrides["training"] = training_overrides

    train(
        config_path=args.config,
        data_dir=args.data_dir,
        tokenizer_dir=args.tokenizer_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        config_overrides=overrides,
    )


if __name__ == "__main__":
    main()
