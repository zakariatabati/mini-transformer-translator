"""Plot training and validation loss recorded by the trainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot_training_history(
    history_path: str | Path = "checkpoints/history.json",
    output_path: str | Path = "logs/training_loss.png",
) -> Path:
    """Create and save a training/validation loss chart."""
    history_file = Path(history_path)
    if not history_file.is_file():
        raise FileNotFoundError(f"Training history not found: {history_file}")
    with history_file.open("r", encoding="utf-8") as input_file:
        history = json.load(input_file)

    train_loss = history.get("train_loss", [])
    validation_loss = history.get("validation_loss", [])
    if not train_loss or not validation_loss:
        raise ValueError("Training history must contain train_loss and validation_loss")
    if len(train_loss) != len(validation_loss):
        raise ValueError("Training and validation history lengths do not match")

    epochs = range(1, len(train_loss) + 1)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(epochs, train_loss, marker="o", label="Training loss")
    axis.plot(epochs, validation_loss, marker="o", label="Validation loss")
    axis.set(title="Training and Validation Loss", xlabel="Epoch", ylabel="Loss")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    print(f"Saved loss plot to {destination}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", default="checkpoints/history.json")
    parser.add_argument("--output", default="logs/training_loss.png")
    args = parser.parse_args()
    plot_training_history(args.history, args.output)


if __name__ == "__main__":
    main()
