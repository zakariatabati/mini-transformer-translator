"""Training and validation loops for the translation Transformer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.training.loss import TranslationLoss


class Trainer:
    """Run epochs, clip gradients, and persist latest/best checkpoints."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: TranslationLoss,
        device: torch.device,
        pad_id: int,
        gradient_clip_norm: float,
        checkpoint_dir: str | Path,
        config: dict[str, Any],
    ) -> None:
        if gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive")

        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.pad_id = pad_id
        self.gradient_clip_norm = gradient_clip_norm
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "validation_loss": [],
        }
        self.best_validation_loss = float("inf")

    def _run_epoch(self, loader: DataLoader, training: bool) -> float:
        self.model.train(training)
        total_loss = 0.0
        total_tokens = 0
        phase = "train" if training else "validation"
        progress = tqdm(loader, desc=phase, leave=False)

        for batch in progress:
            source = batch["source"].to(self.device)
            target_input = batch["target_input"].to(self.device)
            target_labels = batch["target_labels"].to(self.device)
            source_padding_mask = source.eq(batch["source_pad_id"])

            if training:
                self.optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(training):
                logits = self.model(
                    source,
                    target_input,
                    src_mask=source_padding_mask,
                )
                loss = self.criterion(logits, target_labels)

                if training:
                    loss.backward()
                    clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
                    self.optimizer.step()

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {phase} loss encountered")

            token_count = int(target_labels.ne(self.pad_id).sum().item())
            total_loss += loss.item() * token_count
            total_tokens += token_count
            progress.set_postfix(loss=f"{loss.item():.4f}")

        if total_tokens == 0:
            raise ValueError(f"{phase} loader produced no non-padding target tokens")
        return total_loss / total_tokens

    def train_epoch(self, loader: DataLoader) -> float:
        """Run one training epoch and return the token-weighted mean loss."""
        return self._run_epoch(loader, training=True)

    def validate_epoch(self, loader: DataLoader) -> float:
        """Run one validation epoch without computing gradients."""
        with torch.no_grad():
            return self._run_epoch(loader, training=False)

    def _save_checkpoint(self, path: Path, epoch: int, validation_loss: float) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "validation_loss": validation_loss,
                "config": self.config,
            },
            path,
        )

    def fit(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        epochs: int,
    ) -> dict[str, list[float]]:
        """Train for the requested epochs and save history and checkpoints."""
        if epochs <= 0:
            raise ValueError("epochs must be positive")

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            validation_loss = self.validate_epoch(validation_loader)
            self.history["train_loss"].append(train_loss)
            self.history["validation_loss"].append(validation_loss)

            self._save_checkpoint(
                self.checkpoint_dir / "latest.pt",
                epoch,
                validation_loss,
            )
            if validation_loss < self.best_validation_loss:
                self.best_validation_loss = validation_loss
                self._save_checkpoint(
                    self.checkpoint_dir / "best.pt",
                    epoch,
                    validation_loss,
                )

            with (self.checkpoint_dir / "history.json").open(
                "w",
                encoding="utf-8",
            ) as history_file:
                json.dump(self.history, history_file, indent=2)

            print(
                f"Epoch {epoch}/{epochs} — "
                f"train loss: {train_loss:.4f}, "
                f"validation loss: {validation_loss:.4f}"
            )

        return self.history
