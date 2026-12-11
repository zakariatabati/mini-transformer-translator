import json

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.training.loss import TranslationLoss
from src.training.train import (
    TranslationCollator,
    TranslationDataset,
)
from src.training.trainer import Trainer
from src.tokenizer.train_tokenizer import train_bpe_tokenizer
from src.tokenizer.tokenizer_manager import TokenizerManager


def test_collator_pads_languages_separately_and_shifts_target():
    collator = TranslationCollator(source_pad_id=8, target_pad_id=9)
    batch = collator(
        [
            ([2, 4, 3], [2, 5, 6, 3]),
            ([2, 3], [2, 7, 3]),
        ]
    )

    assert batch["source"].tolist() == [[2, 4, 3], [2, 3, 8]]
    assert batch["target_input"].tolist() == [[2, 5, 6], [2, 7, 3]]
    assert batch["target_labels"].tolist() == [[5, 6, 3], [7, 3, 9]]
    assert batch["source_pad_id"] == 8


def test_translation_dataset_adds_boundaries_and_preserves_eos_when_truncated(tmp_path):
    en_dir = tmp_path / "en"
    es_dir = tmp_path / "es"
    train_bpe_tokenizer(
        ["one two three four five", "another English sentence"],
        40,
        en_dir,
    )
    train_bpe_tokenizer(
        ["uno dos tres cuatro cinco", "otra frase española"],
        40,
        es_dir,
    )
    data_path = tmp_path / "train.jsonl"
    data_path.write_text(
        json.dumps({"en": "one two three four five", "es": "uno dos tres cuatro cinco"}),
        encoding="utf-8",
    )
    dataset = TranslationDataset(
        data_path,
        TokenizerManager(en_dir / "tokenizer.json"),
        TokenizerManager(es_dir / "tokenizer.json"),
        max_sequence_length=4,
    )

    source_ids, target_ids = dataset[0]

    assert len(source_ids) == len(target_ids) == 4
    assert source_ids[0] == dataset.source_tokenizer.bos_id
    assert source_ids[-1] == dataset.source_tokenizer.eos_id
    assert target_ids[-1] == dataset.target_tokenizer.eos_id


def test_translation_loss_ignores_padding_labels():
    criterion = TranslationLoss(pad_id=0)
    logits = torch.tensor(
        [[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [100.0, -100.0, -100.0]]]
    )
    labels = torch.tensor([[0, 1, 0]])
    expected = nn.functional.cross_entropy(logits[:, 1, :], labels[:, 1])

    loss = criterion(logits, labels)

    assert torch.allclose(loss, expected)


class TinyTranslationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(12, 8)
        self.projection = nn.Linear(8, 12)

    def forward(self, src, tgt, src_mask=None):
        return self.projection(self.embedding(tgt))


def test_trainer_runs_epoch_and_saves_best_checkpoint(tmp_path):
    collator = TranslationCollator(source_pad_id=0, target_pad_id=0)
    data = [
        ([2, 4, 3], [2, 5, 3]),
        ([2, 6, 3], [2, 7, 3]),
    ]
    loader = DataLoader(data, batch_size=2, collate_fn=collator)
    model = TinyTranslationModel()
    trainer = Trainer(
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=0.001),
        criterion=TranslationLoss(pad_id=0),
        device=torch.device("cpu"),
        pad_id=0,
        gradient_clip_norm=1.0,
        checkpoint_dir=tmp_path,
        config={"test": True},
    )

    history = trainer.fit(loader, loader, epochs=1)

    assert len(history["train_loss"]) == len(history["validation_loss"]) == 1
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "latest.pt").is_file()
    assert (tmp_path / "history.json").is_file()
