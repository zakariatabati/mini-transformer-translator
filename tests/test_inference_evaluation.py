import json

import torch
import yaml
from torch import nn

from src.evaluation.evaluate import evaluate
from src.inference.translate import Translator
from src.models.transformer import Transformer
from src.tokenizer.tokenizer_manager import TokenizerManager
from src.tokenizer.train_tokenizer import train_bpe_tokenizer


class FixedTokenModel(nn.Module):
    def __init__(self, vocab_size, token_id):
        super().__init__()
        self.vocab_size = vocab_size
        self.token_id = token_id
        self.calls = 0
        self.grad_enabled_during_forward = None

    def forward(self, src, tgt, src_mask=None):
        self.calls += 1
        self.grad_enabled_during_forward = torch.is_grad_enabled()
        logits = torch.zeros(
            src.size(0),
            tgt.size(1),
            self.vocab_size,
            device=src.device,
        )
        logits[..., self.token_id] = 1.0
        return logits


def create_tokenizers(tokenizer_dir):
    en_dir = tokenizer_dir / "en"
    es_dir = tokenizer_dir / "es"
    train_bpe_tokenizer(
        ["I love machine learning.", "Hello world.", "Another English sentence."],
        vocab_size=60,
        output_path=en_dir,
    )
    train_bpe_tokenizer(
        ["Me gusta aprender.", "Hola mundo.", "Otra frase española."],
        vocab_size=60,
        output_path=es_dir,
    )
    return (
        TokenizerManager(en_dir / "tokenizer.json"),
        TokenizerManager(es_dir / "tokenizer.json"),
    )


def test_greedy_translation_stops_on_eos_without_gradients(tmp_path):
    source_tokenizer, target_tokenizer = create_tokenizers(tmp_path)
    model = FixedTokenModel(
        target_tokenizer.tokenizer.get_vocab_size(),
        target_tokenizer.eos_id,
    )
    translator = Translator(
        model,
        source_tokenizer,
        target_tokenizer,
        torch.device("cpu"),
        max_sequence_length=10,
    )

    result = translator.translate("I love machine learning.")

    assert result == ""
    assert model.calls == 1
    assert model.training is False
    assert model.grad_enabled_during_forward is False


def test_greedy_translation_stops_at_maximum_sequence_length(tmp_path):
    source_tokenizer, target_tokenizer = create_tokenizers(tmp_path)
    content_id = target_tokenizer.encode("Hola", add_special_tokens=False)[0]
    model = FixedTokenModel(
        target_tokenizer.tokenizer.get_vocab_size(),
        content_id,
    )
    translator = Translator(
        model,
        source_tokenizer,
        target_tokenizer,
        torch.device("cpu"),
        max_sequence_length=4,
    )

    translator.translate("Hello world.")

    assert model.calls == 3


def test_evaluate_loads_checkpoint_and_reports_corpus_bleu(tmp_path):
    tokenizer_dir = tmp_path / "tokenizers"
    source_tokenizer, target_tokenizer = create_tokenizers(tokenizer_dir)
    config = {
        "seed": 42,
        "device": "cpu",
        "model": {
            "d_model": 8,
            "num_heads": 2,
            "d_ff": 16,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "dropout": 0.0,
        },
        "data": {"max_sequence_length": 8},
        "training": {"batch_size": 2},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    model = Transformer(
        src_vocab_size=source_tokenizer.tokenizer.get_vocab_size(),
        tgt_vocab_size=target_tokenizer.tokenizer.get_vocab_size(),
        d_model=8,
        num_heads=2,
        d_ff=16,
        encoder_layers=1,
        decoder_layers=1,
        max_sequence_length=8,
        dropout=0.0,
        src_pad_id=source_tokenizer.pad_id,
        tgt_pad_id=target_tokenizer.pad_id,
    )
    checkpoint_path = tmp_path / "best.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": 1,
            "validation_loss": 1.0,
            "config": config,
        },
        checkpoint_path,
    )

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    test_records = [
        {"en": "I love machine learning.", "es": "Me gusta aprender."},
        {"en": "Hello world.", "es": "Hola mundo."},
    ]
    (data_dir / "test.jsonl").write_text(
        "\n".join(json.dumps(record) for record in test_records),
        encoding="utf-8",
    )

    score = evaluate(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        data_dir=data_dir,
        tokenizer_dir=tokenizer_dir,
        device=torch.device("cpu"),
        num_examples=1,
    )

    assert isinstance(score, float)
    assert 0.0 <= score <= 100.0
