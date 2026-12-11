import json

import torch
import yaml

from src.data import dataset_loader
from src.inference.translate import Translator
from src.models.transformer import Transformer
from src.tokenizer.tokenizer_manager import TokenizerManager
from src.tokenizer.train_tokenizer import train_project_tokenizers


def test_local_dataset_to_tokenization_transformer_and_inference(tmp_path, monkeypatch):
    pairs = [
        (f"English sentence number {index}", f"Frase española número {index}")
        for index in range(40)
    ]
    pairs.extend([pairs[0], ("   ", "   ")])
    monkeypatch.setattr(
        dataset_loader,
        "load_opus_books",
        lambda: (pairs, None),
    )

    config = {
        "seed": 17,
        "model": {
            "d_model": 16,
            "num_heads": 4,
            "d_ff": 32,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "dropout": 0.0,
        },
        "training": {"batch_size": 4},
        "data": {
            "max_sequence_length": 16,
            "tokenizer_vocab_size": 128,
            "train_ratio": 0.8,
            "validation_ratio": 0.1,
            "test_ratio": 0.1,
        },
        "device": "cpu",
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    processed_dir = tmp_path / "processed"

    splits = dataset_loader.prepare_dataset(config_path, processed_dir)

    assert len(splits["train"]) == 32
    assert len(splits["validation"]) == 4
    assert len(splits["test"]) == 4
    assert len(set(splits["train"]) & set(splits["validation"])) == 0

    tokenizer_dir = tmp_path / "tokenizers"
    special_ids = train_project_tokenizers(
        config_path=config_path,
        train_path=processed_dir / "train.jsonl",
        output_dir=tokenizer_dir,
    )
    source_tokenizer = TokenizerManager(
        tokenizer_dir / "en" / "tokenizer.json"
    )
    target_tokenizer = TokenizerManager(
        tokenizer_dir / "es" / "tokenizer.json"
    )
    assert set(special_ids["en"]) == {"[PAD]", "[UNK]", "[BOS]", "[EOS]"}
    assert set(special_ids["es"]) == {"[PAD]", "[UNK]", "[BOS]", "[EOS]"}

    with (processed_dir / "test.jsonl").open(encoding="utf-8") as test_file:
        test_record = json.loads(test_file.readline())
    source_ids = torch.tensor([source_tokenizer.encode(test_record["en"])])
    target_ids = torch.tensor([target_tokenizer.encode(test_record["es"])])

    model = Transformer(
        src_vocab_size=source_tokenizer.tokenizer.get_vocab_size(),
        tgt_vocab_size=target_tokenizer.tokenizer.get_vocab_size(),
        d_model=16,
        num_heads=4,
        d_ff=32,
        encoder_layers=1,
        decoder_layers=1,
        max_sequence_length=16,
        dropout=0.0,
        src_pad_id=source_tokenizer.pad_id,
        tgt_pad_id=target_tokenizer.pad_id,
    )
    logits, attention = model(source_ids, target_ids, return_attention=True)
    assert logits.shape == (
        1,
        target_ids.size(1),
        target_tokenizer.tokenizer.get_vocab_size(),
    )
    assert len(attention["encoder"]) == 1
    assert len(attention["decoder_self"]) == 1
    assert len(attention["decoder_cross"]) == 1

    with torch.no_grad():
        model.output_projection.weight.zero_()
        model.output_projection.bias.zero_()
        model.output_projection.bias[target_tokenizer.eos_id] = 1.0
    translator = Translator(
        model=model,
        source_tokenizer=source_tokenizer,
        target_tokenizer=target_tokenizer,
        device=torch.device("cpu"),
        max_sequence_length=16,
    )

    assert translator.translate(test_record["en"]) == ""
