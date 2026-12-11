from src.tokenizer.tokenizer_manager import TokenizerManager
from src.tokenizer.train_tokenizer import SPECIAL_TOKENS, train_bpe_tokenizer


def test_train_and_round_trip(tmp_path):
    train_bpe_tokenizer(
        ["Hello world"] * 20 + ["Hello from Python"] * 10 + ["Learning languages"] * 10,
        vocab_size=50,
        output_path=tmp_path,
    )

    manager = TokenizerManager(tmp_path / "tokenizer.json")
    ids = manager.verify_special_tokens()

    assert set(SPECIAL_TOKENS).issubset(ids)
    assert all(token_id is not None and token_id >= 0 for token_id in ids.values())

    encoded = manager.encode("Hello world")
    assert encoded[0] == manager.bos_id
    assert encoded[-1] == manager.eos_id
    assert manager.decode(encoded) == "Hello world"


def test_add_bos_eos_and_without_special_tokens(tmp_path):
    train_bpe_tokenizer(
        ["Buenos dias", "Me gusta aprender"],
        vocab_size=50,
        output_path=tmp_path,
    )
    manager = TokenizerManager(tmp_path / "tokenizer.json")

    ids = manager.encode("Buenos dias", add_special_tokens=False)
    wrapped = manager.add_bos_eos(ids)

    assert wrapped[0] == manager.bos_id
    assert wrapped[-1] == manager.eos_id
    assert len(wrapped) == len(ids) + 2
