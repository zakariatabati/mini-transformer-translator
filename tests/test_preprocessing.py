import json

from src.data.preprocessing import (
    clean_sentence_pairs,
    save_splits,
    split_sentence_pairs,
)


def test_clean_sentence_pairs_removes_invalid_and_duplicates():
    pairs = [
        (" Hello ", " Hola "),
        ("Hello", "Hola"),
        ("", "Vacio"),
        ("No", ""),
        (None, "No valido"),
    ]

    cleaned = clean_sentence_pairs(pairs)

    assert cleaned == [("Hello", "Hola")]


def test_split_sentence_pairs_is_reproducible_and_disjoint():
    pairs = [(f"English {index}", f"Español {index}") for index in range(100)]

    first = split_sentence_pairs(pairs, seed=42, train_ratio=0.8, validation_ratio=0.1, test_ratio=0.1)
    second = split_sentence_pairs(pairs, seed=42, train_ratio=0.8, validation_ratio=0.1, test_ratio=0.1)

    assert first == second
    assert len(first["train"]) == 80
    assert len(first["validation"]) == 10
    assert len(first["test"]) == 10

    first_sets = [set(split) for split in first.values()]
    assert first_sets[0].isdisjoint(first_sets[1])
    assert first_sets[0].isdisjoint(first_sets[2])
    assert first_sets[1].isdisjoint(first_sets[2])


def test_save_splits_writes_jsonl(tmp_path):
    splits = {
        "train": [("Hello", "Hola")],
        "validation": [("Goodbye", "Adiós")],
        "test": [("Thanks", "Gracias")],
    }

    paths = save_splits(splits, tmp_path)

    for split_name, path in paths.items():
        with path.open("r", encoding="utf-8") as input_file:
            record = json.loads(input_file.readline())
        assert set(record) == {"en", "es"}
