from src.data.dataset_loader import extract_sentence_pairs


def test_extract_sentence_pairs_reads_translation_field():
    records = [
        {"translation": {"en": "Hello", "es": "Hola"}},
        {"translation": {"en": "Thanks"}},
        {"translation": "invalid"},
    ]

    pairs = extract_sentence_pairs(records)

    assert pairs == [("Hello", "Hola")]
