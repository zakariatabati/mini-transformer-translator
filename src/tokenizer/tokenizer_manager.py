"""Load and use a language-specific BPE tokenizer."""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer

from src.tokenizer.train_tokenizer import SPECIAL_TOKENS


class TokenizerManager:
    """Encode and decode text with a saved Hugging Face tokenizer."""

    def __init__(self, tokenizer_path: str | Path) -> None:
        path = Path(tokenizer_path)
        if not path.exists():
            raise FileNotFoundError(f"Tokenizer model not found: {path}")
        self.tokenizer = Tokenizer.from_file(str(path))

        self.special_token_ids = {
            token: self.tokenizer.token_to_id(token)
            for token in SPECIAL_TOKENS
        }
        invalid_ids = [
            (token, token_id)
            for token, token_id in self.special_token_ids.items()
            if token_id is None or token_id < 0
        ]
        if invalid_ids:
            raise RuntimeError(f"Invalid special-token IDs: {invalid_ids}")

    @property
    def pad_id(self) -> int:
        return int(self.special_token_ids["[PAD]"])

    @property
    def unk_id(self) -> int:
        return int(self.special_token_ids["[UNK]"])

    @property
    def bos_id(self) -> int:
        return int(self.special_token_ids["[BOS]"])

    @property
    def eos_id(self) -> int:
        return int(self.special_token_ids["[EOS]"])

    def encode(self, sentence: str, add_special_tokens: bool = True) -> list[int]:
        """Return token IDs for a sentence, optionally wrapped with BOS and EOS."""
        token_ids = self.tokenizer.encode(sentence, add_special_tokens=False).ids
        if add_special_tokens:
            return self.add_bos_eos(token_ids)
        return token_ids

    def encode_ids(self, sentence: str, add_special_tokens: bool = True) -> list[int]:
        """Explicit alias for encode()."""
        return self.encode(sentence, add_special_tokens=add_special_tokens)

    def add_bos_eos(self, token_ids: list[int]) -> list[int]:
        """Wrap a sequence with BOS and EOS token IDs."""
        return [self.bos_id, *token_ids, self.eos_id]

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Convert token IDs back to text."""
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    def verify_special_tokens(self) -> dict[str, int]:
        """Return validated IDs for every required special token."""
        return {
            token: int(token_id)
            for token, token_id in self.special_token_ids.items()
        }
