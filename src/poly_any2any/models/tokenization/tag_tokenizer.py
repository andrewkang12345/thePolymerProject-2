from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch


class TagTokenizer:
    def __init__(self, special_tokens: list[str] | None = None) -> None:
        base_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
        self.special_tokens = list(dict.fromkeys(base_tokens + list(special_tokens or [])))
        self.token_to_id = {token: idx for idx, token in enumerate(self.special_tokens)}
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}
        self.frozen = False

    @property
    def pad_token_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def bos_token_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_token_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def unk_token_id(self) -> int:
        return self.token_to_id["<unk>"]

    def __len__(self) -> int:
        return len(self.token_to_id)

    def get_vocab(self) -> dict[str, int]:
        return dict(self.token_to_id)

    def add_tokens(self, tokens: Iterable[str]) -> None:
        for token in tokens:
            if token not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[token] = idx
                self.id_to_token[idx] = token

    def _sorted_special_tokens(self) -> list[str]:
        return sorted(
            [token for token in self.special_tokens if token.startswith("<") and token.endswith(">")],
            key=len,
            reverse=True,
        )

    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        index = 0
        special_tokens = self._sorted_special_tokens()
        while index < len(text):
            matched = None
            for token in special_tokens:
                if text.startswith(token, index):
                    matched = token
                    break
            if matched is not None:
                tokens.append(matched)
                index += len(matched)
                continue
            tokens.append(text[index])
            index += 1
        return tokens

    def encode(self, text: str, *, add_eos: bool = True, add_bos: bool = False) -> list[int]:
        tokens = self.tokenize(text)
        if not self.frozen:
            self.add_tokens(tokens)
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_token_id)
        ids.extend(self.token_to_id.get(token, self.unk_token_id) for token in tokens)
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: list[int] | torch.Tensor, *, skip_special_tokens: bool = False) -> str:
        if not skip_special_tokens:
            return ""
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        pieces: list[str] = []
        for idx in ids:
            token = self.id_to_token.get(int(idx), "<unk>")
            if token == "<pad>":
                continue
            if skip_special_tokens and token in {"<bos>", "<eos>"}:
                continue
            pieces.append(token)
        return "".join(pieces)

    def batch_encode(self, texts: list[str], *, pad_to_length: int | None = None) -> dict[str, torch.Tensor]:
        encoded = [self.encode(text) for text in texts]
        max_length = pad_to_length or max(len(ids) for ids in encoded)
        input_ids = []
        attention_masks = []
        for ids in encoded:
            padded = ids + [self.pad_token_id] * (max_length - len(ids))
            mask = [1] * len(ids) + [0] * (max_length - len(ids))
            input_ids.append(padded)
            attention_masks.append(mask)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        }

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {"special_tokens": self.special_tokens, "vocab": self.token_to_id}
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output

    @classmethod
    def load(cls, path: str | Path) -> "TagTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_vocab(payload["vocab"], special_tokens=payload.get("special_tokens", []))

    @classmethod
    def from_vocab(cls, vocab: dict[str, int], *, special_tokens: list[str] | None = None) -> "TagTokenizer":
        tokenizer = cls(special_tokens=special_tokens)
        tokenizer.token_to_id = {key: int(value) for key, value in vocab.items()}
        tokenizer.id_to_token = {idx: token for token, idx in tokenizer.token_to_id.items()}
        tokenizer.special_tokens = list(dict.fromkeys((special_tokens or []) + [token for token in tokenizer.token_to_id if token.startswith("<")]))
        tokenizer.frozen = True
        return tokenizer


def build_tokenizer(
    *,
    base_model_name: str | None = None,
    special_tokens: list[str] | None = None,
) -> TagTokenizer:
    del base_model_name
    return TagTokenizer(special_tokens=special_tokens)
