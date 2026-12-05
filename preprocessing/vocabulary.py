"""
Vocabulary Builder & Tokenizer for Image Caption Generation.
Maps words to integer token IDs:
  0: <PAD>
  1: <START>
  2: <END>
  3: <UNK>
Matches the exact specification in the GPT project design document (Pages 32, 47-48).
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List


class Vocabulary:
    PAD_TOKEN = "<PAD>"
    START_TOKEN = "<START>"
    END_TOKEN = "<END>"
    UNK_TOKEN = "<UNK>"

    PAD_IDX = 0
    START_IDX = 1
    END_IDX = 2
    UNK_IDX = 3

    def __init__(self, freq_threshold: int = 1):
        self.freq_threshold = freq_threshold
        self.itos: Dict[int, str] = {
            self.PAD_IDX: self.PAD_TOKEN,
            self.START_IDX: self.START_TOKEN,
            self.END_IDX: self.END_TOKEN,
            self.UNK_IDX: self.UNK_TOKEN,
        }
        self.stoi: Dict[str, int] = {v: k for k, v in self.itos.items()}
        self.word_frequencies: Dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.itos)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        return [tok for tok in text.split() if tok]

    def build_vocabulary(self, sentence_list: List[str]) -> None:
        frequencies: Counter = Counter()
        idx = 4
        for sentence in sentence_list:
            for word in self.tokenize(sentence):
                frequencies[word] += 1

        self.word_frequencies = dict(frequencies)
        for word, count in sorted(frequencies.items(), key=lambda x: (-x[1], x[0])):
            if count >= self.freq_threshold and word not in self.stoi:
                self.stoi[word] = idx
                self.itos[idx] = word
                idx += 1

    def numericalize(self, text: str) -> List[int]:
        tokens = self.tokenize(text)
        return [self.stoi.get(token, self.UNK_IDX) for token in tokens]

    def encode_caption(self, text: str, max_length: int = 28) -> List[int]:
        ids = [self.START_IDX] + self.numericalize(text)[: max_length - 2] + [self.END_IDX]
        if len(ids) < max_length:
            ids += [self.PAD_IDX] * (max_length - len(ids))
        return ids

    def decode_tokens(self, token_ids: List[int], skip_special: bool = True) -> List[str]:
        words = []
        special = {self.PAD_IDX, self.START_IDX, self.END_IDX}
        for tid in token_ids:
            tid_int = int(tid)
            if tid_int == self.END_IDX and skip_special:
                break
            if skip_special and tid_int in special:
                continue
            words.append(self.itos.get(tid_int, self.UNK_TOKEN))
        return words

    def decode_sentence(self, token_ids: List[int]) -> str:
        words = self.decode_tokens(token_ids, skip_special=True)
        if not words:
            return ""
        sentence = " ".join(words)
        return sentence[0].upper() + sentence[1:] + "."

    def save(self, path: Path) -> None:
        payload = {
            "freq_threshold": self.freq_threshold,
            "itos": {str(k): v for k, v in self.itos.items()},
            "stoi": self.stoi,
            "word_frequencies": self.word_frequencies,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        vocab = cls(freq_threshold=payload.get("freq_threshold", 1))
        vocab.itos = {int(k): v for k, v in payload["itos"].items()}
        vocab.stoi = payload["stoi"]
        vocab.word_frequencies = payload.get("word_frequencies", {})
        return vocab
