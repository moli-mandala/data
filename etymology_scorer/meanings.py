"""How alike are two English meanings?  Measured with MiniLM, a small public model for sentences.

The model (23 MB, Apache-2.0) is not in the repository: `python -m etymology_scorer setup` fetches it once.
The vectors of the meanings that were compared are kept in the cache, so a second run is faster."""
from __future__ import annotations

import functools
import hashlib
import json
import re
import string
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parent.parent / ".cache" / "etymology-scorer"
SIZE = 384
MODEL = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
FILES = {
    "tokenizer.json": ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    "model.onnx": ("onnx/model_qint8_avx512.onnx", "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474"),
}


def fetch_model(folder: Path = CACHE / "minilm") -> Path:
    """Download the model unless it is there, and check that it is the version the accuracy was measured with."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, (address, checksum) in FILES.items():
        target = folder / name
        if not target.exists():
            with urllib.request.urlopen(MODEL + address, timeout=300) as answer:
                content = answer.read()
            if hashlib.sha256(content).hexdigest() != checksum:
                raise SystemExit(f"{MODEL + address} is not the file that this program was tested with")
            target.write_bytes(content)
    return folder


def senses(gloss: str) -> list[str]:
    """The single meanings of a gloss, without numbers, remarks in brackets and articles; at most eight."""
    text = re.sub(r"^\s*\d+\.\s*", "", gloss)
    bare = re.sub(r"\s*\([^()]*\)", "", text)
    out = []
    for sense in re.split(r"[;|]|\d+\.\s|(?<=\w),\s(?=\w)", bare if len(bare.strip()) > 2 else text):
        sense = re.sub(r"^(?:an?|the)\s+(?=\w)", "", re.sub(r"\s+", " ", sense).strip(" ,.;:"))
        if re.search("[A-Za-z]", sense) and sense not in out:
            out.append(sense)
    return out[:8]


class Meanings:
    def __init__(self, folder: Path = CACHE):
        self.model = None
        self.folder = folder
        self.texts = folder / "senses.txt"
        self.vectors = folder / "senses.f16"
        self.number: dict[str, int] = {}
        self.matrix = np.zeros((0, SIZE), np.float16)
        if self.texts.exists() and self.vectors.exists():
            matrix = np.fromfile(self.vectors, np.float16)
            matrix = matrix[:len(matrix) // SIZE * SIZE].reshape(-1, SIZE)
            texts = self.texts.read_text(encoding="utf-8").split("\n")[:len(matrix)]
            self.number = {text: n for n, text in enumerate(texts)}
            self.matrix = matrix[:len(texts)]
        self.saved = len(self.number)
        self.of_gloss: dict[str, np.ndarray] = {}

    def learn(self, glosses) -> int:
        """Work out the vectors of all senses in these glosses that are still missing."""
        new = sorted({s for gloss in glosses for s in senses(gloss)} - self.number.keys(), key=lambda s: (len(s), s))
        if not new:
            return 0
        if self.model is None:
            self.model = Model(fetch_model(self.folder / "minilm"))
        vectors = [self.model.vectors(new[i:i + 128]) for i in range(0, len(new), 128)]
        self.number.update(zip(new, range(len(self.number), len(self.number) + len(new))))
        self.matrix = np.vstack([self.matrix, *vectors])
        return len(new)

    def save(self) -> None:
        new = [sense for sense, n in self.number.items() if n >= self.saved]
        if new:
            self.folder.mkdir(parents=True, exist_ok=True)
            with self.vectors.open("ab") as file:
                self.matrix[self.saved:].tofile(file)
            with self.texts.open("a", encoding="utf-8") as file:
                file.writelines(sense + "\n" for sense in new)
            self.saved = len(self.number)

    def _of(self, gloss: str) -> np.ndarray:
        if gloss not in self.of_gloss:
            self.learn([gloss])
            if len(self.of_gloss) > 300_000:
                self.of_gloss.clear()
            self.of_gloss[gloss] = self.matrix[[self.number[s] for s in senses(gloss)]].astype(np.float32)
        return self.of_gloss[gloss]

    def alike(self, one: str, other: str) -> float | None:
        """The cosine of the two closest senses, or None if a gloss says nothing in English."""
        a, b = self._of(one), self._of(other)
        return float((a @ b.T).max()) if len(a) and len(b) else None


class Model:
    def __init__(self, folder: Path):
        import onnxruntime

        self.pieces = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
        self.session = onnxruntime.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    @functools.lru_cache(maxsize=100_000)
    def of_word(self, word: str) -> tuple[int, ...]:
        """The longest pieces that the model knows, from left to right."""
        out = []
        start = 0
        while start < len(word):
            for end in range(len(word), start, -1):
                piece = self.pieces.get(("##" if start else "") + word[start:end])
                if piece is not None:
                    break
            else:
                return (self.pieces["[UNK]"],)
            out.append(piece)
            start = end
        return tuple(out)

    def tokens(self, text: str) -> list[int]:
        """The text as the model was trained to see it: without capitals and accents, punctuation marks apart."""
        plain = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) not in ("Mn", "Cf")).lower()
        words = "".join(f" {c} " if c in string.punctuation or unicodedata.category(c)[0] == "P" else c for c in plain)
        inner = [piece for word in words.split() for piece in self.of_word(word)]
        return [self.pieces["[CLS]"], *inner[:46], self.pieces["[SEP]"]]

    def vectors(self, texts: list[str]) -> np.ndarray:
        batch = [self.tokens(text) for text in texts]
        ids = np.zeros((len(batch), max(map(len, batch))), np.int64)
        mask = np.zeros_like(ids)
        for row, tokens in enumerate(batch):
            ids[row, :len(tokens)] = tokens
            mask[row, :len(tokens)] = 1
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        states = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        mean = (states * mask[..., None]).sum(1) / mask.sum(1)[:, None]
        return (mean / (np.linalg.norm(mean, axis=1, keepdims=True) + 1e-9)).astype(np.float16)
