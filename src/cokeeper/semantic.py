"""Optional sentence embeddings from a small local model, run on the CPU.

The model is pinned to one revision and its files are checked against known hashes. Nothing is
downloaded implicitly: run `python -m cokeeper.semantic` (or `make semantic`) once. Without it,
every other model still works. The model is pretrained and frozen, so it learns nothing from the
ledger.

Texts are embedded one at a time on one thread. That is slower than batching, but a vector then
never depends on what else was in the batch.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from functools import cache
from pathlib import Path

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = {
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
DIMENSIONS = 384
CACHE = Path(os.environ.get("COKEEPER_CACHE", ".cache")) / "semantic" / REVISION[:12]


class SemanticModelMissing(RuntimeError):
    pass


def available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
    except ImportError:
        return False
    return all((CACHE / name).is_file() for name in FILES)


def download() -> None:
    for name, expected in FILES.items():
        path = CACHE / name
        if not path.is_file():
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 (fixed https URL)
                data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise RuntimeError(f"{name}: checksum mismatch, not saved")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print(f"{name}: ready")


@cache
def _runtime():
    if not available():
        raise SemanticModelMissing("Embedding model not found. Run `make semantic` first.")
    import onnxruntime
    from tokenizers import Tokenizer

    # The file pads every text to 128 tokens. One text at a time needs no padding.
    settings = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    settings.padding = None
    tokenizer = settings.compile()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        str(CACHE / "onnx/model.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def _encode(text: str) -> np.ndarray:
    tokenizer, session = _runtime()
    ids = np.array([tokenizer.encode(text).ids], dtype=np.int64)
    feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
    feed["token_type_ids"] = np.zeros_like(ids)
    vector = session.run(None, feed)[0][0].mean(axis=0)  # mean pooling, no padding to mask
    return (vector / np.linalg.norm(vector)).astype(np.float32)


_VECTORS: dict[str, np.ndarray] = {}


def embed(texts: list[str]) -> np.ndarray:
    """Unit-length vectors, one per text. Vectors are kept in memory and can be saved to disk."""
    for text in dict.fromkeys(texts):
        if text not in _VECTORS:
            _VECTORS[text] = _encode(text)
    return np.array([_VECTORS[t] for t in texts], dtype=np.float32).reshape(-1, DIMENSIONS)


def load_vectors() -> None:
    """Reuse vectors saved by an earlier run."""
    path = CACHE / "vectors.npz"
    if path.is_file():
        with np.load(path) as saved:
            _VECTORS.update(zip(saved["texts"].tolist(), saved["vectors"], strict=True))


def save_vectors() -> None:
    texts = sorted(_VECTORS)
    if texts:
        np.savez(CACHE / "vectors.npz", texts=np.array(texts), vectors=embed(texts))


if __name__ == "__main__":
    download()
