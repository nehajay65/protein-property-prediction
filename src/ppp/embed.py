"""ESM-2 embeddings, with caching.

Embedding is the slow step and the one you will rerun most often, so results
are cached to disk by a hash of the sequence and model name. On Colab, point
the cache at Google Drive so a disconnected session does not cost you an hour.

Model sizes, for a free Colab T4:
  esm2_t12_35M_UR50D    fast, use while debugging the pipeline
  esm2_t30_150M_UR50D   good default; fine-tunable on a T4
  esm2_t33_650M_UR50D   best frozen embeddings; inference only on a T4
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "facebook/esm2_t33_650M_UR50D"
DEBUG_MODEL = "facebook/esm2_t12_35M_UR50D"


def _cache_key(sequence: str, model_name: str, pooling: str) -> str:
    digest = hashlib.sha256(
        f"{model_name}|{pooling}|{sequence}".encode()
    ).hexdigest()
    return digest[:32]


class EsmEmbedder:
    """Mean-pooled per-sequence embeddings from an ESM-2 checkpoint.

    Loaded lazily so that importing this module, and running the tests, does
    not require torch or a model download.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: str | Path = "data/embeddings",
        pooling: str = "mean",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.pooling = pooling
        self.device = device
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self._model.eval()

    def _pool(self, hidden, mask):
        """Mean-pool over real residues, excluding special and pad tokens."""
        import torch

        if self.pooling == "cls":
            return hidden[:, 0]
        mask = mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        return summed / counts

    def embed(self, sequences: list[str], batch_size: int = 8) -> np.ndarray:
        """Embed sequences, reading from and writing to the disk cache."""
        import torch

        keys = [_cache_key(s, self.model_name, self.pooling) for s in sequences]
        vectors: list[np.ndarray | None] = []
        missing: list[int] = []

        for i, key in enumerate(keys):
            path = self.cache_dir / f"{key}.npy"
            if path.exists():
                vectors.append(np.load(path))
            else:
                vectors.append(None)
                missing.append(i)

        if missing:
            self._load()
            for start in range(0, len(missing), batch_size):
                chunk = missing[start : start + batch_size]
                batch = [sequences[i] for i in chunk]
                encoded = self._tokenizer(
                    batch, return_tensors="pt", padding=True, truncation=True
                ).to(self.device)
                with torch.no_grad():
                    out = self._model(**encoded)
                pooled = self._pool(
                    out.last_hidden_state, encoded["attention_mask"]
                )
                pooled = pooled.cpu().numpy()
                for j, i in enumerate(chunk):
                    vectors[i] = pooled[j]
                    np.save(self.cache_dir / f"{keys[i]}.npy", pooled[j])

        return np.vstack(vectors)
