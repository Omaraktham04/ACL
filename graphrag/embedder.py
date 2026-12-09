"""Sentence embeddings with all-MiniLM-L6-v2 (384-d, mean pooling, L2-normalised).

The ONNX export of sentence-transformers/all-MiniLM-L6-v2 runs on CPU with
onnxruntime + tokenizers (no PyTorch).  ``scripts/download_models.py`` fetches
``model.onnx`` and ``tokenizer.json`` from the Hugging Face Hub into
models/all-MiniLM-L6-v2/.  If they are missing and sentence-transformers is
installed, the same model is loaded through it instead.
"""
from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import MODELS_DIR

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_LOCK = threading.Lock()


class Embedder:
    def __init__(self, model_dir: Path | None = None):
        self.model_dir = Path(model_dir or MODELS_DIR / "all-MiniLM-L6-v2")
        self.backend = None
        onnx = self.model_dir / "model.onnx"
        if not onnx.is_file() and (self.model_dir / "onnx" / "model.onnx").is_file():
            onnx = self.model_dir / "onnx" / "model.onnx"
        if onnx.is_file() and (self.model_dir / "tokenizer.json").is_file():
            import onnxruntime as ort
            from tokenizers import Tokenizer

            self.tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
            self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
            self.tok.enable_truncation(256)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self.sess = ort.InferenceSession(str(onnx), opts, providers=["CPUExecutionProvider"])
            self.inputs = {i.name for i in self.sess.get_inputs()}
            self.backend = "onnx"
        else:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Embedding model not found. Run `python scripts/download_models.py` "
                                   "or `pip install sentence-transformers`.") from exc
            self.st = SentenceTransformer(MODEL_NAME)
            self.backend = "sentence-transformers"

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.backend == "sentence-transformers":
            return np.asarray(self.st.encode(texts, normalize_embeddings=True), dtype=np.float32)
        with _LOCK:
            enc = self.tok.encode_batch(list(texts))
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feeds)[0]
        m = mask[..., None].astype(np.float32)
        vec = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        return (vec / np.linalg.norm(vec, axis=1, keepdims=True)).astype(np.float32)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
