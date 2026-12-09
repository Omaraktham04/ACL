"""Download the local models used by the assistant and the evaluation, and
check each file against the SHA-256 we evaluated with.

    python scripts/download_models.py            # everything (about 0.9 GB)
    python scripts/download_models.py --only embedder

Files land in models/ (git-ignored):
* all-MiniLM-L6-v2 (ONNX + tokenizer)  - the embedding intent classifier
* Qwen3-0.6B Q4_K_M, SmolLM2-135M-Instruct Q4_1, TinyLlama-1.1B-Chat IQ2_XXS
  - the three locally hosted open-weight models of the LLM comparison
    (needs `pip install llama-cpp-python` to run them)

Hosted models (Groq, OpenRouter, Hugging Face) need no download, only a key.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

SHA = {
    "all-MiniLM-L6-v2/model.onnx": "759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e",
    "all-MiniLM-L6-v2/tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    "Qwen3-0.6B-Q4_K_M.gguf": "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
    "SmolLM2-135M-Instruct.Q4_1.gguf": "b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53",
    "TinyLlama-1.1B-Chat-IQ2_XXS.gguf": "9ee11adf737960ff06123d5c4fba24d12c5b05ba460a7afa88950fbf2b61add0",
}
MINILM = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9/"
QWEN = "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "f1-graphrag-download/1.0"})
    with urllib.request.urlopen(req, timeout=600) as r:  # noqa: S310 - fixed https URLs
        return r.read()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def done(rel: str) -> bool:
    p = MODELS / rel
    return p.is_file() and sha256(p) == SHA[rel]


def save(rel: str, data: bytes):
    p = MODELS / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    ok = sha256(p) == SHA[rel]
    print(f"  {rel}: {'OK' if ok else 'CHECKSUM MISMATCH'} ({len(data) / 1e6:.0f} MB)")
    if not ok:
        raise SystemExit(f"checksum mismatch for {rel}")


def npm_tarball(name: str, version: str, inner: str) -> bytes:
    meta = json.loads(fetch(f"https://registry.npmjs.org/{name}/{version}"))
    with tarfile.open(fileobj=io.BytesIO(fetch(meta["dist"]["tarball"])), mode="r:gz") as tf:
        return tf.extractfile(f"package/{inner}").read()


def get_embedder():
    for f in ("model.onnx", "tokenizer.json"):
        rel = f"all-MiniLM-L6-v2/{f}"
        if not done(rel):
            save(rel, fetch(MINILM + ("onnx/model.onnx" if f == "model.onnx" else f)))


def get_qwen():
    rel = "Qwen3-0.6B-Q4_K_M.gguf"
    if done(rel):
        return
    try:
        save(rel, fetch(QWEN))
    except Exception as exc:  # noqa: BLE001 - fall back to the npm copy of the same file
        print(f"  Hugging Face download failed ({exc}); using the npm copy")
        save(rel, b"".join(npm_tarball(f"tripilot-model-qwen-part-{i}", "0.1.0-alpha.1", "artifacts/weights.part")
                           for i in range(1, 6)))


def get_smollm():
    rel = "SmolLM2-135M-Instruct.Q4_1.gguf"
    if done(rel):
        return
    meta = json.loads(fetch("https://pypi.org/pypi/llm-smollm2/0.1.2/json"))
    url = next(u["url"] for u in meta["urls"] if u["filename"].endswith(".whl"))
    with zipfile.ZipFile(io.BytesIO(fetch(url))) as z:
        save(rel, z.read("llm_smollm2/SmolLM2-135M-Instruct.Q4_1.gguf"))


def get_tinyllama():
    rel = "TinyLlama-1.1B-Chat-IQ2_XXS.gguf"
    if done(rel):
        return
    save(rel, b"".join(npm_tarball(f"slaunt-model-tinyllama-1b-part{i}", "0.1.0", "model.part") for i in (1, 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["embedder", "qwen", "smollm", "tinyllama"])
    args = ap.parse_args()
    jobs = {"embedder": get_embedder, "qwen": get_qwen, "smollm": get_smollm, "tinyllama": get_tinyllama}
    for name, job in jobs.items():
        if args.only in (None, name):
            print(f"{name} ...")
            job()
    print("All requested model files are in", MODELS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
