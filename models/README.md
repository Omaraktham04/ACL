# models/

Model files are downloaded here by `python scripts/download_models.py` and are not committed (see `.gitignore`).

| File | Used for | Source (pinned) |
|---|---|---|
| `all-MiniLM-L6-v2/model.onnx`, `tokenizer.json` | embedding intent classifier | Hugging Face `Xenova/all-MiniLM-L6-v2` (ONNX export of `sentence-transformers/all-MiniLM-L6-v2`) |
| `Qwen3-0.6B-Q4_K_M.gguf` | local LLM (Qwen3, 0.6B) | Hugging Face `unsloth/Qwen3-0.6B-GGUF` |
| `SmolLM2-135M-Instruct.Q4_1.gguf` | local LLM (SmolLM2, 135M) | PyPI `llm-smollm2==0.1.2` |
| `TinyLlama-1.1B-Chat-IQ2_XXS.gguf` | local LLM (TinyLlama, 1.1B, 2-bit) | npm `slaunt-model-tinyllama-1b-part1/2@0.1.0` |

Every file is checked against the SHA-256 recorded in `scripts/download_models.py`.
