"""Central settings: paths, Neo4j connection, API keys and the model registry.

Secrets never live in the repository:
* Neo4j credentials come from environment variables or from ``config.txt``
  (same KEY=VALUE format as Milestone 2; the file is git-ignored).
* LLM API keys come from environment variables or a git-ignored ``.env`` file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("F1_DATA_DIR", ROOT / "data"))
M1_DIR = Path(os.environ.get("F1_M1_DIR", ROOT / "m1_artifacts"))
MODELS_DIR = Path(os.environ.get("F1_MODELS_DIR", ROOT / "models"))
LOG_DIR = Path(os.environ.get("F1_LOG_DIR", ROOT / "logs"))
REGISTRY_FILE = Path(os.environ.get("F1_MODEL_REGISTRY", ROOT / "models.yaml"))

_ENV_LOADED = False


def load_env() -> None:
    """Load ``.env`` once (if python-dotenv is installed). Real env vars win."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    try:
        from dotenv import load_dotenv
    except ImportError:  # optional dependency
        return
    load_dotenv(ROOT / ".env", override=False)


def read_kv_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines (Milestone 2 config.txt format). Keys are upper-cased."""
    out: dict[str, str] = {}
    with open(path, "r", encoding="utf-8-sig") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            out[key.strip().upper()] = value.strip()
    return out


@dataclass
class Neo4jSettings:
    uri: str
    user: str
    password: str
    database: str | None = None
    source: str = "env"


def neo4j_settings() -> Neo4jSettings:
    """Environment variables first (NEO4J_URI, NEO4J_USERNAME/NEO4J_USER,
    NEO4J_PASSWORD, NEO4J_DATABASE), then config.txt in the repo root or kg/."""
    load_env()
    uri = os.environ.get("NEO4J_URI")
    user = os.environ.get("NEO4J_USERNAME") or os.environ.get("NEO4J_USER")
    pwd = os.environ.get("NEO4J_PASSWORD")
    if uri and user and pwd:
        return Neo4jSettings(uri, user, pwd, os.environ.get("NEO4J_DATABASE") or None, "env")
    for cand in (ROOT / "config.txt", ROOT / "kg" / "config.txt"):
        if cand.is_file():
            cfg = read_kv_file(cand)
            if {"URI", "USERNAME", "PASSWORD"} <= cfg.keys():
                return Neo4jSettings(cfg["URI"], cfg["USERNAME"], cfg["PASSWORD"],
                                     cfg.get("DATABASE") or None, str(cand.name))
    return Neo4jSettings("neo4j://localhost:7687", "neo4j", "", None, "default")


# ---------------------------------------------------------------------------
# Language-model registry (models.yaml)
# ---------------------------------------------------------------------------
@dataclass
class ModelSpec:
    id: str
    provider: str            # groq | openrouter | huggingface | ollama | local
    model: str               # provider model name, or GGUF path for provider=local
    family: str = ""
    size: str = ""
    enabled: bool = True
    extra: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    @property
    def label(self) -> str:
        return self.id


def load_registry(path: Path | None = None) -> list[ModelSpec]:
    import yaml

    path = path or REGISTRY_FILE
    with open(path, "r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    specs = []
    for m in doc.get("models", []):
        specs.append(ModelSpec(
            id=m["id"], provider=m["provider"], model=str(m["model"]),
            family=m.get("family", ""), size=str(m.get("size", "")),
            enabled=bool(m.get("enabled", True)), extra=dict(m.get("extra") or {}),
            note=m.get("note", ""),
        ))
    return specs


def model_by_id(model_id: str, specs: list[ModelSpec] | None = None) -> ModelSpec:
    for s in specs or load_registry():
        if s.id == model_id:
            return s
    raise KeyError(f"unknown model id: {model_id}")
