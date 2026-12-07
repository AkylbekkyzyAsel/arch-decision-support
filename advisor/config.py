"""API keys from a local file, so they do not have to be pasted on every start.

Reads `.env` and `keys` in the project folder. One `NAME=value` per line, e.g.

    GEMINI_API_KEY=...
    GROQ_API_KEY=...

Names are case-insensitive (`gemini_api_key=` works too). Variables already set in
the environment win. Never commit or share these files.
"""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
KEY_FILES = (".env", "keys")


def load_local_keys(project_dir: Path = PROJECT_DIR) -> list[str]:
    """Put NAME=value pairs from the key files into os.environ; returns the names loaded."""
    loaded = []
    for name in KEY_FILES:
        path = project_dir / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            var, value = line.split("=", 1)
            var = var.strip().removeprefix("export ").strip().upper()
            value = value.strip().strip('"').strip("'")
            if var and value and not os.environ.get(var):
                os.environ[var] = value
                loaded.append(var)
    return loaded


def key_from_env(env_vars) -> str | None:
    return next((os.environ[v] for v in env_vars if os.environ.get(v)), None)
