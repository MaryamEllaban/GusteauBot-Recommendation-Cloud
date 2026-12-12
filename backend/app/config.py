import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


def get_setting(name: str, default: str | None = None) -> str | None:
    # Environment variables take priority over .env values.
    value = os.getenv(name)

    if value is not None:
        return value

    if not ENV_FILE.exists():
        return default

    with open(ENV_FILE, encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)

            if key.strip() == name:
                return value.strip().strip('"').strip("'")

    return default


def get_required_setting(name: str) -> str:
    value = get_setting(name)

    if not value:
        raise RuntimeError(f"Required setting '{name}' is missing")

    return value
