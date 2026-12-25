from __future__ import annotations

import os
from pathlib import Path

PORT: int = int(os.environ.get("PORT", "8085"))
DATA_DIR: Path = Path(os.environ.get("DATA_DIR", "/app/data"))
AUDIO_DIR: Path = DATA_DIR / "audio"
MODELS_DIR: Path = DATA_DIR / "models"
DB_PATH: Path = DATA_DIR / "chime_studio.db"
SEED_DIR: Path = Path(os.environ.get("SEED_DIR", "/app/seed_samples"))

DEFAULT_DEVICE_IP: str = os.environ.get("DEVICE_IP", "").strip()
DEFAULT_MQTT_HOST: str = os.environ.get("MQTT_HOST", "").strip()
DEFAULT_MQTT_PORT: int = int(os.environ.get("MQTT_PORT", "1883"))
DEFAULT_MQTT_TOPIC: str = os.environ.get("MQTT_TOPIC", "home/sensors/intercom/state").strip()
POLL_INTERVAL_SEC: int = int(os.environ.get("POLL_INTERVAL_SEC", "15"))


def ensure_data_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
