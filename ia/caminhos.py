"""Onde está o repositório do app: a pasta `MotApp` ao lado de `MotApp-treino`, ou a variável MOTAPP_DIR."""
import os
from pathlib import Path

APP = Path(os.environ.get("MOTAPP_DIR") or Path(__file__).resolve().parents[2] / "MotApp").resolve()
