"""Model card loading and version identifier utilities."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

from config.config import MODELS_DIR

DEFAULT_MODEL_CARD_PATH = MODELS_DIR / "model_card_best.json"


def load_model_card(card_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load model card metadata JSON from disk, returning {} if unavailable."""
    path = Path(card_path) if card_path else DEFAULT_MODEL_CARD_PATH
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_model_version(card_path: Optional[Path] = None) -> str:
    """Return version string formatted as '<base_stem>-<epochs>ep-<sha8>'."""
    card = load_model_card(card_path)
    if not card:
        return "unknown"

    base_model = Path(str(card.get("base_model", "yolov8n.pt"))).stem
    epochs = card.get("epochs")
    sha256 = str(card.get("weights_sha256", ""))
    if epochs is None or len(sha256) < 8:
        return "unknown"
    return f"{base_model}-{epochs}ep-{sha256[:8]}"
