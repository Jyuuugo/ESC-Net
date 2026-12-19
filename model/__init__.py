"""ESC-Net for event-based video reconstruction."""

import json
from pathlib import Path

from .model import ColorNet, E2VIDRecurrent


def build_escnet():
    """Build ESC-Net with the architecture settings in ESC.json."""
    config = Path(__file__).with_name("ESC.json")
    return E2VIDRecurrent(json.loads(config.read_text(encoding="utf-8")))
