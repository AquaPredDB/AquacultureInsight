# Ultralytics YOLO 🚀, AGPL-3.0 license
"""YOLO detection task retained by this compact package."""

from . import detect
from .model import YOLO

__all__ = ("detect", "YOLO")
