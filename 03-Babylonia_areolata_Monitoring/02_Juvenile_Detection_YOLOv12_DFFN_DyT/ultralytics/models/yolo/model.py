# Ultralytics YOLO 🚀, AGPL-3.0 license
"""YOLO12 object-detection model interface."""

from ultralytics.engine.model import Model
from ultralytics.models import yolo
from ultralytics.nn.tasks import DetectionModel


class YOLO(Model):
    """YOLO object-detection model wrapper."""

    def __init__(self, model="yolo12.yaml", task="detect", verbose=False):
        super().__init__(model=model, task=task or "detect", verbose=verbose)

    @property
    def task_map(self):
        """Map the retained detection task to its model, trainer, validator, and predictor."""
        return {
            "detect": {
                "model": DetectionModel,
                "trainer": yolo.detect.DetectionTrainer,
                "validator": yolo.detect.DetectionValidator,
                "predictor": yolo.detect.DetectionPredictor,
            }
        }
