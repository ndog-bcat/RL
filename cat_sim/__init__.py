"""Uncalibrated, hardware-independent cat behavior prototype."""
from .model import CatConfig, CatSimulator, ToyMotion
from .bbox import detector_bbox

__all__ = ['CatConfig', 'CatSimulator', 'ToyMotion', 'detector_bbox']
