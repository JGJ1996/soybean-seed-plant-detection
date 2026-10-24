# models/__init__.py
from .object_detection import build as build_det


def build_model(args, training=True):
    model = build_det(args, training=training)
    return model, None
