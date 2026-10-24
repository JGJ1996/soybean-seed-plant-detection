# models/__init__.py
from .p2pnet import build

def build_model(args, training=True):
    return build(args, training)
