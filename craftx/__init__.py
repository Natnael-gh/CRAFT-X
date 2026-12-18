"""CRAFT-X. Heavy model imports are deferred until needed."""
__version__ = "0.1.0"

def load_model(*args, **kwargs):
    from .encoders import load_model as load
    return load(*args, **kwargs)
