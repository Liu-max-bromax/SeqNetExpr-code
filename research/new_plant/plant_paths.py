"""Path helpers for new_plant.

Training code in this directory should keep outputs here, while large input data
are read from the original sibling plant directory when they are not present in
new_plant.
"""
from pathlib import Path

NEW_PLANT_DIR = Path(__file__).resolve().parent
ORIGINAL_PLANT_DIR = NEW_PLANT_DIR.parent / "plant"


def data_path(path):
    """Return a readable path, preferring local files and falling back to ../plant."""
    p = Path(path)
    if p.is_absolute():
        return str(p)
    local = NEW_PLANT_DIR / p
    if local.exists():
        return str(local)
    original = ORIGINAL_PLANT_DIR / p
    if original.exists():
        return str(original)
    return str(local)


def output_path(path):
    """Return an output path rooted in new_plant for relative paths."""
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str(NEW_PLANT_DIR / p)
