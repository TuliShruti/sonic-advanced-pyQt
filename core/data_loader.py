"""Helpers for loading supported sonic data files."""

from __future__ import annotations

from pathlib import Path

from sonic_dashboard.loaders.bin_loader import load_bin
from sonic_dashboard.loaders.dlis_loader import load_dlis
from sonic_dashboard.loaders.las_loader import load_las


SUPPORTED_EXTENSIONS = {
    ".dlis": load_dlis,
    ".las": load_las,
    ".bin": load_bin,
}


def load_sonic_file(file_path: str | Path) -> dict:
    """Load a sonic data file using the existing loader implementations."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {suffix or '<none>'}. "
            "Supported types are .dlis, .las, and .bin."
        )

    loader = SUPPORTED_EXTENSIONS[suffix]

    if suffix == ".dlis":
        return loader(path)

    with path.open("rb") as file_obj:
        return loader(file_obj)
