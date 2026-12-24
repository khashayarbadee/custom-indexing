"""
Removes and restores the market data stored by this copy of the dashboard.

Clearing deletes folders, so it is deliberately strict: it works only on index
folders directly inside this repository's own ``data/processed``, and refuses
to run if that path has been redirected elsewhere by a link or junction.
"""
import shutil
import sys
from pathlib import Path

import config

if str(config.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(config.REPO_ROOT))

from src import demo_data

# Marks the folder of an index that is not in the dashboard's list.
_SPEC_FILE = "_index_spec.json"


class UnsafeDataPathError(RuntimeError):
    """Raised instead of deleting anything outside this repository."""


def _is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _checked_processed_dir() -> Path:
    """Return ``data/processed``, or raise if it leads out of the repository."""
    root = Path(config.REPO_ROOT)
    data, processed = root / "data", root / "data" / "processed"
    if _is_link(data) or _is_link(processed):
        raise UnsafeDataPathError(f"{processed} is a link to another folder. Nothing was deleted.")
    if processed.resolve() != root.resolve() / "data" / "processed":
        raise UnsafeDataPathError(f"{processed} is outside this project. Nothing was deleted.")
    return processed


def stored_indexes() -> list[Path]:
    """Return the index folders that hold data. Links are never included."""
    processed = _checked_processed_dir()
    if not processed.exists():
        return []
    return [
        folder for folder in sorted(processed.iterdir())
        if folder.is_dir() and not _is_link(folder)
        and (folder.name in config.INDEX_FILE_PREFIXES or (folder / _SPEC_FILE).is_file())
    ]


def clear_stored_data() -> list[str]:
    """Delete every stored index and return the names of the folders removed."""
    folders = stored_indexes()
    for folder in folders:
        shutil.rmtree(folder)
    return [folder.name for folder in folders]


def restore_demo_data() -> Path:
    """Recreate the simulated demo index."""
    return demo_data.generate(_checked_processed_dir())
