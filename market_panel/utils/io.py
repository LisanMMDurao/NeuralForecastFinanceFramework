"""File I/O utilities — save and load dataset files."""

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

_SUPPORTED_FORMATS = ("parquet", "csv", "xlsx")


def save_dataset(
    df: pd.DataFrame,
    path: str | Path,
    formats: tuple[str, ...] = ("parquet", "csv"),
) -> dict[str, Path]:
    """Save DataFrame to one or more formats.

    Args:
        df: DataFrame to save.
        path: Base path without extension (e.g. "datasets/panel").
        formats: Tuple of format strings; supported: "parquet", "csv", "xlsx".

    Returns:
        Dict mapping format → written Path.
    """
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for fmt in formats:
        if fmt not in _SUPPORTED_FORMATS:
            log.warning("Unsupported format %r — skipping", fmt)
            continue
        dest = base.with_suffix(f".{fmt}")
        try:
            if fmt == "parquet":
                df.to_parquet(dest, index=False)
            elif fmt == "csv":
                df.to_csv(dest, index=False)
            elif fmt == "xlsx":
                df.to_excel(dest, index=False)
            size_kb = dest.stat().st_size / 1024
            log.info("Saved %s (%.1f KB)", dest, size_kb)
            written[fmt] = dest
        except Exception as exc:
            log.error("Failed to save %s: %s", dest, exc)

    return written


def load_parquet(path: str | Path) -> pd.DataFrame:
    """Load a parquet file; raise FileNotFoundError with a clear message if missing."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Parquet file not found: {p.resolve()}")
    return pd.read_parquet(p)


def load_auto(path: str | Path) -> pd.DataFrame:
    """Load CSV or Parquet based on file extension."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(p)
    if suffix in (".csv", ".txt"):
        return pd.read_csv(p)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(p)
    raise ValueError(f"Unsupported file format: {suffix!r}")
