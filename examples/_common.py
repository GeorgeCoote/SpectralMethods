"""Shared helpers for the example scripts (figure output location and timing)."""

from __future__ import annotations

import argparse
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

FIG_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--full", action="store_true",
                   help="use the (slow) parameters of the paper instead of quick defaults")
    p.add_argument("--show", action="store_true", help="show figures interactively")
    return p


def save(fig, name: str, show: bool = False) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"saved {path}")
    if show:
        import matplotlib.pyplot as plt

        plt.show()
    return path


@contextmanager
def timed(label: str):
    t = time.perf_counter()
    yield
    print(f"[{label}] {time.perf_counter() - t:.1f}s")
