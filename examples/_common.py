"""Shared helpers for the example scripts (figure output location and timing)."""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")  # no display needed; --show keeps the interactive default

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "images"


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
    print(f"saved {path.relative_to(ROOT).as_posix()}")
    if show:
        import matplotlib.pyplot as plt

        plt.show()
    return path


@contextmanager
def timed(label: str):
    t = time.perf_counter()
    yield
    print(f"[{label}] {time.perf_counter() - t:.1f}s")
