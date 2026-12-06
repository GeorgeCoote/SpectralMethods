"""Sphinx configuration for spectralmethods."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # gallery_scraper

project = "spectralmethods"
author = "George Coote"
copyright = "2026, George Coote"
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_gallery.gen_gallery",
]
autosummary_generate = True
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": True}
autodoc_typehints = "description"
autodoc_member_order = "bysource"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = False
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "torch": ("https://pytorch.org/docs/stable", None),
}
html_theme = "furo"
html_title = "spectralmethods"
exclude_patterns = ["_build"]

# The scripts in examples/ are executed at build time and rendered as pages with their output and
# figures inline, each downloadable as .py or .ipynb. Text cells are comment blocks opened by
# "# %%". Examples not yet written in that form are left out of the gallery.
sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"\d\d_\w+\.py$",  # execute every numbered example
    "ignore_pattern": r"_common\.py|0[4-7]_\w+\.py",
    "within_subsection_order": "sphinx_gallery.sorting.FileNameSortKey",
    "download_all_examples": False,
    "image_scrapers": ("gallery_scraper.tight_matplotlib_scraper",),
    "capture_repr": (),  # show printed output only, not the value of a cell's last line
}
