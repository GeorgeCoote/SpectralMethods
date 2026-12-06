"""Figure capture for the example gallery.

The plotting functions in :mod:`spectralmethods.viz` put legends below the axes, so figures are
saved with a tight bounding box (as the example scripts themselves do) to avoid cropping them.
"""

from sphinx_gallery.scrapers import matplotlib_scraper


def tight_matplotlib_scraper(block, block_vars, gallery_conf, **kwargs):
    return matplotlib_scraper(block, block_vars, gallery_conf, bbox_inches="tight", **kwargs)
