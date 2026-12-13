"""One location for published evidence. No directory creation or network calls on import."""

import numpy as np
import pandas as pd
from lab.paths import REPO_ROOT, data_root

EVIDENCE = REPO_ROOT / "docs/research/news"
TRANSFER = EVIDENCE / "transfer"
TRANSFER_CACHE = data_root() / "research/r25"


def main_panel():
    """Use stable trial IDs, even if rows in the published file have been reordered."""
    data = pd.read_csv(TRANSFER / "08-all.csv")
    main = data[data.tag.isin(["single", "whole", "core", "scale"])].sort_values("id")
    with np.load(TRANSFER_CACHE / "08-all.npz") as cache:
        paths = cache["paths"][main.id.to_numpy()]
    np.testing.assert_array_equal(main.id, np.arange(len(main)))
    np.testing.assert_allclose(paths[:, -1], main.final)
    return main, paths
