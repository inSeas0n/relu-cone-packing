"""Pytest configuration ensuring deterministic CPU thread caps during tests."""

from __future__ import annotations

import os

if os.environ.get("PYTEST_XDIST_WORKER"):
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(var, "1")
