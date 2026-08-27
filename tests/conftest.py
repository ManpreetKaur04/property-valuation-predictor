"""Fixtures. The end-to-end fixture drives the *real* pipeline, only smaller.

A separate fake pipeline for tests would test the fake. Instead the whole thing
runs in a temp root with a reduced zip count, via the same CLI a user invokes.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def small_env(tmp_path_factory) -> dict[str, str]:
    """Environment pointing pvp at a throwaway root with a small panel."""
    root = tmp_path_factory.mktemp("pvp_root")
    env = dict(os.environ)
    env.update(
        PVP_ROOT=str(root),
        # 24 zips keeps the run ~10s while leaving the metrics statistically
        # meaningful, so the quality gates in test_models are worth asserting.
        PVP_N_ZIPS="24",
        PVP_AVG_SALES="16",
        PVP_SEED="7",
    )
    return env


@pytest.fixture(scope="session")
def pipeline(small_env) -> dict[str, str]:
    """Run generate -> clean -> features -> train once for the whole session."""
    proc = subprocess.run(
        [sys.executable, "-m", "pvp.cli", "all"],
        cwd=REPO_ROOT,
        env=small_env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0:
        pytest.fail(f"pipeline failed:\nSTDOUT\n{proc.stdout}\nSTDERR\n{proc.stderr}")
    return small_env


@pytest.fixture(scope="session")
def raw_transactions():
    """Messy raw records, generated in memory - no filesystem dependency."""
    from dataclasses import replace

    import numpy as np

    from pvp.config import CFG
    from pvp.data import generate_raw as G

    cfg = replace(CFG.synth, n_zips=8, avg_sales_per_zip_quarter=10, end_quarter="2012Q4", seed=11)
    rng = np.random.default_rng(cfg.seed)
    macro = G.build_macro(cfg, rng)
    zips = G.build_zip_attributes(cfg, rng)
    truth = G.build_truth_panel(cfg, zips, macro, rng)
    return G.build_transactions(cfg, truth, macro, rng), truth, macro
