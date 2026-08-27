"""The CLI is the documented entry point, so its wiring is tested."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from pvp.cli import build_parser

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestParser:
    def test_every_stage_is_reachable(self):
        parser = build_parser()
        for stage in ("generate", "clean", "features", "train", "all", "predict", "app", "report"):
            assert parser.parse_args([stage]).command == stage

    def test_scenario_choices_match_the_model(self):
        from pvp.models.predict import SCENARIOS

        args = build_parser().parse_args(["predict", "--scenario", "crash"])
        assert args.scenario == "crash"
        assert {s.key for s in SCENARIOS} >= {"flat", "crash", "rate_shock"}

    def test_unknown_scenario_rejected(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["predict", "--scenario", "nonsense"])

    def test_subcommand_required(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args([])


class TestInvocation:
    def _run(self, args, env):
        return subprocess.run(
            [sys.executable, "-m", "pvp.cli", *args],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )

    def test_predict_renders_a_table(self, pipeline):
        proc = self._run(["predict", "--scenario", "rate_shock", "--limit", "5"], pipeline)
        assert proc.returncode == 0, proc.stderr
        assert "Rate-shock correction" in proc.stdout
        assert "drop_probability" in proc.stdout

    def test_predict_emits_valid_json(self, pipeline):
        import json

        proc = self._run(["predict", "--json", "--limit", "3"], pipeline)
        assert proc.returncode == 0, proc.stderr
        rows = json.loads(proc.stdout)
        assert rows and {"zip", "drop_probability", "expected_return"} <= set(rows[0])

    def test_clean_verbose_explains_rising_missingness(self, pipeline):
        proc = self._run(["clean", "--verbose"], pipeline)
        assert proc.returncode == 0, proc.stderr
        assert "Retention" in proc.stdout
        assert "missingness can *rise*" in proc.stdout

    def test_missing_artifacts_give_an_actionable_error(self, tmp_path):
        import os

        env = dict(os.environ, PVP_ROOT=str(tmp_path))
        proc = self._run(["predict"], env)
        assert proc.returncode == 1
        assert "pvp all" in proc.stderr
