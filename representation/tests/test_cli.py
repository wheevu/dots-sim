"""Tests for the dots-repr CLI wiring layer.

These tests deliberately do NOT require the sibling learning modules
(validation, splits, training, ...) to exist. They verify parser behavior,
strict unknown-flag handling, overwrite refusal, and the figures command
(which is owned by this worker and needs no sibling).

The validate-fixture smoke test is skipped cleanly when the concurrent
fixture or sibling module is absent.
"""

import os
import sys
import json

import pytest

# Make the dots_repr package importable from this test file without the
# installed package (pyproject is owned by another worker).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_REPO_ROOT, "representation", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from dots_repr import cli  # noqa: E402


def test_parser_has_all_subcommands():
    parser = cli.build_parser()
    names = set(parser._subparsers._group_actions[0].choices.keys())
    expected = {
        "export", "validate", "split", "train", "embed",
        "probe", "retrieve", "analyze", "figures",
    }
    assert expected <= names


def test_no_subcommand_fails():
    # argparse required=True -> SystemExit(2)
    assert cli.main([]) == 2


def test_unknown_top_level_flag_fails():
    assert cli.main(["--definitely-not-a-flag"]) == 2


def test_unknown_subcommand_flag_fails():
    # "export" requires --experiment etc.; an unknown flag must error.
    assert cli.main(["export", "--experiment", "M2", "--bogus"]) == 2


def test_help_returns_zero(capsys):
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "Behavioral representation learning" in out


def test_subcommand_help_has_example(capsys):
    assert cli.main(["split", "--help"]) == 0
    out = capsys.readouterr().out
    assert "Example:" in out
    assert "Next step:" in out


def test_learning_command_without_sibling_fails_actionable():
    # split should refuse at the sibling boundary with code 78, not crash.
    rc = cli.main([
        "split", "some/dataset", "--output", "out.json", "--seed", "1",
    ])
    assert rc == 78


def test_split_refuses_overwrite_without_force(tmp_path):
    out = tmp_path / "splits.json"
    out.write_text("{}")
    rc = cli.main([
        "split", "some/dataset", "--output", str(out), "--seed", "1",
    ])
    assert rc == 70  # refused overwrite (sibling never reached)


def test_embed_refuses_overwrite_without_force(tmp_path):
    out = tmp_path / "emb.npy"
    out.write_text("x")
    rc = cli.main([
        "embed", "--checkpoint", "ck.pt", "--dataset", "d",
        "--splits", "s.json", "--split", "train", "--output", str(out),
    ])
    assert rc == 70


def test_train_refuses_existing_run_dir(tmp_path):
    runs = tmp_path / "runs" / "x"
    runs.mkdir(parents=True)
    rc = cli.main([
        "train", "--config", "c.toml", "--dataset", "d",
        "--splits", "s.json", "--runs-dir", str(runs),
    ])
    assert rc == 70  # existing run dir never overwritten, even with logic absent


def test_figures_runs_without_siblings(tmp_path, capsys):
    rc = cli.main(["figures", "--run-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    manifest = json.loads(out)
    assert manifest["run_dir"] == str(tmp_path)
    # Empty run dir -> all skipped, no fabricated plots.
    assert all(f["status"] == "skipped" for f in manifest["figures"])
    assert len(manifest["figures"]) == 10


def test_validate_fixture_smoke_skips_when_absent():
    # Skip clearly if the concurrent fixture or sibling module is absent.
    try:
        from dots_repr import validation  # noqa: F401
    except ImportError:
        pytest.skip("sibling validation module not present (concurrent worker)")
    fixture = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "fixtures", "sample_dataset"
    )
    if not os.path.exists(fixture):
        pytest.skip("validation fixture absent (concurrent worker)")
    rc = cli.main(["validate", fixture, "--json"])
    # We do not assert success semantics; only that it runs or reports cleanly.
    assert rc in (0, 1)
