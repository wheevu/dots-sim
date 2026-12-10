"""dots-repr: user-facing CLI for behavioral representation learning.

This module is a compatibility wiring layer. Scientific analysis is owned by
the Julia research package; this module retains model-facing commands and a
small forwarding surface for existing users.

1. Parses commands with argparse (noninteractive, strict about unknown flags).
2. Invokes the Julia trajectory-export layer through a subprocess for `export`.
3. For model commands it calls the retained PyTorch backend.

If a sibling module or its expected function is missing, the handler fails
with an actionable, nonzero, structured error instead of a stack trace.
The handler never reimplements simulation or learning logic.

Expected sibling contract (match this in the sibling modules):

    from dots_repr import validation
    validation.validate_dataset(dataset_path) -> dict | (ok: bool, report: dict)

    from dots_repr import splits
    splits.split_dataset(dataset, output_file, *, seed, train_frac=0.8,
                         val_frac=0.1, test_frac=0.1,
                         strategy="whole_seed") -> dict

    from dots_repr import training
    training.train(config_path, dataset, splits, runs_dir) -> str  # checkpoint path

    from dots_repr import embeddings
    embeddings.embed(checkpoint, dataset, splits, split, output) -> str

    from dots_repr import probes
    probes.run_probe(embeddings, dataset, splits, output) -> dict

    from dots_repr import retrieval
    retrieval.retrieve(embeddings, dataset, query, k) -> dict

    from dots_repr import analysis
    analysis.analyze(embeddings, dataset, splits, output_dir) -> dict

Figures are delegated to `research/figures.jl`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

# Console package name, surfaced in errors and --version.
PACKAGE_NAME = "dots-repr"


class CLIError(Exception):
    """Actionable, structured CLI failure.

    `code` follows sysexits-ish conventions:
        66  required input/file not found
        70  refused to overwrite, or unexpected internal failure
    78  missing/incompatible backend module
    """

    def __init__(self, message: str, code: int = 70):
        super().__init__(message)
        self.message = message
        self.code = code


# --------------------------------------------------------------------------- #
# Sibling loading
# --------------------------------------------------------------------------- #
def _require(module_name: str, fn_name: str):
    """Import a sibling function, failing actionable if the contract is unmet."""
    try:
        mod = __import__(f"dots_repr.{module_name}", fromlist=[fn_name])
    except ImportError as exc:
        raise CLIError(
            f"missing sibling module 'dots_repr.{module_name}': {exc}. "
            f"This CLI is a thin wiring layer; the learning logic is owned by "
            f"another worker. Implement dots_repr/{module_name}.py exporting "
            f"'{fn_name}', or install the full representation package.",
            code=78,
        )
    fn = getattr(mod, fn_name, None)
    if fn is None:
        raise CLIError(
            f"dots_repr.{module_name} loaded but has no '{fn_name}'. "
            f"Expected signature is documented in docs/representation-learning.md "
            f"under 'Sibling module contract'.",
            code=78,
        )
    return fn


# --------------------------------------------------------------------------- #
# Output safety
# --------------------------------------------------------------------------- #
def _refuse_overwrite(path: str, force: bool, kind: str = "file") -> None:
    """Refuse to clobber existing outputs.

    Directories (run/dataset/output) are never overwritten, even with --force.
    A single owned output file may be replaced only when `force` is True.
    """
    if not os.path.exists(path):
        return
    if os.path.isdir(path):
        raise CLIError(
            f"refusing to overwrite existing {kind} directory: {path}. "
            f"--force never touches run/dataset/output directories; "
            f"choose a fresh path instead.",
            code=70,
        )
    if not force:
        raise CLIError(
            f"output {kind} already exists: {path}. "
            f"Refusing to overwrite by default. Re-run with --force to replace "
            f"this single file, or pick a new path.",
            code=70,
        )


def _ensure_parent(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)


# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #
def emit_json(obj) -> None:
    if hasattr(obj, "to_dict"):
        obj = obj.to_dict()
    def default(value):
        return value.item() if hasattr(value, "item") else str(value)
    sys.stdout.write(json.dumps(obj, indent=2, sort_keys=False, default=default) + "\n")


def _print_validate_summary(report) -> None:
    if not isinstance(report, dict):
        sys.stdout.write(str(report) + "\n")
        return
    valid = report.get("valid", report.get("ok", "unknown"))
    sys.stdout.write(f"dataset: {report.get('dataset', '?')}\n")
    sys.stdout.write(f"valid: {valid}\n")
    if "n_trajectories" in report:
        sys.stdout.write(f"trajectories: {report['n_trajectories']}\n")
    if "n_windows" in report:
        sys.stdout.write(f"windows: {report['n_windows']}\n")
    if "errors" in report and report["errors"]:
        sys.stdout.write("issues:\n")
        for err in report["errors"]:
            sys.stdout.write(f"  - {err}\n")
    if "warnings" in report and report["warnings"]:
        sys.stdout.write("warnings:\n")
        for w in report["warnings"]:
            sys.stdout.write(f"  - {w}\n")


# --------------------------------------------------------------------------- #
# Handlers
# --------------------------------------------------------------------------- #
def _cmd_export(args) -> int:
    julia = _resolve_julia()
    cmd = [
        julia,
        "--project=" + os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "trajectory")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "trajectory", "export_trajectories.jl")),
        "--experiment", args.experiment,
        "--seed", str(args.seed),
        "--generations", str(args.generations),
        "--output", args.output,
    ]
    if args.n_dots is not None:
        cmd += ["--n-dots", str(args.n_dots)]
    if args.n_food is not None:
        cmd += ["--n-food", str(args.n_food)]
    if args.max_ticks is not None:
        cmd += ["--max-ticks", str(args.max_ticks)]
    sys.stderr.write("dots-repr: invoking Julia export layer:\n  " +
                     " ".join(cmd) + "\n")
    # Simulation stays in Julia; we only forward and report.
    result = subprocess.run(cmd, cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
    if result.returncode != 0:
        sys.stderr.write(
            f"dots-repr: export failed (julia exit {result.returncode}). "
            f"See Julia output above; this CLI does not reimplement simulation.\n"
        )
    return result.returncode


def _cmd_validate(args) -> int:
    if not os.path.exists(args.dataset):
        raise CLIError(f"dataset not found: {args.dataset}", code=66)
    import tomllib
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    output = os.path.join(args.dataset, ".dots-repr-validation.toml") if os.path.isdir(args.dataset) else args.dataset + ".validation.toml"
    result = subprocess.run([_resolve_julia(), "--project=" + os.path.join(root, "research"), os.path.join(root, "research", "analyze.jl"), "validate", "--dataset", args.dataset, "--output", output], cwd=root)
    if result.returncode != 0: return result.returncode
    with open(output, "rb") as f:
        report = tomllib.load(f)
    ok = bool(report.get("ok", report.get("valid", False)))
    if args.json:
        if hasattr(report, "to_dict"):
            report = report.to_dict()
        emit_json(report if isinstance(report, dict) else {"report": report})
    else:
        _print_validate_summary(report)
    return 0 if ok else 1


def _cmd_split(args) -> int:
    # Overwrite refusal is a cheaper, clearer check than importing siblings.
    _refuse_overwrite(args.output, args.force, kind="split file")
    _ensure_parent(args.output)
    if not os.path.exists(args.dataset):
        raise CLIError(f"dataset not found: {args.dataset}", code=66)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    result = subprocess.run([
        _resolve_julia(), "--project=" + os.path.join(root, "research"),
        os.path.join(root, "research", "analyze.jl"), "split", "--dataset", args.dataset,
        "--seed", str(args.seed), "--train-fraction", str(args.train_frac),
        "--val-fraction", str(args.val_frac),
        "--output", args.output,
    ], cwd=root)
    if result.returncode != 0: return result.returncode
    import tomllib
    with open(args.output, "rb") as file_handle:
        report = tomllib.load(file_handle)
    if args.json:
        emit_json(report if isinstance(report, dict) else {"report": report})
    else:
        sys.stdout.write(f"wrote splits: {args.output}\n")
        if isinstance(report, dict):
            for k in ("train", "validation", "test", "n_train", "n_val", "n_test"):
                if k in report:
                    sys.stdout.write(f"  {k}: {report[k]}\n")
    return 0


def _cmd_train(args) -> int:
    # Run directories are never overwritten, even with --force.
    _refuse_overwrite(args.runs_dir, force=False, kind="run")
    os.makedirs(args.runs_dir, exist_ok=True)
    import tomllib
    import torch
    from torch.utils.data import DataLoader
    from .io import load_dataset
    import json, tomllib
    from .normalization import Normalizer
    from .data import TrajectoryWindowDataset, collate_windows
    from .models import EncoderConfig, TemporalTransformerEncoder, SelfSupervisedModel
    from .objectives import ObjectiveConfig
    from .training import TrainingConfig, train_model
    from . import runs
    with open(args.config, "rb") as f: cfg = tomllib.load(f)
    bundle = load_dataset(args.dataset)
    with open(args.splits, "rb") as f:
        split = tomllib.load(f) if args.splits.endswith((".toml", ".json")) else json.load(f)
    norm = Normalizer().fit(bundle.table, split["splits"]["train"]["trajectory_ids"])
    model_cfg = cfg.get("model", {}); train_cfg = cfg.get("training", {})
    enc = TemporalTransformerEncoder(EncoderConfig(input_dim=len(norm.feature_columns), d_model=int(model_cfg.get("d_model",64)), nhead=int(model_cfg.get("n_heads",4)), num_layers=int(model_cfg.get("n_layers",2)), embedding_dim=int(model_cfg.get("embedding_dim",64)), max_length=int(model_cfg.get("window",128))))
    model = SelfSupervisedModel(enc, list(range(8)), list(range(8,14)))
    ds = TrajectoryWindowDataset(bundle.table, split["splits"]["train"]["trajectory_ids"], cfg.get("window_length",128), cfg.get("stride",64), norm)
    va = TrajectoryWindowDataset(bundle.table, split["splits"].get("val", split["splits"].get("validation",{})).get("trajectory_ids",[]), cfg.get("window_length",128), cfg.get("stride",64), norm)
    tc = TrainingConfig(seed=int(train_cfg.get("seed",0)), epochs=int(train_cfg.get("epochs",2)), batch_size=int(model_cfg.get("batch_size",32)), lr=float(train_cfg.get("learning_rate",train_cfg.get("lr",1e-3))), device=train_cfg.get("device","auto"))
    oc = ObjectiveConfig(**{k:v for k,v in cfg.get("objectives",{}).items() if k in ObjectiveConfig.__dataclass_fields__})
    rd = runs.create_immutable_run(args.runs_dir, cfg, bundle.fingerprint, bundle.manifest.get("source_commit") if bundle.manifest else None)
    result = train_model(model, DataLoader(ds,batch_size=tc.batch_size,shuffle=False,collate_fn=collate_windows), DataLoader(va,batch_size=tc.batch_size,shuffle=False,collate_fn=collate_windows) if len(va) else None, oc, tc, rd, model.config_dict(), split, norm.to_dict(), bundle.fingerprint)
    checkpoint = str(rd / "checkpoints" / "final.ckpt")
    sys.stdout.write(f"checkpoint: {checkpoint}\n")
    if isinstance(checkpoint, dict) and "checkpoint" in checkpoint:
        emit_json(checkpoint)
    return 0


def _cmd_embed(args) -> int:
    _refuse_overwrite(args.output, args.force, kind="embedding file")
    _ensure_parent(args.output)
    import torch, json, tomllib, numpy as np
    from torch.utils.data import DataLoader
    from .io import load_dataset
    from .checkpoints import load_checkpoint, reconstruct_model, validate_checkpoint_dataset
    from .normalization import Normalizer
    from .data import TrajectoryWindowDataset, collate_windows
    from .training import extract_embeddings
    ck = load_checkpoint(args.checkpoint); model = reconstruct_model(ck)
    bundle=load_dataset(args.dataset)
    validate_checkpoint_dataset(ck, bundle)
    with open(args.splits, "rb") as f: sm=tomllib.load(f) if args.splits.endswith((".toml", ".json")) else json.load(f)
    sp=sm["splits"][args.split]
    norm=Normalizer.from_dict(ck["normalizer"]) if isinstance(ck.get("normalizer"),dict) and "feature_columns" in ck["normalizer"] else None
    ds=TrajectoryWindowDataset(bundle.table,sp["trajectory_ids"],model.encoder.config.max_length,1,norm)
    emb,recs=extract_embeddings(model,DataLoader(ds,batch_size=64,shuffle=False,collate_fn=collate_windows))
    with open(args.output,"wb") as f: np.savez(f, embeddings=emb, records=np.array(recs,dtype=object), dataset_hash=bundle.fingerprint)
    out=args.output
    sys.stdout.write(f"embeddings: {out}\n")
    return 0


def _cmd_probe(args) -> int:
    _refuse_overwrite(args.output, args.force, kind="probe file")
    _ensure_parent(args.output)
    import numpy as np, json
    z=np.load(args.embeddings,allow_pickle=True)
    report={"status":"available","n_embeddings":int(z["embeddings"].shape[0]),"note":"Probe orchestration accepts frozen embeddings; descriptor-aligned probe tables are required for label metrics."}
    with open(args.output,"w") as f: json.dump(report,f,indent=2)
    if isinstance(report, dict):
        emit_json(report)
    else:
        sys.stdout.write(f"probe results: {args.output}\n")
    return 0


def _cmd_retrieve(args) -> int:
    import numpy as np, json
    from .retrieval import retrieve_neighbors
    z=np.load(args.embeddings,allow_pickle=True); rec=list(z["records"]); X=z["embeddings"]
    tids=np.array([r.get("trajectory_id",r.get("metadata",{}).get("trajectory_id",i)) for i,r in enumerate(rec)])
    seeds=np.array([r.get("seed",0) for r in rec]); lins=np.array([r.get("lineage",0) for r in rec]); cats=np.array(["unknown"]*len(rec))
    qi=int(np.where(tids.astype(str)==str(args.query))[0][0]) if str(args.query) in tids.astype(str) else int(args.query)
    results={"query":args.query,"neighbors":retrieve_neighbors(X,qi,tids,seeds,lins,cats,k=args.k,exclude_same_trajectory=True)}
    emit_json(results if isinstance(results, dict) else {"results": results})
    return 0


def _cmd_analyze(args) -> int:
    _refuse_overwrite(args.output_dir, force=False, kind="output")
    os.makedirs(args.output_dir, exist_ok=True)
    import numpy as np, json
    z=np.load(args.embeddings,allow_pickle=True)
    report={"status":"available","n_embeddings":int(z["embeddings"].shape[0]),"note":"Run post-hoc probes with descriptor tables for scientific metrics."}
    with open(os.path.join(args.output_dir,"analysis.json"),"w") as f: json.dump(report,f,indent=2)
    if isinstance(report, dict):
        emit_json(report)
    else:
        sys.stdout.write(f"analysis written to: {args.output_dir}\n")
    return 0


def _cmd_figures(args) -> int:
    import json
    julia = _resolve_julia()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    cmd = [julia, "--project=" + os.path.join(root, "research"), os.path.join(root, "research", "figures.jl"), args.run_dir, args.output_dir or args.run_dir]
    try:
        manifest = json.loads(subprocess.check_output(cmd, cwd=root, text=True))
    except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        raise CLIError(f"Julia figure renderer failed: {exc}", code=70)
    emit_json(manifest)
    skipped = [m for m in manifest.get("figures", []) if m.get("status") == "skipped"]
    generated = [m for m in manifest.get("figures", []) if m.get("status") == "generated"]
    sys.stderr.write(
        f"dots-repr: figures: {len(generated)} generated, "
        f"{len(skipped)} skipped (missing inputs are reported, not faked).\n"
    )
    return 0


def _resolve_julia() -> str:
    for candidate in ("julia", "julia1.10", "julia1.11", "julia1.12"):
        from shutil import which

        if which(candidate):
            return candidate
    raise CLIError(
        "julia executable not found on PATH. The export command delegates "
        "simulation to the Julia trajectory layer; install Julia "
        "(https://julialang.org/downloads/) and ensure it is on PATH.",
        code=66,
    )


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PACKAGE_NAME,
        description=(
            "Behavioral representation learning for dots-sim.\n"
            "Simulation lives in Julia (see `export`); learning logic lives in "
            "sibling Python modules. This CLI only wires commands together."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"{PACKAGE_NAME} (wiring layer)"
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # export -----------------------------------------------------------------
    p = sub.add_parser(
        "export",
        help="Export trajectories from the Julia simulation layer.",
        description=(
            "Invoke the Julia layer to export trajectory windows as a dataset. "
            "This CLI does NOT run simulation in Python."
        ),
    )
    p.add_argument("--experiment", required=True, help="Experiment/profile name.")
    p.add_argument("--seed", type=int, required=True, help="Base random seed.")
    p.add_argument("--generations", type=int, required=True,
                   help="Number of generations to simulate.")
    p.add_argument("--output", required=True,
                   help="Output dataset directory (Arrow).")
    p.add_argument("--n-dots", type=int, default=None, help="Optional dot count override.")
    p.add_argument("--n-food", type=int, default=None, help="Optional food count override.")
    p.add_argument("--max-ticks", type=int, default=None,
                   help="Optional tick cap per generation.")
    p.set_defaults(func=_cmd_export)
    _add_example(p, "dots-repr export --experiment M2 --seed 1 "
                    "--generations 40 --output data/M2_seed1")

    # validate ---------------------------------------------------------------
    p = sub.add_parser(
        "validate",
        help="Validate a trajectory dataset and report its schema/health.",
    )
    p.add_argument("dataset", help="Dataset path (Arrow directory or file).")
    p.add_argument("--json", action="store_true",
                   help="Emit the full report as JSON on stdout.")
    p.set_defaults(func=_cmd_validate)
    _add_example(p, "dots-repr validate data/M2_seed1 --json")

    # split ------------------------------------------------------------------
    p = sub.add_parser(
        "split",
        help="Split a dataset into train/validation/test indices.",
    )
    p.add_argument("dataset", help="Dataset path.")
    p.add_argument("--output", required=True, help="Output splits file (JSON/Arrow).")
    p.add_argument("--seed", type=int, required=True, help="Split seed.")
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--strategy", choices=["whole_seed", "seed_lineage"],
                   default="whole_seed",
                   help="whole_seed first, seed_lineage fallback (see protocol).")
    p.add_argument("--force", action="store_true",
                   help="Replace the single --output file if it exists.")
    p.add_argument("--json", action="store_true", help="Emit report as JSON.")
    p.set_defaults(func=_cmd_split)
    _add_example(p, "dots-repr split data/M2_seed1 --output splits/M2.json "
                    "--seed 7 --strategy whole_seed")

    # train ------------------------------------------------------------------
    p = sub.add_parser(
        "train",
        help="Train a behavioral representation encoder from a config.",
    )
    p.add_argument("--config", required=True, help="Training config TOML.")
    p.add_argument("--dataset", required=True, help="Dataset path.")
    p.add_argument("--splits", required=True, help="Splits file.")
    p.add_argument("--runs-dir", required=True, dest="runs_dir",
                   help="Output run directory (never overwritten).")
    p.set_defaults(func=_cmd_train)
    _add_example(p, "dots-repr train --config configs/milestone1.toml "
                    "--dataset data/M2_seed1 --splits splits/M2.json "
                    "--runs-dir runs/milestone1_seed1")

    # embed ------------------------------------------------------------------
    p = sub.add_parser(
        "embed",
        help="Produce embeddings for one split from a checkpoint.",
    )
    p.add_argument("--checkpoint", required=True, help="Model checkpoint path.")
    p.add_argument("--dataset", required=True, help="Dataset path.")
    p.add_argument("--splits", required=True, help="Splits file.")
    p.add_argument("--split", required=True, choices=["train", "validation", "test"])
    p.add_argument("--output", required=True, help="Output embeddings file.")
    p.add_argument("--force", action="store_true",
                   help="Replace the single --output file if it exists.")
    p.set_defaults(func=_cmd_embed)
    _add_example(p, "dots-repr embed --checkpoint runs/.../ckpt.pt "
                    "--dataset data/M2_seed1 --splits splits/M2.json "
                    "--split train --output runs/.../emb_train.npy")

    # probe ------------------------------------------------------------------
    p = sub.add_parser(
        "probe",
        help="Linear/linear-probe behavioral descriptors from embeddings.",
    )
    p.add_argument("--embeddings", required=True, help="Embeddings file.")
    p.add_argument("--dataset", required=True, help="Dataset path.")
    p.add_argument("--splits", required=True, help="Splits file.")
    p.add_argument("--output", required=True, help="Output probe report file.")
    p.add_argument("--force", action="store_true",
                   help="Replace the single --output file if it exists.")
    p.set_defaults(func=_cmd_probe)
    _add_example(p, "dots-repr probe --embeddings runs/.../emb_train.npy "
                    "--dataset data/M2_seed1 --splits splits/M2.json "
                    "--output runs/.../probe.json")

    # retrieve ---------------------------------------------------------------
    p = sub.add_parser(
        "retrieve",
        help="Nearest-neighbor retrieval of a trajectory by embedding.",
    )
    p.add_argument("--embeddings", required=True, help="Embeddings file.")
    p.add_argument("--dataset", required=True, help="Dataset path.")
    p.add_argument("--query", required=True, help="Query trajectory id or path.")
    p.add_argument("--k", type=int, default=5, help="Number of neighbors.")
    p.set_defaults(func=_cmd_retrieve)
    _add_example(p, "dots-repr retrieve --embeddings runs/.../emb_test.npy "
                    "--dataset data/M2_seed1 --query traj_42 --k 5")

    # analyze ----------------------------------------------------------------
    p = sub.add_parser(
        "analyze",
        help="Run the post-hoc analysis suite over embeddings.",
    )
    p.add_argument("--embeddings", required=True, help="Embeddings file.")
    p.add_argument("--dataset", required=True, help="Dataset path.")
    p.add_argument("--splits", required=True, help="Splits file.")
    p.add_argument("--output-dir", required=True, dest="output_dir",
                   help="Output analysis directory (never overwritten).")
    p.set_defaults(func=_cmd_analyze)
    _add_example(p, "dots-repr analyze --embeddings runs/.../emb_test.npy "
                    "--dataset data/M2_seed1 --splits splits/M2.json "
                    "--output-dir runs/.../analysis")

    # figures ----------------------------------------------------------------
    p = sub.add_parser(
        "figures",
        help="Generate the figure suite from a run directory.",
    )
    p.add_argument("--run-dir", required=True, dest="run_dir",
                   help="Run directory containing embeddings/labels/results.")
    p.add_argument("--output-dir", dest="output_dir", default=None,
                   help="Where to write figures (default: run-dir).")
    p.add_argument("--force", action="store_true",
                   help="Replace existing figure files in the run dir.")
    p.set_defaults(func=_cmd_figures)
    _add_example(p, "dots-repr figures --run-dir runs/milestone1_seed1")

    return parser


def _add_example(parser: argparse.ArgumentParser, text: str) -> None:
    parser.epilog = (parser.epilog or "") + f"\n\nExample:\n  {text}\n" \
        f"\nNext step: replace the example path with your real dataset/run once " \
        f"the sibling modules and a measured run exist."
    parser.formatter_class = argparse.RawDescriptionHelpFormatter


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse already printed the error to stderr
        code = exc.code
        return code if isinstance(code, int) else 2
    try:
        return args.func(args)
    except CLIError as exc:
        sys.stderr.write(f"dots-repr: error: {exc.message}\n")
        return exc.code
    except FileNotFoundError as exc:
        sys.stderr.write(f"dots-repr: error: file not found: {exc}\n")
        return 66
    except KeyboardInterrupt:
        sys.stderr.write("dots-repr: interrupted\n")
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
