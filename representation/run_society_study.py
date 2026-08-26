"""Small reproducible end-to-end Society study driver.

This intentionally uses explicit, modest defaults for a CPU smoke/scientific
pilot. Larger runs should pass the same commands with more seeds and generations.
"""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root", default="study/society")
    p.add_argument("--seeds", nargs="+", type=int, default=[101,102,103])
    p.add_argument("--generations", type=int, default=5)
    p.add_argument("--n-dots", type=int, default=20)
    p.add_argument("--n-food", type=int, default=12)
    p.add_argument("--max-ticks", type=int, default=80)
    args=p.parse_args(); root=Path(args.root); root.mkdir(parents=True, exist_ok=False)
    repo=Path(__file__).resolve().parents[2]; data=[]
    for seed in args.seeds:
        out=root/f"dataset_seed_{seed}"
        subprocess.run([sys.executable,"-m","dots_repr","export","--experiment","society","--seed",str(seed),"--generations",str(args.generations),"--output",str(out),"--n-dots",str(args.n_dots),"--n-food",str(args.n_food),"--max-ticks",str(args.max_ticks)],cwd=Path(__file__).resolve().parent,check=True)
        data.append(str(out))
    print("\n".join(data))
if __name__ == "__main__": main()
