"""Reproducible command-line entry point for the experiments."""

import argparse
import importlib.metadata
import json
from dataclasses import asdict, replace
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

from ..metrics import GEOMLOSS_TENSORIZED_DISTANCE_FLOOR
from .protocol import configurations, make_splits, run
from .references import reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("black-scholes", "moving-box"))
    parser.add_argument("--dim", type=int, choices=(1, 2), default=1)
    parser.add_argument("--observations", type=int, required=True)
    parser.add_argument("--method", choices=("jump", "factorized", "diffusion", "superposition",
                                             "tfm", "sde-matching"), required=True)
    parser.add_argument("--ablation", choices=("no-memory", "less-smoothing"))
    parser.add_argument("--split-sizes", metavar=("TRAIN", "VALIDATION", "TEST"), type=int, nargs=3,
                        default=(1024, 128, 128))
    parser.add_argument("--data-seed", type=int, default=2026)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--step-size", type=float)
    parser.add_argument("--eta-squared", type=float, help="Run one noise setting")
    parser.add_argument("--alpha", type=float, help="Run one superposition weight")
    parser.add_argument("--uniform-pairs", action="store_true", help="Sensitivity run with pair-uniform sampling")
    parser.add_argument("--float32", action="store_true")
    parser.add_argument("--output", type=Path, required=True, help="New directory for manifest and checkpoints")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", not args.float32)

    configs = configurations(args.dataset, args.dim, args.observations, args.method, ablation=args.ablation)
    if args.alpha is not None and (args.method != "superposition" or not 0 < args.alpha < 1):
        parser.error("--alpha requires superposition and a weight in (0, 1)")
    if args.eta_squared is not None and (not np.isfinite(args.eta_squared) or args.eta_squared <= 0
                                         or args.method == "sde-matching"):
        parser.error("--eta-squared requires a positive finite noise setting for a bridge model")
    if args.seeds is not None and (len(set(args.seeds)) != len(args.seeds)):
        parser.error("--seeds must be unique")
    if args.alpha is not None:
        configs = [config for config in configs if config.alpha == configs[0].alpha]
    if args.eta_squared is not None:
        configs = [config for config in configs if config.eta_squared == configs[0].eta_squared]
    overrides = {"epochs": args.epochs, "width": args.width, "batch_size": args.batch_size,
                 "max_step": args.step_size, "eta_squared": args.eta_squared, "alpha": args.alpha,
                 "uniform_pairs": args.uniform_pairs}
    configs = [replace(config, **{k: v for k, v in overrides.items() if v is not None}) for config in configs]
    seeds = args.seeds if args.seeds is not None else list(range(10 if args.dataset == "moving-box" else 5))
    split = make_splits(configs[0], args.data_seed, args.split_sizes)
    args.output.mkdir(parents=True, exist_ok=False)

    def save_checkpoint(config, seed, checkpoint):
        eqx.tree_serialise_leaves(args.output / f"seed-{seed}.eqx",
                                  (checkpoint.drift, checkpoint.jump, checkpoint.latent))

    report_eta = 0.1 if args.dataset == "moving-box" and args.eta_squared is None else None
    chosen, scores, candidates = run(configs, split, seeds, report_eta_squared=report_eta,
                                     save_checkpoint=save_checkpoint)
    mmd = [item["mmd"] for item in scores]
    manifest = {
        "source": "arXiv:2505.23215v2",
        "float64": not args.float32,
        "versions": {name: importlib.metadata.version(name) for name in ("jax", "equinox", "optax", "numpy", "scipy")},
        "data_seed": args.data_seed,
        "split_sizes": args.split_sizes,
        "ablation": args.ablation,
        "configuration": asdict(chosen),
        "candidates": [{"configuration": asdict(config), "validation": values}
                       for config, values in candidates],
        "runs": scores,
        "paper_comparison": reference(chosen, args.ablation),
        "metric": {"name": "negative-Euclidean half-energy",
                   "distance_floor": GEOMLOSS_TENSORIZED_DISTANCE_FLOOR},
        "test_mmd_mean": float(np.mean(mmd)),
        "test_mmd_sample_std": float(np.std(mmd, ddof=1)) if len(mmd) > 1 else None,
    }
    path = args.output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Test MMD {manifest['test_mmd_mean']:.6g} across {len(seeds)} seed(s). {path}")


if __name__ == "__main__":
    main()
