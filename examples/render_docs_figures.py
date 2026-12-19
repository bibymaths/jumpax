"""Render every documentation figure by running the tutorial scripts in fresh processes.

Each script configures JAX precision at import time, so they run in separate interpreters.

    python examples/render_docs_figures.py --output docs/assets/figures [--quick] [--only small medium]
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = {
    "small": "tutorial_small.py",
    "medium": "tutorial_medium.py",
    "large": "tutorial_large.py",
    "gallery": "plotting_gallery.py",
    "diagnostics": "plot_diagnostics.py",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="Tiny settings for smoke tests")
    parser.add_argument("--only", nargs="+", choices=sorted(SCRIPTS), default=sorted(SCRIPTS))
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    for name in args.only:
        command = [sys.executable, str(here / SCRIPTS[name]), "--output", str(args.output)]
        if args.quick and name != "diagnostics":
            command.append("--quick")
        started = time.perf_counter()
        subprocess.run(command, check=True)
        print(f"{name}: {time.perf_counter() - started:.1f}s", flush=True)
    # Keep only images in the docs tree; tables and arrays are printed or regenerated on demand.
    for path in args.output.iterdir():
        if path.suffix not in {".png", ".svg"}:
            print(f"removing intermediate file {path.name}")
            path.unlink()


if __name__ == "__main__":
    main()
