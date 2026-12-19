"""Run from any directory using a Python environment with requirements.txt."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

STEPS = ("data", "network", "network_eval", "network_book", "network_overlap",
         "network_variants", "network_single", "signature", "signature_check", "signature_opt",
         "signature_placebo", "peer", "spillover", "aligned", "correction", "report")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", choices=STEPS, default="data",
                        help="Reuse existing artifacts up to this step")
    start = STEPS.index(parser.parse_args().start)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for module in ["test_leadlag"] + ["leadlag." + step for step in STEPS[start:]]:
        print(f"Running {module}", flush=True)
        subprocess.run([sys.executable, "-B", "-m", module], check=True, env=env,
                       cwd=Path(__file__).resolve().parent)


if __name__ == "__main__":
    main()
