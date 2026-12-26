"""Profile periodic ADAS/VR/AR requests with runtime-enforced SLOs."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "srcs"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from scripts.dac2027.common.cli import parse_slo_arguments
from scripts.dac2027.common.experiment import run_slo_profile


def main(args=None):
    return run_slo_profile(args)


if __name__ == "__main__":
    main(parse_slo_arguments())
