"""Draw response times, Spatial ablation speedups and task resource utilization."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dac2027.common.cli import CACHE_DIR, parse_visualize_arguments
from scripts.dac2027.common.visualization import visualize_profile


def main(args):
    """Read an existing directory, falling back to its name in the profile cache."""
    profile_dir = Path(args["profile_dir"]).expanduser()
    if not profile_dir.is_dir():
        cached_dir = CACHE_DIR / profile_dir.name
        if not cached_dir.is_dir():
            raise FileNotFoundError(f"Profile directory not found: {profile_dir} or {cached_dir}.")
        profile_dir = cached_dir
    return visualize_profile(profile_dir.resolve())


if __name__ == "__main__":
    main(parse_visualize_arguments())
