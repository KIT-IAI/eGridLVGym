"""Run protocol: commit, library versions, seeds, week split and price file of a training or evaluation run."""
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata

from egridlv_gym.envs import splits

PACKAGES = ("numpy", "torch", "gymnasium", "stable_baselines3", "sb3_contrib", "pandapower", "simbench", "pandas",
            "mo_gymnasium", "morl_baselines")


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def collect(**extra):
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p.replace("_", "-"))
        except metadata.PackageNotFoundError:
            continue
    try:
        import torch
        deterministic = {"torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                         "cudnn_deterministic": torch.backends.cudnn.deterministic,
                         "cudnn_benchmark": torch.backends.cudnn.benchmark,
                         "torch_num_threads": torch.get_num_threads()}
    except ImportError:
        deterministic = {}
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
        "commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": _git("status", "--porcelain", "--untracked-files=no", "--", "egridlv_gym", "utils",
                                    "train.py", "train_mo.py", "evaluation.py", "evaluation_mo.py"),
        "host": platform.node(),
        "python": platform.python_version(),
        "versions": versions,
        "determinism": deterministic,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "week_split": {"train": splits.TRAIN_WEEKS, "validation": splits.VALIDATION_WEEKS, "test": splits.TEST_WEEKS,
                       "week_start_days": splits.WEEK_START_DAYS},
        "price_file": splits.PRICE_FILE,
        "price_years": list(splits.PRICE_YEARS),
        "price_year_offsets": splits.PRICE_YEAR_OFFSETS,
        **extra,
    }


def write(path, **extra):
    """Write the protocol to `path` (JSON) and return it."""
    record = collect(**extra)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(record, f, indent=2, default=str)
    return record
