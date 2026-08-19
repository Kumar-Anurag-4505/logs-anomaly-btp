import importlib.metadata
import os
import platform
import random
import subprocess
import sys
from typing import Any, Dict
import numpy as np


def set_seed(seed: int = 42) -> None:
    """
    Sets random seed across python random, numpy, and PyTorch for deterministic reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_git_commit_hash() -> str:
    """Returns current git commit hash if running inside a Git repository."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def get_package_version(package_name: str) -> str:
    """Returns installed version of python package."""
    try:
        return importlib.metadata.version(package_name)
    except Exception:
        return "not_installed"


def collect_environment_info() -> Dict[str, Any]:
    """
    Collects full software and environment metadata for experiment reproducibility.
    """
    cuda_available = False
    cuda_version = None
    torch_version = "not_installed"

    try:
        import torch

        torch_version = torch.__version__
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            cuda_version = torch.version.cuda
    except ImportError:
        pass

    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "os": sys.platform,
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "git_commit_hash": get_git_commit_hash(),
        "packages": {
            "numpy": get_package_version("numpy"),
            "transformers": get_package_version("transformers"),
            "torch": get_package_version("torch"),
            "sentence_transformers": get_package_version("sentence_transformers"),
        },
    }
