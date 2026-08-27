"""Reproducibility helper: seed python, numpy, and torch RNGs together."""
from __future__ import annotations

import os
import random


def set_seed(seed: int) -> None:
    # [determinism fix, merged from discussion after v9] torch.manual_seed alone
    # does not make torch.sparse.mm (used throughout src/graph/gnn.py's RGCN
    # layers) or several other GPU ops bitwise-reproducible -- their reduction
    # order can vary run to run even with an identical seed, which is the
    # most likely explanation for "same --seed, different R@1" runs. Setting
    # CUBLAS_WORKSPACE_CONFIG only actually takes effect if set before CUDA
    # initializes, so this is necessary but not sufficient on its own if torch
    # has already touched the GPU in this process (e.g. an earlier cell) --
    # for a real guarantee, set it as a shell env var before launching Python,
    # not just here.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        # warn_only=True: report any op with no deterministic implementation
        # instead of raising. torch.sparse.mm's deterministic support varies by
        # torch/CUDA version -- failing the whole run over one non-deterministic
        # op would be worse than a warning for this codebase's purposes.
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            # older torch without the warn_only kwarg
            torch.use_deterministic_algorithms(True)
    except ImportError:
        pass
