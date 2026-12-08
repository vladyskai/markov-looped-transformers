"""Looped transformers on Markov chains."""
import os
import sys

# cuBLAS is bitwise deterministic only with this workspace setting, and the variable must be in the
# environment before torch loads the CUDA libraries (see src/train.py). It is set here so that every
# entry point of the package (training, analysis, tests) gets it.
if "torch" not in sys.modules:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["_CUBLAS_SET_BEFORE_TORCH"] = "1"
