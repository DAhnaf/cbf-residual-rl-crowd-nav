"""Make the flat modules in src/ importable as they are in the notebook
(`from cbf import cbf_filter`, `from crowd_env2 import CrowdNavCBFEnv`, ...)."""
import os
import sys

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
