"""Read saved cross-encoder logits in the original order of candidate spans."""
import numpy as np


def logits(cache, mode, part):
    return [np.load(cache / f"tf_{mode}_4_{tag}.npz")[part] for tag in ["Qwen3-8B-Base", "ruRoberta-large"]]
