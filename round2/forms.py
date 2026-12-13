"""Final automatic postprocessor using only H04 and H07, without blind readings."""

import argparse
from pathlib import Path
import numpy as np
from common import read, save
from evaluate import align


def choose(base, right_edge, expanded):
    return np.where(expanded != base, expanded, right_edge)


def main(w):
    dest = w / "forms"
    dest.mkdir(exist_ok=True, parents=True)
    for k in ("dev", "control", "val", "test"):
        d, _ = read(w, k)
        f = k + ".csv"
        p = choose(d.base.to_numpy(), align(w / "h04" / f, d), align(w / "h07" / f, d))
        save(d, p, dest / f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("private/round2"))
    main(parser.parse_args().work)
