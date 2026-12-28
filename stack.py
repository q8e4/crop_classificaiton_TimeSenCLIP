#!/usr/bin/env python
"""Print the library versions this environment resolved to.

Baked into the image at build time as /opt/stack.txt, and reachable live with
`./run.sh stack`. Result files record the same fields, so a number on disk can
always be matched to the stack that produced it -- the thing whose absence made
the December 2026 figures take a day to explain.
"""
import importlib.metadata as md
import sys

PACKAGES = ("torch", "numpy", "scipy", "scikit-learn", "pandas", "h5py",
            "einops", "joblib", "earthengine-api", "matplotlib")


def versions():
    out = {"python": sys.version.split()[0]}
    for pkg in PACKAGES:
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


if __name__ == "__main__":
    for k, v in versions().items():
        print(f"{k:<16} {v or '-'}")
