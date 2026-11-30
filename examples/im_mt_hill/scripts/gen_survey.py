#!/usr/bin/env python3
"""
Write the survey files of the hill inversion case.

    survey/receivers.txt       256 sites of the forward runs, 16 x 16 grid
                               every 250 m over x, y = -1875 ... 1875 m, 2.1 m
                               below the ground or hill surface (X east,
                               Y north, Z up, m)
    survey/receivers_im.txt    the 244 sites of the inversion: receivers.txt
                               without the 12 sites on the diagonal edges of
                               the flanks (|x| = |y|, 225 < |x| < 1000 m)
    survey/mt_frequencies.txt  the inversion frequencies: 300, 100, 30, 10, 3, 1 Hz

The grid is offset by 125 m from the origin, so no site lies on the foot
(|x| or |y| = 1000 m) or the top edge (225 m) of the hill.

Usage (from the repository root):
    python3 examples/im_mt_hill/scripts/gen_survey.py
"""
import os

import numpy as np

SURVEY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "survey")
FREQUENCIES = (300.0, 100.0, 30.0, 10.0, 3.0, 1.0)
DEPTH = 2.1


def surface(x, y):
    """Height of the ground: 450 m on the top, planar flanks, 0 beyond the foot."""
    m = np.maximum(np.abs(x), np.abs(y))
    return 450.0 * np.clip((1000.0 - m) / 775.0, 0.0, 1.0)


def main():
    axis = -1875.0 + 250.0 * np.arange(16)
    X, Y = np.meshgrid(axis, axis, indexing="xy")
    X, Y = X.ravel(), Y.ravel()
    Z = surface(X, Y) - DEPTH
    m = np.maximum(np.abs(X), np.abs(Y))
    edge = (np.abs(X) == np.abs(Y)) & (m > 225.0) & (m < 1000.0)
    for name, keep, note in (("receivers.txt", np.ones(len(X), bool), "forward runs"),
                             ("receivers_im.txt", ~edge, "inversion, no site on the diagonal flank edges")):
        with open(os.path.join(SURVEY, name), "w") as f:
            f.write(f"# X (east)  Y (north)  Z (up), m; {keep.sum()} sites, {DEPTH} m below the surface ({note})\n")
            for x, y, z in zip(X[keep], Y[keep], Z[keep]):
                f.write(f"{x:10.1f} {y:10.1f} {z:10.4f}\n")
    with open(os.path.join(SURVEY, "mt_frequencies.txt"), "w") as f:
        f.write("# Frequencies (Hz)\n")
        for fr in FREQUENCIES:
            f.write(f"{fr:g}\n")
    print(f"wrote {len(X)} receivers ({(~edge).sum()} for the inversion), {len(FREQUENCIES)} frequencies "
          f"to {os.path.normpath(SURVEY)}")


if __name__ == "__main__":
    main()
