#!/usr/bin/env python3
"""Layered MT test for im.mt: retagged mesh and analytic 1D observed data.

    retag     tag every tetrahedron of a gmsh 2.2 mesh by its centroid:
              1 layer 1 (-600 < z < 0), 2 layer 2 (z < -600), 3 air (z > 0),
              4 block (|x|, |y| < 300, -450 < z < -150, inside layer 1)
    observed  write the impedance and tipper of the 1D model (layer 1 over
              the layer 2 half-space) at every receiver and frequency, in
              the PETGEM frame, with /Zxy_error and /Zyx_error = 8 % |Z|

Usage:
    python3 make_case.py retag <src.msh> <dst.msh>
    python3 make_case.py observed <receivers.txt> <frequencies.txt> <sigmas.txt> <observed.h5>
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples", "shared"))
import retag_mesh  # noqa: E402

MU = 4.0e-7 * np.pi
Z_INTERFACE = -600.0
BLOCK = (-300.0, 300.0, -300.0, 300.0, -450.0, -150.0)
NAMES = {1: "Layer1", 2: "Layer2", 3: "Air", 4: "Block"}
Z_ERROR = 0.08


def classify(c, k, true_model):
    """Physical tag of a tetrahedron from its centroid."""
    x, y, z = c
    if BLOCK[0] < x < BLOCK[1] and BLOCK[2] < y < BLOCK[3] and BLOCK[4] < z < BLOCK[5]:
        return 4
    if z > 0.0:
        return 3
    return 1 if z > Z_INTERFACE else 2


def layered_impedance(freq, sigma, thickness):
    """Surface Zxy of a layered earth in the PETGEM frame (z up); Zyx = -Zxy.

    sigma lists the layers from the top, the last one a half-space; thickness
    lists the thicknesses of all but the last. Per layer k = sqrt(-i w mu sigma)
    and zeta = -k / sigma; upward, Z = zeta (Z_b + zeta tanh(k h)) / (zeta + Z_b tanh(k h)).
    """
    omega = 2.0 * np.pi * freq
    k = np.sqrt(-1j * omega * MU * sigma[-1])
    z = -k / sigma[-1]
    for s, h in zip(sigma[-2::-1], thickness[::-1]):
        k = np.sqrt(-1j * omega * MU * s)
        zeta = -k / s
        t = np.tanh(k * h)
        z = zeta * (z + zeta * t) / (zeta + z * t)
    return z


def write_observed(receivers, frequencies, sigmas, out):
    rec = np.atleast_2d(np.loadtxt(receivers))
    freqs = np.atleast_1d(np.loadtxt(frequencies))
    table = np.loadtxt(sigmas)
    sigma = np.array([table[0, 0], table[1, 0]])
    zxy = np.array([layered_impedance(f, sigma, [-Z_INTERFACE]) for f in freqs])
    shape = (freqs.size, rec.shape[0])
    data = {"Zxx": np.zeros(shape, complex), "Zxy": np.repeat(zxy[:, None], shape[1], axis=1),
            "Zyy": np.zeros(shape, complex), "Tzx": np.zeros(shape, complex), "Tzy": np.zeros(shape, complex)}
    data["Zyx"] = -data["Zxy"]
    with h5py.File(out, "w") as f:
        for name, values in data.items():
            f.create_dataset(name, data=values)
        for name in ("Zxy", "Zyx"):
            f.create_dataset(f"{name}_error", data=Z_ERROR * np.abs(data[name]))
        f.create_dataset("frequencies", data=freqs)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "retag":
        used, n = retag_mesh.retag(sys.argv[2], sys.argv[3], classify, NAMES, None, False)
        if used != set(NAMES):
            sys.exit(f"ERROR: tags {sorted(used)} in {sys.argv[3]}, expected {sorted(NAMES)}")
    elif len(sys.argv) == 6 and sys.argv[1] == "observed":
        write_observed(*sys.argv[2:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
