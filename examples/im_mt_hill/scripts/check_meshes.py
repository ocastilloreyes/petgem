#!/usr/bin/env python3
"""
Noise-free checks of the hill forward responses.

Differences in units of the standard error s = floor sqrt(|Zxy Zyx|), with
the floor of the block stage (0.025) unless -floor is given, over the 244
inversion sites (survey/receivers_im.txt); RMS over
Zxx, Zxy, Zyx, Zyy, real and imaginary parts, as im.mt computes it:

    topography     topo  vs the 100 ohm-m half-space (rho_a = 100 ohm-m,
                   phi_xy = 135 deg, phi_yx = -45 deg, Zxx = Zyy = 0)
    mesh error     bg (true mesh) vs topo (inversion mesh): same model on the
                   two meshes, the modeling error of the block stage
    block anomaly  block vs bg (true mesh): the signal of the block stage

Per frequency it prints the RMS and the largest value over the sites, and
the largest apparent-resistivity and phase differences of the mesh error.
From the block anomaly it gives the RMS of the block stage at the true
background, sqrt(1 + anomaly^2).

Symmetry: the hill is symmetric under x -> -x, y -> -y and x <-> y, so
rho_xy(x, y) = rho_xy(-x, y) = rho_xy(x, -y) = rho_yx(y, x). The largest
deviation over these pairs and over the frequencies is printed per site class
(top, flank, diagonal flank edge, flat) for the 256 sites of
survey/receivers.txt; it measures the discretization error at the sites.

Missing response sets are skipped.

Usage (from the repository root):
    python3 examples/im_mt_hill/scripts/check_meshes.py [-floor 0.025]
"""
import argparse
import os
import sys

import numpy as np

CASE_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(CASE_DIR, "..", "..", "utils"))
import functions as petgem  # noqa: E402

MU0 = 4.0e-7 * np.pi
RHO = 100.0
COMPONENTS = ("Zxx", "Zxy", "Zyx", "Zyy")


def read(model, freq):
    path = os.path.join(CASE_DIR, "outputs", f"{model}_mt_f{freq:g}.h5")
    return petgem.readMtResponses(path) if os.path.isfile(path) else None


def halfspace(freq, n):
    z = np.sqrt(2.0 * np.pi * freq * MU0 * RHO)
    zero = np.zeros(n, complex)
    return {"Zxx": zero, "Zyy": zero, "Zxy": z * np.exp(1j * np.radians(135.0)) * np.ones(n),
            "Zyx": z * np.exp(-1j * np.radians(45.0)) * np.ones(n)}


def nearest_site(sites, points):
    return np.argmin(np.linalg.norm(sites[:, None, :2] - points[None, :, :2], axis=-1), axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-floor", type=float, default=0.025, help="Impedance error floor of the units (default 0.025).")
    args = parser.parse_args()
    sites = np.loadtxt(os.path.join(CASE_DIR, "survey", "receivers.txt"))
    inv = nearest_site(sites, np.loadtxt(os.path.join(CASE_DIR, "survey", "receivers_im.txt")))
    freqs = [float(line) for line in open(os.path.join(CASE_DIR, "survey", "mt_frequencies.txt"))
             if line.strip() and not line.startswith("#")]
    x, y = sites[:, 0], sites[:, 1]
    mirror = [nearest_site(sites, np.stack([-x, y], -1)), nearest_site(sites, np.stack([x, -y], -1))]
    swap = nearest_site(sites, np.stack([y, x], -1))
    m = np.maximum(np.abs(x), np.abs(y))
    classes = {"top": m < 225.0, "flank": (m > 225.0) & (m < 1000.0) & (np.abs(x) != np.abs(y)),
               "flank edge": (m > 225.0) & (m < 1000.0) & (np.abs(x) == np.abs(y)), "flat": m > 1000.0}

    rows, total, symmetry = [], {"topography": [], "mesh error": [], "block anomaly": []}, {}
    for freq in freqs:
        resp = {name: read(name, freq) for name in ("topo", "bg", "block")}
        ref = resp["bg"] if resp["bg"] is not None else resp["topo"]
        if ref is None:
            continue
        s = args.floor * np.sqrt(np.abs(ref["Zxy"] * ref["Zyx"]))[inv]
        row = {"freq": freq}
        hs = halfspace(freq, len(sites))
        pairs = {"topography": ("topo", hs), "mesh error": ("bg", resp["topo"]), "block anomaly": ("block", resp["bg"])}
        for name, (a, b) in pairs.items():
            a = resp[a]
            if a is None or b is None:
                continue
            r = np.stack([np.abs(a[c][inv] - b[c][inv]) / s for c in COMPONENTS], -1)
            row[name] = (np.sqrt(np.mean(r ** 2) / 2.0), r.max())
            total[name].append(r)
        if resp["topo"] is not None and resp["bg"] is not None:
            bg, topo = resp["bg"], resp["topo"]
            row["rho/phase"] = (max(np.max(np.abs(np.abs(bg[c][inv]) ** 2 / np.abs(topo[c][inv]) ** 2 - 1.0))
                                    for c in ("Zxy", "Zyx")),
                                max(np.max(np.abs(np.degrees(np.angle(bg[c][inv] / topo[c][inv]))))
                                    for c in ("Zxy", "Zyx")))
        rows.append(row)
        for model in ("topo", "bg"):
            r = resp[model]
            if r is None:
                continue
            rxy, ryx = np.abs(r["Zxy"]) ** 2, np.abs(r["Zyx"]) ** 2
            dev = np.max(np.stack([np.abs(rxy[mirror[0]] / rxy - 1.0), np.abs(rxy[mirror[1]] / rxy - 1.0),
                                   np.abs(ryx[swap] / rxy - 1.0)]), axis=0)
            symmetry[model] = np.maximum(symmetry.get(model, 0.0), dev)

    print(f"Noise-free differences / standard error ({args.floor:g} sqrt|Zxy Zyx|) over the {len(inv)} inversion "
          f"sites (RMS, max)")
    print(f"{'freq (Hz)':>9}  {'topography':>16}  {'mesh error':>16}  {'block anomaly':>16}  {'mesh drho, dphi':>18}")
    for row in rows:
        cells = [f"{row[n][0]:7.2f} {row[n][1]:8.2f}" if n in row else f"{'-':>16}"
                 for n in ("topography", "mesh error", "block anomaly")]
        rp = f"{row['rho/phase'][0]:8.3f} {row['rho/phase'][1]:7.2f}°" if "rho/phase" in row else f"{'-':>18}"
        print(f"{row['freq']:9g}  " + "  ".join(cells) + f"  {rp}")
    for name, values in total.items():
        if values:
            r = np.concatenate(values)
            rms = np.sqrt(np.mean(r ** 2) / 2.0)
            extra = f"; RMS at the true background sqrt(1 + {rms:.2f}^2) = {np.sqrt(1 + rms ** 2):.4f}" \
                if name == "block anomaly" else ""
            print(f"{name:<14}: RMS {rms:.2f}{extra}")
    if symmetry:
        print("Symmetry deviation of rho_a, largest over the pairs and frequencies (all 256 sites)")
        for model, dev in symmetry.items():
            print(f"  {model:<5}: " + "; ".join(f"{c} ({k.sum()}) median {np.median(dev[k]):.2%} max {dev[k].max():.2%}"
                                                for c, k in classes.items()))


if __name__ == "__main__":
    main()
