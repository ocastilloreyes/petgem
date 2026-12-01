#!/usr/bin/env python3
"""
Hill inversion analysis: convergence, data fit and recovered resistivity of
one stage.

    convergence  RMS of the starting and final models, iterations, stop reason
    data fit     RMS per fitted component and per frequency of the predicted
                 data (the standard errors of im.mt: /observed/<c>_error
                 raised to the floors of the run)
    model        volume-weighted mean and spread of log10(rho) over the Core
                 cells (earth with |x|, |y| <= 3 km, z >= -3 km)
                   topo   by height band (hill, z > 0; then 0-0.5, 0.5-1, 1-2
                          and 2-3 km below z = 0), over the whole core and
                          under the sites (|x|, |y| <= 2 km), with the volume
                          fraction within 0.1 of log10(100) = 2; the RMS of
                          log10(rho) - 2 over the core and under the sites,
                          and the mean by distance to the sides and bottom
                          of the core
                   block  the block, the 500 m shell around it and the rest of
                          the core; the cells below 50 ohm-m (volume,
                          centroid, extent)
    profile      log10(rho) below the center, x = y = 0
    figure       true and recovered log10(rho) on the section y = 0 and on the
                 depth slice z = -250 m (topo) or -750 m (block),
                 <run_dir>/hill_sections.png

The model is read from the last VTU snapshot (<run_dir>/snapshots) and
sampled at the nearest cell centroid. Results go to <run_dir>/hill_metrics.json.

Usage (from the repository root):
    python3 examples/im_mt_hill/scripts/analyze_inversion.py -stage <topo|block> \\
        [-run_dir examples/im_mt_hill/outputs/<stage>] [-result responses_im_p2.h5] \\
        [-bundle examples/im_mt_hill/outputs/input_im_<stage>.h5]
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
CASE_DIR = os.path.normpath(os.path.join(SCRIPTS, ".."))
sys.path.insert(0, os.path.join(CASE_DIR, "..", "shared"))
sys.path.insert(0, SCRIPTS)
from inversion_results import parse_vtu_model  # noqa: E402
from gen_survey import surface  # noqa: E402
from make_geometry import BLOCK  # noqa: E402

CORE = 3000.0
SITES = 2000.0
BANDS = (("hill (z > 0)", 0.0, 1000.0), ("0-0.5 km", -500.0, 0.0), ("0.5-1 km", -1000.0, -500.0),
         ("1-2 km", -2000.0, -1000.0), ("2-3 km", -3000.0, -2000.0))
SLICE = {"topo": -250.0, "block": -750.0}


def in_block(x, y, z, pad=0.0):
    (x0, x1), (y0, y1), (z0, z1) = BLOCK
    return (x0 - pad < x) & (x < x1 + pad) & (y0 - pad < y) & (y < y1 + pad) & (z0 - pad < z) & (z < z1 + pad)


def true_log10(stage, x, y, z):
    out = np.full(np.shape(x), 2.0)
    if stage == "block":
        out[in_block(x, y, z)] = 1.0
    return out


def stats(w, v, target=None):
    mean = float(np.sum(w * v) / np.sum(w))
    out = {"mean_log10_rho": mean, "std_log10_rho": float(np.sqrt(np.sum(w * (v - mean) ** 2) / np.sum(w))),
           "cells": int(len(v)), "volume_km3": float(np.sum(w) / 1e9)}
    if target is not None:
        out["fraction_within_0.1"] = float(np.sum(w[np.abs(v - target) <= 0.1]) / np.sum(w))
    return out


def nearest(centroids, values, points, chunk=256):
    flat = points.reshape(-1, 3)
    norm = (centroids ** 2).sum(-1)
    out = np.empty(len(flat))
    for s in range(0, len(flat), chunk):
        d = norm[None, :] - 2.0 * flat[s:s + chunk] @ centroids.T
        out[s:s + chunk] = values[np.argmin(d, axis=1)]
    return out.reshape(points.shape[:-1])


def data_fit(result, bundle):
    with h5py.File(result, "r") as f:
        names = f.attrs["data_components"]
        names = (names.decode() if isinstance(names, bytes) else str(names)).split(",")
        pre = {n: np.asarray(f[f"predicted_{n}"])[..., 0] + 1j * np.asarray(f[f"predicted_{n}"])[..., 1] for n in names}
        floor_z, floor_t = float(np.ravel(f.attrs["error_floor_z"])[0]), float(np.ravel(f.attrs["error_floor_t"])[0])
        stored = float(np.ravel(f.attrs["rms_predicted"])[0])
    with h5py.File(bundle, "r") as f:
        obs = {n: np.asarray(f["observed"][n]) for n in f["observed"] if not n.endswith("_error")}
        err = {n[:-6]: np.asarray(f["observed"][n]) for n in f["observed"] if n.endswith("_error")}
    ref = np.sqrt(np.abs(obs["Zxy"] * obs["Zyx"]))
    misfit = {}
    for n in names:
        e = np.nan_to_num(err.get(n, np.zeros(ref.shape)))
        std = np.maximum(e, floor_t) if n.startswith("T") else np.maximum(e, floor_z * ref)
        misfit[n] = np.abs((obs[n] - pre[n]) / std) ** 2
    count = {n: np.isfinite(m) for n, m in misfit.items()}
    total = np.sqrt(sum(np.nansum(m) for m in misfit.values()) / (2 * sum(c.sum() for c in count.values())))
    per_comp = {n: float(np.sqrt(np.nansum(m) / (2 * count[n].sum()))) for n, m in misfit.items()}
    per_freq = np.sqrt(sum(np.nansum(m, axis=1) for m in misfit.values()) / (2 * sum(c.sum(axis=1) for c in count.values())))
    return float(total), stored, per_comp, per_freq


def figure(stage, centroids, rho, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import plot_style

    plot_style.apply()
    ztop = 600.0
    xs = np.arange(-CORE + 12.5, CORE, 25.0)
    zs = np.arange(-CORE + 12.5, ztop, 25.0)
    sec = np.stack(np.broadcast_arrays(xs[:, None], np.zeros((1, 1)), zs[None, :]), -1)
    z0 = SLICE[stage]
    slc = np.stack(np.broadcast_arrays(xs[:, None], xs[None, :], np.full((1, 1), z0)), -1)
    air = sec[..., 2] > surface(sec[..., 0], sec[..., 1])
    inside = (np.abs(centroids[:, 0]) <= CORE) & (np.abs(centroids[:, 1]) <= CORE) & (centroids[:, 2] >= -CORE)
    panels = []
    for pts in (sec, slc):
        true = true_log10(stage, pts[..., 0], pts[..., 1], pts[..., 2])
        inv = np.log10(nearest(centroids[inside], rho[inside], pts))
        if pts is sec:
            true[air], inv[air] = np.nan, np.nan
        panels.append((true, inv))

    fig, axes = plt.subplots(2, 2, figsize=(plot_style.FIG_WIDTH, plot_style.FIG_WIDTH),
                             gridspec_kw={"height_ratios": [(ztop + CORE) / (2.0 * CORE), 1.0]},
                             constrained_layout=True)
    kw = dict(cmap=plot_style.CMAP_RHO, vmin=0.5, vmax=3.5, interpolation="nearest")
    (x0, x1), (y0, y1), (bz0, bz1) = BLOCK
    for r, (true, inv) in enumerate(panels):
        for c, v in enumerate((true, inv)):
            ax = axes[r, c]
            if r == 0:
                im = ax.imshow(v.T, extent=[-CORE, CORE, -CORE, ztop], origin="lower", **kw)
                ax.plot(xs, surface(xs, 0.0 * xs), "k-", lw=1.0)
                ax.set_xlabel(r"$x$ (m)"); ax.set_ylabel(r"$z$ (m)")
                if stage == "block":
                    ax.add_patch(Rectangle((x0, bz0), x1 - x0, bz1 - bz0, fill=False, ls="--", lw=1.2, ec="k"))
            else:
                im = ax.imshow(v.T, extent=[-CORE, CORE, -CORE, CORE], origin="lower", **kw)
                ax.set_xlabel(r"$x$ (m)"); ax.set_ylabel(r"$y$ (m)")
                if stage == "block":
                    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", lw=1.2, ec="k"))
    fig.colorbar(im, ax=axes, orientation="horizontal", shrink=0.5, label=r"$\log_{10}\rho$ ($\Omega\cdot$m)")
    fig.align_ylabels(axes[:, 0])
    fig.align_ylabels(axes[:, 1])
    plot_style.fit_height(fig, axes[1, 0], 1.0)
    plot_style.save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-stage", required=True, choices=("topo", "block"), help="Inversion stage.")
    parser.add_argument("-run_dir", default=None, help="Directory of the result and snapshots/ (default outputs/<stage>).")
    parser.add_argument("-result", default="responses_im_p2.h5", help="im.mt result file in run_dir.")
    parser.add_argument("-bundle", default=None, help="im.mt input bundle (default outputs/input_im_<stage>.h5).")
    args = parser.parse_args()
    run_dir = args.run_dir or os.path.join(CASE_DIR, "outputs", args.stage)
    result = os.path.join(run_dir, args.result)
    bundle = args.bundle or os.path.join(CASE_DIR, "outputs", f"input_im_{args.stage}.h5")
    if not os.path.isfile(result):
        sys.exit(f"ERROR: {result} not found")

    with h5py.File(result, "r") as f:
        rms = np.asarray(f["rms_history"])[:, 0]
        iters, evals = int(np.ravel(f.attrs["num_iterations"])[0]), int(np.ravel(f.attrs["num_objgrad_evaluations"])[0])
        reason = f.attrs["convergence_reason"]
        reason = reason.decode() if isinstance(reason, bytes) else str(reason)
    print("Convergence")
    print(f"  RMS start / final      : {rms[0]:.3f} / {rms[-1]:.3f}")
    print(f"  iterations, evaluations: {iters}, {evals}  ({reason})")

    total, stored, per_comp, per_freq = data_fit(result, bundle)
    with h5py.File(bundle, "r") as f:
        freqs = np.asarray(f["mt/freq"])[:, 0]
    print("Data fit (predicted data of the final model)")
    print(f"  RMS                    : {total:.3f}  (im.mt rms_predicted {stored:.3f})")
    print("  per component          : " + ", ".join(f"{n} {v:.2f}" for n, v in per_comp.items()))
    print("  per frequency (Hz)     : " + ", ".join(f"{f:g} {v:.2f}" for f, v in zip(freqs, per_freq)))

    x, y, z, rho, vol, it = parse_vtu_model(run_dir)
    earth = rho < 1.0e6
    core = earth & (np.abs(x) <= CORE + 1.0) & (np.abs(y) <= CORE + 1.0) & (z >= -CORE - 1.0)
    v = np.log10(rho)
    metrics = {}
    print(f"Model (snapshot of iteration {it}): mean +- spread of log10(rho) over the core ({core.sum()} cells)")
    if args.stage == "topo":
        sites = core & (np.abs(x) <= SITES) & (np.abs(y) <= SITES)
        print(f"  {'band':<14} {'core':>16} {'in 0.1':>7} {'under the sites':>17} {'in 0.1':>7}   (true 2.00, start 3.00)")
        for name, lo, hi in BANDS + (("all", -CORE - 1.0, 1000.0),):
            band = (z > lo) & (z <= hi)
            a, b = stats(vol[core & band], v[core & band], 2.0), stats(vol[sites & band], v[sites & band], 2.0)
            metrics[name] = {"core": a, "sites": b}
            print(f"  {name:<14} {a['mean_log10_rho']:7.2f} +- {a['std_log10_rho']:5.2f} {a['fraction_within_0.1']:7.0%} "
                  f"{b['mean_log10_rho']:8.2f} +- {b['std_log10_rho']:5.2f} {b['fraction_within_0.1']:7.0%}")
        err = {name: float(np.sqrt(np.sum(vol[m] * (v[m] - 2.0) ** 2) / np.sum(vol[m]))) for name, m in (("core", core), ("sites", sites))}
        metrics["rms_error_log10"] = err
        print(f"  RMS of log10(rho) - 2: core {err['core']:.3f}, under the sites {err['sites']:.3f}")
        dist = np.minimum.reduce([CORE - np.abs(x), CORE - np.abs(y), z + CORE])
        rim = {}
        for lo, hi in ((0.0, 250.0), (250.0, 500.0), (500.0, 1000.0), (1000.0, 2.0 * CORE)):
            m = core & (z < 0.0) & (dist >= lo) & (dist < hi)
            rim[f"{lo:.0f}-{hi:.0f} m"] = float(np.sum(vol[m] * v[m]) / np.sum(vol[m]))
        metrics["log10_rho_by_distance_to_core_boundary"] = rim
        print("  log10(rho) by distance to the core sides and bottom: " + ", ".join(f"{k} {q:.2f}" for k, q in rim.items()))
    else:
        blk = core & in_block(x, y, z)
        shell = core & in_block(x, y, z, 500.0) & ~blk
        rest = core & ~blk & ~shell
        for name, m, target in (("block", blk, 1.0), ("shell 500 m", shell, 2.0), ("rest of core", rest, 2.0)):
            metrics[name] = stats(vol[m], v[m], target)
            print(f"  {name:<14} true {target:4.2f}: {metrics[name]['mean_log10_rho']:5.2f} +- "
                  f"{metrics[name]['std_log10_rho']:4.2f}  ({metrics[name]['fraction_within_0.1']:.0%} within 0.1)")
        low = core & (rho < 50.0)
        if low.any():
            w = vol[low]
            c = [float(np.sum(w * q[low]) / np.sum(w)) for q in (x, y, z)]
            ext = [(float(q[low].min()), float(q[low].max())) for q in (x, y, z)]
            metrics["below_50_ohm_m"] = {"volume_km3": float(w.sum() / 1e9), "centroid": c, "extent": ext}
            print(f"  rho < 50 ohm-m : {w.sum() / 1e9:.3f} km3 (block 0.5), centroid ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f}) m, "
                  f"centroids in x [{ext[0][0]:.0f}, {ext[0][1]:.0f}], y [{ext[1][0]:.0f}, {ext[1][1]:.0f}], "
                  f"z [{ext[2][0]:.0f}, {ext[2][1]:.0f}]")
        i = np.argmin(np.where(core, rho, np.inf))
        metrics["minimum"] = {"rho": float(rho[i]), "at": [float(x[i]), float(y[i]), float(z[i])]}
        print(f"  minimum        : {rho[i]:.1f} ohm-m at ({x[i]:.0f}, {y[i]:.0f}, {z[i]:.0f}) m")

    near = earth & (np.abs(x) <= CORE + 1000.0) & (np.abs(y) <= CORE + 1000.0) & (z >= -CORE - 1000.0)
    centroids = np.stack([x[near], y[near], z[near]], -1)
    zp = np.concatenate([[400.0, 200.0], np.arange(0.0, -CORE - 1.0, -250.0)])
    pts = np.stack([np.zeros_like(zp), np.zeros_like(zp), zp - 1.0], -1)
    prof = np.log10(nearest(centroids, rho[near], pts[None])[0])
    tprof = true_log10(args.stage, pts[:, 0], pts[:, 1], pts[:, 2])
    print("Profile below the center, log10(rho)")
    print("  z (m) : " + " ".join(f"{q:6.0f}" for q in zp))
    print("  true  : " + " ".join(f"{q:6.2f}" for q in tprof))
    print("  im.mt : " + " ".join(f"{q:6.2f}" for q in prof))
    metrics["profile"] = {"z": zp.tolist(), "true": tprof.tolist(), "immt": prof.tolist()}

    try:
        figure(args.stage, centroids, rho[near], os.path.join(run_dir, "hill_sections.png"))
        print(f"wrote {os.path.join(run_dir, 'hill_sections.png')}")
    except ImportError:
        print("matplotlib not available: no figure")
    with open(os.path.join(run_dir, "hill_metrics.json"), "w") as f:
        json.dump({"stage": args.stage, "rms_start": float(rms[0]), "rms_final": float(rms[-1]), "iterations": iters,
                   "evaluations": evals, "reason": reason, "rms_predicted": total, "rms_per_component": per_comp,
                   "rms_per_frequency": {f"{fr:g}": float(q) for fr, q in zip(freqs, per_freq)},
                   "snapshot_iteration": it, "model": metrics}, f, indent=2)
    print(f"wrote {os.path.join(run_dir, 'hill_metrics.json')}")


if __name__ == "__main__":
    main()
