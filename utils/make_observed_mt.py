#!/usr/bin/env python3
"""
PETGEM synthetic MT observations builder - general CLI utility.

Assembles a set of single-frequency fm.mt responses into one multi-frequency
dataset of transfer functions, adds Gaussian noise and writes the standard
errors, producing the observed-data HDF5 that the MT inverse kernel (im.mt)
consumes.

COMPONENTS
    -components selects the transfer functions written (default all): any
    of Zxx Zxy Zyx Zyy Tzx Tzy. The noise is drawn component by component in
    the given order.

ERROR AND NOISE MODEL
    The standard error follows the im.mt floors,

        s_Zij = error_floor_z * sqrt(|Zxy Zyx|),   s_Tzj = error_floor_t,

    with Zxy, Zyx those of the true model at the same receiver and
    frequency. For every datum, independently on the real and imaginary
    parts, noise ~ N(0, s). /<component>_error holds s, so the RMS of the
    true model against the noisy data is ~1.0.

REPRODUCIBILITY
    The RNG seed is fixed via -seed and recorded in the output file as the
    /@noise_seed attribute (numpy PCG64).

Usage:
    python3 utils/make_observed_mt.py \\
        -case_dir examples/<case> \\
        -pattern  "outputs/fm_mt_f{freq}.h5" \\
        -freqs    0.01,0.1,1,10 \\
        -seed     20261126 \\
        [-error_floor_z 0.05] [-error_floor_t 0.02] \\
        [-components Zxy,Zyx,Tzx,Tzy] \\
        -output_filename outputs/observed_mt.h5
"""
import argparse
import os
import sys

import h5py
import numpy as np

import functions as petgem  # the copy next to this script


def standardErrors(clean, floor_z, floor_t):
    """Standard errors of the im.mt floors from the true transfer functions."""
    ref = np.sqrt(np.abs(clean["Zxy"] * clean["Zyx"]))
    return {name: (floor_t * np.ones(ref.shape) if name.startswith("T") else floor_z * ref)
            for name in petgem.MT_DATA_COMPONENTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-case_dir", required=True,
                        help="Base directory; -pattern and -output_filename are relative to it.")
    parser.add_argument("-pattern", default="outputs/fm_mt_f{freq}.h5",
                        help="fm.mt output filename pattern ('{freq}' placeholder).")
    parser.add_argument("-freqs", required=True,
                        help="Comma-separated frequency list (Hz).")
    parser.add_argument("-seed", type=int, required=True,
                        help="RNG seed for the noise draw.")
    parser.add_argument("-error_floor_z", type=float, default=0.05,
                        help="Impedance error, relative to sqrt(|Zxy Zyx|). Default 0.05.")
    parser.add_argument("-error_floor_t", type=float, default=0.02,
                        help="Tipper error, absolute. Default 0.02.")
    parser.add_argument("-components", default=",".join(petgem.MT_DATA_COMPONENTS),
                        help="Comma-separated transfer functions, from "
                             f"{', '.join(petgem.MT_DATA_COMPONENTS)}. Default all.")
    parser.add_argument("-output_filename", default="outputs/observed_mt.h5",
                        help="Output HDF5 (relative to -case_dir).")
    args = parser.parse_args()

    freqs = [float(value) for value in args.freqs.split(",")]
    lower = {name.lower(): name for name in petgem.MT_DATA_COMPONENTS}
    components = []
    for value in args.components.split(","):
        name = lower.get(value.strip().lower())
        if name is None:
            sys.exit(f"ERROR: unknown component {value!r} (one of {', '.join(petgem.MT_DATA_COMPONENTS)})")
        if name in components:
            sys.exit(f"ERROR: component {name} given twice")
        components.append(name)
    if args.error_floor_z <= 0.0 or args.error_floor_t <= 0.0:
        sys.exit("ERROR: -error_floor_z and -error_floor_t must be positive")

    rows, nrec = {name: [] for name in petgem.MT_DATA_COMPONENTS}, set()
    for fr in freqs:
        fn = os.path.join(args.case_dir, args.pattern.format(freq=f"{fr:g}"))
        if not os.path.isfile(fn):
            sys.exit(f"ERROR: missing {fn}. Run the fm.mt forward stage first.")
        r = petgem.readMtResponses(fn)
        if not np.isclose(r["frequency"], fr, rtol=1e-9):
            sys.exit(f"ERROR: {fn} holds frequency {r['frequency']} Hz, expected {fr} Hz.")
        for name in petgem.MT_DATA_COMPONENTS:
            rows[name].append(r[name])
        nrec.add(r["Zxy"].shape[0])
    if len(nrec) != 1:
        sys.exit(f"ERROR: receiver count differs across frequencies: {nrec}")
    clean = {name: np.vstack(values) for name, values in rows.items()}   # [N_freq, N_recv]
    errors = standardErrors(clean, args.error_floor_z, args.error_floor_t)

    rng = np.random.default_rng(args.seed)
    noisy = {}
    for name in components:
        sd = errors[name]
        noisy[name] = (clean[name].real + rng.normal(0.0, sd)
                       + 1j * (clean[name].imag + rng.normal(0.0, sd)))

    misfit = sum(np.sum(np.abs((noisy[name] - clean[name]) / errors[name]) ** 2) for name in components)
    rms_true = float(np.sqrt(misfit / sum(noisy[name].size * 2 for name in components)))

    out = os.path.join(args.case_dir, args.output_filename)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with h5py.File(out, "w") as f:
        for name in components:
            f.create_dataset(name, data=noisy[name])
            f.create_dataset(f"{name}_error", data=errors[name])
        f.create_dataset("frequencies", data=np.array(freqs, dtype=float))
        f.attrs["num_frequencies"] = len(freqs)
        f.attrs["num_receivers"] = nrec.pop()
        f.attrs["components"] = ",".join(components)
        f.attrs["error_floor_z"] = args.error_floor_z
        f.attrs["error_floor_t"] = args.error_floor_t
        f.attrs["noise_seed"] = args.seed
        f.attrs["noise_model"] = ("gaussian, sigma = error_floor_z*sqrt(|Zxy Zyx|) (Z), "
                                  "error_floor_t (T), independent on Re and Im")
        f.attrs["rms_true_model"] = rms_true
        f.attrs["source_files"] = ";".join(args.pattern.format(freq=f"{fr:g}") for fr in freqs)

    print(f"  frequencies      : {freqs}")
    print(f"  seed             : {args.seed}")
    print(f"  error floors     : Z {args.error_floor_z} sqrt(|Zxy Zyx|), T {args.error_floor_t}")
    for name in components:
        print(f"  {name:<3} shape        : {clean[name].shape}  (N_freq, N_recv)")
    print(f"  RMS(true model)  : {rms_true:.4f}  (must be ~1.0)")
    print(f"  wrote            : {out}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, KeyError, ValueError) as err:
        sys.exit(f"ERROR: {err}")
