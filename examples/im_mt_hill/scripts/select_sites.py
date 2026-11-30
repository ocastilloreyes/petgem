#!/usr/bin/env python3
"""
Restrict the observations of a stage to the inversion sites.

Reads outputs/observed_<stage>_all.h5 (the 256 sites of survey/receivers.txt)
and writes outputs/observed_<stage>.h5 with the sites of
survey/receivers_im.txt, matched by coordinates. The attributes are kept;
num_receivers and rms_true_model (against outputs/<stage>_mt_f<F>.h5) are
those of the selected sites.

Usage (from the repository root):
    python3 examples/im_mt_hill/scripts/select_sites.py -stage <topo|block>
"""
import argparse
import os
import sys

import h5py
import numpy as np

CASE_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(CASE_DIR, "..", "..", "utils"))
import functions as petgem  # noqa: E402


def site_index(all_sites, selected):
    d = np.linalg.norm(all_sites[:, None, :] - selected[None, :, :], axis=-1)
    idx = np.argmin(d, axis=0)
    if np.max(d[idx, np.arange(len(selected))]) > 1e-3:
        sys.exit("ERROR: survey/receivers_im.txt has sites that are not in survey/receivers.txt")
    return idx


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-stage", required=True, choices=("topo", "block"), help="Inversion stage.")
    args = parser.parse_args()
    out = os.path.join(CASE_DIR, "outputs")
    idx = site_index(np.loadtxt(os.path.join(CASE_DIR, "survey", "receivers.txt")),
                     np.loadtxt(os.path.join(CASE_DIR, "survey", "receivers_im.txt")))
    source = os.path.join(out, f"observed_{args.stage}_all.h5")
    target = os.path.join(out, f"observed_{args.stage}.h5")

    with h5py.File(source, "r") as f, h5py.File(target, "w") as g:
        nrecv = int(f.attrs["num_receivers"])
        for name, dset in f.items():
            data = np.asarray(dset)
            g.create_dataset(name, data=data[..., idx] if data.ndim == 2 and data.shape[-1] == nrecv else data)
        for key, value in f.attrs.items():
            g.attrs[key] = value
        g.attrs["num_receivers"] = len(idx)
        g.attrs["receivers"] = "survey/receivers_im.txt"
        names = [n for n in g if not n.endswith("_error") and n != "frequencies"]
        misfit, count = 0.0, 0
        for k, freq in enumerate(np.asarray(g["frequencies"])):
            clean = petgem.readMtResponses(os.path.join(out, f"{args.stage}_mt_f{freq:g}.h5"))
            for n in names:
                r = np.abs((np.asarray(g[n])[k] - clean[n][idx]) / np.asarray(g[f"{n}_error"])[k]) ** 2
                misfit += np.sum(r)
                count += 2 * r.size
        g.attrs["rms_true_model"] = np.sqrt(misfit / count)
        print(f"  sites            : {len(idx)} of {nrecv}")
        print(f"  RMS(true model)  : {g.attrs['rms_true_model']:.4f}")
        print(f"  wrote            : {target}")


if __name__ == "__main__":
    main()
