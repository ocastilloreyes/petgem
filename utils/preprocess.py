#!/usr/bin/env python3
"""
PETGEM preprocessing - centralized CLI entry point.

Reads CLI arguments, loads the per-material conductivity table from
`-sigma_file <txt>`, and calls petgem.runPreprocessing to produce the
unified PETGEM input HDF5 plus the matching params file.

Mode-specific arguments (validated by runPreprocessing):
    -mode fm.csem    requires -source_filename
                     forbids  -im_source_filename, -observed_filename
    -mode im.csem    requires -im_source_filename, -observed_filename
                     forbids  -source_filename
                     (the inverse kernel reads multi-freq sources from
                      /sources/* in the bundle)
                     -observed_filename takes HDF5 files (utils/make_observed.py,
                     utils/convert_observed.py); -error_level optionally records
                     the noise level.
    -mode fm.mt    requires -mt_frequency_filename
                     forbids  -source_filename, -im_source_filename,
                              -observed_filename
    -mode im.mt    requires -mt_frequency_filename (one or more frequencies),
                              -observed_filename
                     forbids  -source_filename, -im_source_filename
                     -observed_filename takes HDF5 files with /Zxx ... /Tzy
                     and optional /<component>_error standard errors.
    -mode fm.tdcsem  requires -source_filename (7 fields per row, no frequency),
                              -tdcsem_waveform_filename, -tdcsem_t_end
                     forbids  -im_source_filename, -observed_filename,
                              -mt_frequency_filename

Shared arguments (all modes):
    -order, -case_dir, -mesh_filename, -receiver_filename, -sigma_file
    -input_filename, -params_filename, -output_vtk        (all optional with defaults)

Optional with -mode fm.csem and im.csem (secondary-field formulation):
    -background_layers_file, -background_sigma_file

Usage examples:
    # Forward modeling
    python3 utils/preprocess.py \\
        -mode fm.csem \\
        -order 1 \\
        -case_dir examples/<case> \\
        -mesh_filename mesh_p1.msh \\
        -receiver_filename receivers.txt \\
        -source_filename sources.txt \\
        -sigma_file sigmas.txt \\
        [-output_vtk model.vtu]

    # Inverse modeling
    python3 utils/preprocess.py \\
        -mode im.csem \\
        -order 1 \\
        -case_dir examples/<case> \\
        -mesh_filename mesh_p1.msh \\
        -receiver_filename receivers.txt \\
        -im_source_filename sources.txt \\
        -observed_filename observed_data.h5 \\
        -sigma_file sigmas.txt \\
        [-output_vtk model.vtu]

    # MT forward modeling
    python3 utils/preprocess.py \\
        -mode fm.mt \\
        -order 1 \\
        -case_dir examples/<case> \\
        -mesh_filename mesh_p1.msh \\
        -receiver_filename receivers.txt \\
        -mt_frequency_filename mt_frequency.txt \\
        -sigma_file sigmas.txt \\
        [-output_vtk model.vtu]

    # MT inverse modeling
    python3 utils/preprocess.py \\
        -mode im.mt \\
        -order 1 \\
        -case_dir examples/<case> \\
        -mesh_filename mesh_p1.msh \\
        -receiver_filename receivers.txt \\
        -mt_frequency_filename mt_frequencies.txt \\
        -observed_filename observed_mt.h5 \\
        -sigma_file sigmas.txt \\
        [-output_vtk model.vtu]

    # Time-domain CSEM forward modeling
    python3 utils/preprocess.py \\
        -mode fm.tdcsem \\
        -order 1 \\
        -case_dir examples/<case> \\
        -mesh_filename mesh_p1.msh \\
        -receiver_filename receivers.txt \\
        -source_filename sources.txt \\
        -tdcsem_waveform_filename waveform.txt \\
        -tdcsem_t_end 1.0 \\
        -sigma_file sigmas.txt \\
        [-output_vtk model.vtu]
"""
import os
import sys

import functions as petgem  # the copy next to this script


def main():
    args = petgem.parsePreprocessingArgs()
    sigma_x, sigma_y, sigma_z, fixed_materials = petgem.readSigmaTable(
        os.path.join(args.case_dir, args.sigma_file)
    )
    petgem.runPreprocessing(
        mode=args.mode,
        order=args.order,
        case_dir=args.case_dir,
        mesh_filename=args.mesh_filename,
        receiver_filename=args.receiver_filename,
        source_filename=args.source_filename,
        sigma_x=sigma_x, sigma_y=sigma_y, sigma_z=sigma_z,
        fixed_materials=fixed_materials,
        input_filename=args.input_filename,
        params_filename=args.params_filename,
        im_source_filename=args.im_source_filename,
        observed_filename=args.observed_filename,
        error_level=args.error_level,
        mt_frequency_filename=args.mt_frequency_filename,
        tdcsem_waveform_filename=args.tdcsem_waveform_filename,
        tdcsem_t_end=args.tdcsem_t_end,
        background_layers_file=args.background_layers_file,
        background_sigma_file=args.background_sigma_file,
        output_vtk=args.output_vtk,
        dm_view=args.dm_view is not None,
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as err:
        sys.exit(f"ERROR: {err}")
