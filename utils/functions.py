import os
import argparse
import numpy as np
import h5py
import meshio
import textwrap
from petsc4py import PETSc


# Kernel names, identical to the binaries and to the petgem subcommands.
KERNELS = ("fm.csem", "im.csem", "fm.mt", "im.mt", "fm.tdcsem")

# Data components fitted by im.csem (Zij = Ei / Hj), as in -im_data_components.
DATA_COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "Zxx", "Zxy", "Zyx", "Zyy")

# Transfer functions fitted by im.mt, as in -im_mt_components; /observed/<name>_error
# holds the standard error of <name>.
MT_DATA_COMPONENTS = ("Zxx", "Zxy", "Zyx", "Zyy", "Tzx", "Tzy")

# CSEM source kinds: the code of /sources/type and the names of the optional
# last token of a source row.
SOURCE_TYPES = {"electric": 0, "magnetic": 1, "wire": 2}
SOURCE_TYPE_ALIASES = {"e": "electric", "m": "magnetic", "w": "wire"}


def checkMode(mode):
    """Return ``mode`` if it is a kernel name; raise ValueError otherwise."""
    if mode not in KERNELS:
        raise ValueError(f"unknown mode {mode!r}; expected one of {list(KERNELS)}")
    return mode


def parsePreprocessingArgs():
    """Parse the command line of ``utils/preprocess.py``.

    Mode-specific inputs are validated later by :func:`runPreprocessing`.
    """
    parser = argparse.ArgumentParser(
        description="Preprocess mesh, conductivity, receivers and sources into a "
                    "single PETGEM input HDF5 file."
    )
    parser.add_argument("-mode",              choices=KERNELS,
                        default="fm.csem",
                        help="Kernel the bundle is for: 'fm.csem' (CSEM forward), "
                             "'im.csem' (CSEM inverse), 'fm.mt' (MT forward), "
                             "'im.mt' (MT inverse) or 'fm.tdcsem' (time-domain "
                             "CSEM forward). Default: fm.csem")
    parser.add_argument("-order",              type=int, required=True, dest="order",
                        help="Polynomial order (1..6), stored in the bundle as /order")
    parser.add_argument("-case_dir",          type=str, required=True,
                        help="Directory containing case data (also output directory)")
    parser.add_argument("-mesh_filename",     type=str, required=True,
                        help="Mesh filename inside case_dir. Gmsh '.msh' or VTK "
                             "'.vtk'/'.vtu' (tetrahedral); format auto-detected. "
                             "Gmsh uses 'gmsh:physical' tags; VTK uses a material "
                             "cell-data array (e.g. 'cell_scalars').")
    parser.add_argument("-receiver_filename", type=str, required=True,
                        help="Receivers text file (x y z per row) inside case_dir")
    parser.add_argument("-source_filename",   type=str, default=None,
                        help="Forward sources text file inside case_dir, one "
                             "frequency for all rows: 8 fields per row "
                             "'freq x y z current length dip azimuth', or a "
                             "frequency line followed by 7-field rows. With -mode "
                             "fm.tdcsem: 7 fields per row 'x y z current length dip "
                             "azimuth'. An optional last column 'transmitter' (1-based) "
                             "sums the dipoles of a transmitter into one right-hand side. Required with -mode fm.csem and fm.tdcsem, "
                             "rejected otherwise.")
    parser.add_argument("-im_source_filename", type=str, default=None,
                        help="Multi-frequency sources text file inside case_dir, "
                             "required when -mode im.csem. Format: one row per "
                             "(freq, dipole) pair with 8 fields: "
                             "'freq x y z current length dip azimuth'. "
                             "Embedded into the bundle under /sources/*.")
    parser.add_argument("-observed_filename", type=str, nargs="+", default=None,
                        help="Observed-data file(s) inside case_dir, required when "
                             "-mode im.csem or im.mt. Each entry is 'file' or "
                             "'component:file' (component one of "
                             f"{', '.join(DATA_COMPONENTS)} for im.csem, "
                             f"{', '.join(MT_DATA_COMPONENTS)} for im.mt). Each "
                             "HDF5 file holds /<component> [N_freq, N_recv] "
                             "complex128 ({r,i} compound) datasets, all of them "
                             "read unless a component is given, and /frequencies "
                             "[N_freq] (Hz). NaN marks a missing datum. For "
                             "im.mt, /<component>_error [N_freq, N_recv] float64 "
                             "standard errors are read when present. Embedded "
                             "into the bundle under /observed/<component>.")
    parser.add_argument("-mt_frequency_filename", type=str, default=None,
                        help="MT frequency text file inside case_dir, required "
                             "when -mode fm.mt or im.mt. Format: frequencies (Hz), "
                             "one for fm.mt, one or more for im.mt; '#' comments "
                             "allowed. Embedded into the bundle under /mt/freq.")
    parser.add_argument("-tdcsem_waveform_filename", type=str, default=None,
                        help="Source waveform text file inside case_dir, required "
                             "when -mode fm.tdcsem. Format: two columns 't s(t)', "
                             "time (s) and current normalized by the source "
                             "current; a nonzero first value (step-off) starts "
                             "from the DC field. Embedded into the bundle "
                             "under /tdcsem/time and /tdcsem/waveform.")
    parser.add_argument("-tdcsem_t_end", type=float, default=None,
                        help="Final time (s), required when -mode fm.tdcsem. "
                             "Written into the params file as -tdcsem_t_end.")
    parser.add_argument("-background_layers_file", type=str, default=None,
                        help="Layered background model text file inside case_dir "
                             "(fm.csem and im.csem only). One row per layer, top "
                             "to bottom: 'z_top sigma_h [sigma_v]' (m, z up; "
                             "S/m); the first z_top is 'inf'; sigma_v defaults "
                             "to sigma_h. Embedded into the bundle under "
                             "/background/layer_*; the params file selects "
                             "-csem_formulation secondary.")
    parser.add_argument("-background_sigma_file", type=str, default=None,
                        help="Per-material background conductivity text file "
                             "inside case_dir (fm.csem and im.csem only), same "
                             "format and rows as -sigma_file (the 'fixed' column "
                             "is ignored). Embedded into the bundle under "
                             "/background/material_sigma; the params file "
                             "selects -csem_formulation secondary.")
    parser.add_argument("-error_level", type=float, default=None,
                        help="Amplitude-relative noise level written to the "
                             "bundle's /observed @error_level (-mode im.csem). "
                             "Overrides the attribute of the observed-data file. "
                             "If neither is set, the kernel default applies "
                             "(overridable later with -im_error_level).")
    parser.add_argument("-sigma_file",        type=str, required=True,
                        help="Whitespace text table of per-material conductivity "
                             "(sigma_x sigma_y sigma_z [fixed]), relative to "
                             "case_dir. Row index = 0-based material id "
                             "(gmsh:physical - 1).")
    parser.add_argument("-input_filename",    type=str, default="input.h5",
                        help="Output bundle filename inside case_dir. Same name is "
                             "written into the params file as the kernel's "
                             "-input_filename. Default: input.h5")
    parser.add_argument("-params_filename",   type=str, default="params.txt",
                        help="Filename for the PETGEM params file emitted alongside "
                             "the input bundle (inside case_dir). Default: params.txt")
    parser.add_argument("-output_vtk",        type=str, default=None,
                        help="Optional VTU filename for conductivity + materials_id "
                             "visualization (relative to case_dir)")
    parser.add_argument("-dm_view",           type=str, default=None,
                        help="If set, dumps DMPlex info to stdout")
    return parser.parse_args()


def _readTokens(path, commas=False):
    """Token lists of the non-blank lines of a text table; '#' starts a comment.

    With ``commas=True`` commas also separate tokens.
    """
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.split('#', 1)[0].strip()
            if commas:
                line = line.replace(',', ' ')
            if line:
                rows.append(line.split())
    return rows


def readSigmaTable(path):
    """Read the per-material conductivity table (``sigmas.txt``).

    Whitespace-delimited, one row per material (0-based row index = material
    id = gmsh:physical - 1), ``#`` comments and blank lines allowed::

        # sigma_x sigma_y sigma_z [fixed]
        0.1 0.1 0.1 1     # fixed in inversion (e.g. air, ocean)
        1.0 1.0 1.0 0     # invertible
        2.0 2.0 2.0       # 'fixed' column omitted -> defaults to 0

    The 4th column (`fixed`) is optional and only meaningful for inverse
    modeling: a non-zero entry marks the material as held fixed during
    inversion (gradient zeroed, smoother self-only). Forward modeling
    ignores this column.

    Returns (sigma_x, sigma_y, sigma_z, fixed_ids) where fixed_ids is
    a sorted list of 0-based material IDs flagged as fixed (empty list
    when the table has no 4th column).
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Conductivity table not found: '{path}'. "
            f"Check -case_dir and -sigma_file.")
    rows = [[float(tok) for tok in toks] for toks in _readTokens(path)]
    if not rows:
        raise ValueError(f"{path}: no material rows found")
    ncol = len(rows[0])
    if ncol not in (3, 4) or any(len(r) != ncol for r in rows):
        raise ValueError(
            f"{path}: expected 3 or 4 columns (sigma_x sigma_y sigma_z [fixed]) "
            f"on every row")
    data = np.asarray(rows, dtype=float)
    sx, sy, sz = data[:, 0], data[:, 1], data[:, 2]
    if ncol == 4:
        fixed_ids = sorted(int(i) for i, flag in enumerate(data[:, 3].astype(int)) if flag)
    else:
        fixed_ids = []
    return sx, sy, sz, fixed_ids


def readBackgroundLayers(path):
    """Read a layered background model (``-background_layers_file``).

    Whitespace-delimited, one row per layer from top to bottom, ``#`` comments
    and blank lines allowed::

        # z_top  sigma_h  [sigma_v]
        inf      1e-8              # air
        0        3.3333            # sea water
        -1000    1.0      0.5      # sediments (VTI)

    ``z_top`` is the height of the top of the layer (m, z up): ``inf`` for the
    first layer, then strictly decreasing. ``sigma_v`` defaults to
    ``sigma_h``.

    Parameters
    ----------
    path : str
        Text file.

    Returns
    -------
    ztop, sigma_h, sigma_v : ndarray
        Per-layer top height (m) and horizontal and vertical conductivity
        (S/m).

    Raises
    ------
    ValueError
        No rows, rows with other than 2 or 3 columns, a first ``z_top`` other
        than ``inf``, non-decreasing tops or a non-positive conductivity.
    """
    rows = [[float(tok) for tok in toks] for toks in _readTokens(path)]
    if not rows:
        raise ValueError(f"{path}: no layer rows found")
    if any(len(row) not in (2, 3) for row in rows):
        raise ValueError(f"{path}: expected 2 or 3 columns (z_top sigma_h [sigma_v]) on every row")
    ztop = np.array([row[0] for row in rows])
    sigma_h = np.array([row[1] for row in rows])
    sigma_v = np.array([row[2] if len(row) == 3 else row[1] for row in rows])
    if ztop[0] != np.inf:
        raise ValueError(f"{path}: the first z_top must be 'inf', got {ztop[0]}")
    if not np.all(np.isfinite(ztop[1:])) or np.any(np.diff(ztop[1:]) >= 0.0):
        raise ValueError(f"{path}: z_top must be finite and strictly decreasing after the first layer, got {ztop.tolist()}")
    if np.any(sigma_h <= 0.0) or np.any(sigma_v <= 0.0):
        raise ValueError(f"{path}: conductivities must be positive")
    return ztop, sigma_h, sigma_v


def createDM(numDimensions, cells, coords, dm_view=False):
    """Create a DMPlex with two cell-data fields:
       field 0 - "conductivity" : numDimensions dofs per cell (sigma_x, sigma_y, sigma_z)
       field 1 - "materials_id" : 1 dof per cell (integer material index, stored as float)
    """
    plex = PETSc.DMPlex().create()
    plex.setFromOptions()
    plex.createFromCellList(numDimensions, cells, coords)

    if dm_view:
        PETSc.Options()["dm_view"] = ""
        plex.viewFromOptions("-dm_view")

    dim = plex.getDimension()

    # numDof layout: [field0_d0, field0_d1, ..., field0_dN, field1_d0, ..., field1_dN]
    # cells live at depth = dim in 3D.
    plex.setNumFields(2)
    numComp = [dim, 1]
    numDof = [0] * (2 * (dim + 1))
    numDof[dim] = dim            # field 0: dim dofs at cells
    numDof[(dim + 1) + dim] = 1  # field 1: 1 dof at cells
    s = plex.createSection(numComp, numDof)
    s.setFieldName(0, "conductivity")
    s.setFieldName(1, "materials_id")
    s.setUp()
    # setLocalSection: PETSc main removed the deprecated alias `setSection`.
    plex.setLocalSection(s)

    return plex


def _sourceType(token, path):
    """CsemSourceType code of a source-type token (electric, magnetic, wire or e, m, w)."""
    name = SOURCE_TYPE_ALIASES.get(token.lower(), token.lower())
    if name not in SOURCE_TYPES:
        raise ValueError(f"{path}: unknown source type {token!r} (electric, magnetic, wire)")
    return SOURCE_TYPES[name]


def _splitTypeTokens(lines, path):
    """Split the optional non-numeric last token of each row; returns (rows, types or None)."""
    def numeric(tok):
        try:
            float(tok)
            return True
        except ValueError:
            return False
    typed = [bool(toks) and not numeric(toks[-1]) for toks in lines]
    if not any(typed):
        return lines, None
    if not all(typed):
        raise ValueError(f"{path}: the source type must be given on every row or on none")
    return [toks[:-1] for toks in lines], [_sourceType(toks[-1], path) for toks in lines]


def _withTypes(rows, types, path):
    """Append the transmitter (row number when absent) and type columns: (N, 10)."""
    if types is None:
        return rows
    if rows.shape[1] == 8:
        rows = np.column_stack([rows, np.arange(1, rows.shape[0] + 1, dtype=float)])
    return np.column_stack([rows, np.asarray(types, dtype=float)])


def readSourcesText(path):
    """Parse a transmitter file into a unified ``(N, 8)`` array with columns
    ``freq x y z current length dip azimuth`` (one row per record), ``(N, 9)``
    when every row ends with a 1-based ``transmitter`` id, or ``(N, 10)`` with
    the ``transmitter`` and ``type`` columns when every row ends with a source
    type token.

    Two on-disk layouts are accepted (auto-detected), so a single canonical
    representation feeds both forward and inverse preprocessing:

    1. **8-field** (canonical) - frequency on every row::

           freq x y z current length dip azimuth [transmitter] [type]
           ...

    2. **Legacy forward** - a lone frequency line followed by 7-field rows::

           <freq>
           x y z current length dip azimuth [transmitter] [type]
           ...

       parsed into the same shape with that frequency on each row.

    The type token is ``electric`` (``e``, default), ``magnetic`` (``m``: a
    magnetic dipole whose ``length`` is the effective area in m^2) or ``wire``
    (``w``: a straight segment of length ``length`` along (dip, azimuth)
    centered at (x, y, z), integrated exactly by the kernels). Forward modeling
    uses a single (repeated) frequency with one or more transmitters; inverse
    modeling carries one row per (frequency, record). The transmitter column
    groups records into transmitters (a wire or a loop made of segments);
    records with the same id share one right-hand side.
    """
    data_lines = _readTokens(path)
    if not data_lines:
        raise ValueError(f"{path}: no source rows found")
    legacy = len(data_lines[0]) == 1
    body, types = _splitTypeTokens(data_lines[1:] if legacy else data_lines, path)

    widths = {len(toks) for toks in body}
    if not legacy and widths in ({8}, {9}):
        rows = [[float(tok) for tok in toks] for toks in body]
    elif legacy:
        # Legacy: first line is the scalar frequency, rest are 7-field rows.
        freq = float(data_lines[0][0])
        rows = []
        for toks in body:
            if len(toks) not in (7, 8):
                raise ValueError(
                    f"{path}: legacy format expects 7 fields per source row "
                    f"(x y z current length dip azimuth [transmitter] [type]), got {len(toks)}: {toks}")
            rows.append([freq] + [float(tok) for tok in toks])
        if not rows:
            raise ValueError(f"{path}: frequency line but no source rows")
        if len({len(row) for row in rows}) != 1:
            raise ValueError(f"{path}: the transmitter column must be given on every row or on none")
    else:
        raise ValueError(
            f"{path}: unrecognized source format - use 8 fields per row "
            f"(freq x y z current length dip azimuth [transmitter] [type]) or a legacy "
            f"<freq> header followed by 7-field rows; got column widths {widths}")
    rows = np.asarray(rows, dtype=float)
    if rows.shape[1] == 9:
        checkTransmitterColumn(rows[:, 8], path)
    return _withTypes(rows, types, path)


def wireSourceRows(vertices, current=1.0, freq=0.0, transmitter=1, closed=False):
    """Wire records of a polyline, one per straight segment.

    Parameters
    ----------
    vertices : array_like (N, 3)
        Polyline vertices (m, z up), in the direction of the current.
    current : float
        Current (A).
    freq : float
        Frequency of every row (Hz; 0 for fm.tdcsem).
    transmitter : int
        1-based transmitter id of every row.
    closed : bool
        Add the segment from the last vertex back to the first (a loop).

    Returns
    -------
    ndarray (M, 10)
        Rows ``freq x y z current length dip azimuth transmitter type`` with
        (x, y, z) the segment center, (dip, azimuth) in degrees and type 2
        (wire), for :func:`writePetgemInputFile`.
    """
    v = np.asarray(vertices, dtype=float).reshape(-1, 3)
    if closed:
        v = np.vstack([v, v[:1]])
    a, b = v[:-1], v[1:]
    d = b - a
    length = np.linalg.norm(d, axis=1)
    if np.any(length <= 0.0):
        raise ValueError("wireSourceRows: repeated vertices")
    dip = np.degrees(np.arcsin(np.clip(d[:, 2] / length, -1.0, 1.0)))
    azimuth = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    n = length.size
    return np.column_stack([np.full(n, float(freq)), 0.5 * (a + b), np.full(n, float(current)), length, dip, azimuth,
                            np.full(n, float(transmitter)), np.full(n, float(SOURCE_TYPES["wire"]))])


def checkTransmitterColumn(transmitter, path):
    """Check the 1-based transmitter column of a source table.

    The ids must be integers that cover 1 .. T; the dipoles of a transmitter
    are summed into one right-hand side by the forward kernels.
    """
    t = np.asarray(transmitter, dtype=float)
    if np.any(t != np.round(t)) or np.any(t < 1):
        raise ValueError(f"{path}: transmitter ids must be integers >= 1")
    ids = np.unique(t.astype(int))
    if not np.array_equal(ids, np.arange(1, ids.size + 1)):
        raise ValueError(f"{path}: transmitter ids must cover 1 .. {ids.max()} without gaps, got {ids.tolist()}")


def readObservedData(path, component=None, components=DATA_COMPONENTS):
    """Read an observed-data HDF5 file.

    Written by utils/make_observed.py or utils/convert_observed.py. Returns
    (data, frequencies, error_level): data maps each component name of
    `components` (:data:`DATA_COMPONENTS` or :data:`MT_DATA_COMPONENTS`)
    found at the file root (only `component` when given) to its
    [N_freq, N_recv] complex128 ndarray, frequencies is the [N_freq]
    /frequencies dataset (Hz), and error_level is the amplitude-relative
    noise level (None if the file has no `error_level` attribute).  The
    compound HDF5 type {r: float64, i: float64} is materialized as
    complex128 by h5py.
    """
    if not h5py.is_hdf5(path):
        raise ValueError(f"{path}: not an HDF5 file (text data: see utils/convert_observed.py)")
    names = (component,) if component else components
    data = {}
    with h5py.File(path, "r") as f:
        for name in names:
            if name in f:
                data[name] = np.asarray(f[name])
        if not data:
            raise ValueError(f"{path}: no /{' or /'.join(names)} dataset")
        if "frequencies" not in f:
            raise ValueError(f"{path}: no /frequencies dataset")
        frequencies = np.asarray(f["frequencies"], dtype=float)
        # `error_level` may sit on the file root or on a component dataset.
        error_level = None
        for holder in (f, *(f[name] for name in data)):
            if "error_level" in holder.attrs:
                error_level = float(holder.attrs["error_level"])
                break
    for name, values in data.items():
        if values.ndim != 2:
            raise ValueError(f"{path}: /{name} must be 2-D, got shape {values.shape}")
        if not np.iscomplexobj(values):
            raise ValueError(f"{path}: /{name} must be complex ({{r, i}} compound), got {values.dtype}")
        if frequencies.shape != (values.shape[0],):
            raise ValueError(f"{path}: /frequencies shape {frequencies.shape} does not match "
                             f"/{name} shape {values.shape}")
    return data, frequencies, error_level


def readObservedErrors(path, names):
    """Read the /<name>_error standard errors of an observed-data HDF5 file.

    Returns a dict mapping each name of `names` with a /<name>_error dataset
    to its float64 ndarray.
    """
    errors = {}
    with h5py.File(path, "r") as f:
        for name in names:
            key = f"{name}_error"
            if key in f:
                values = np.asarray(f[key])
                if np.iscomplexobj(values):
                    raise ValueError(f"{path}: /{key} must be real (float64), got {values.dtype}")
                errors[name] = values.astype(float)
    return errors


def checkObservedFrequencies(path, frequencies, source_frequencies):
    """Check that the rows of an observed-data file match the inversion sources.

    Row k of the file must hold the frequency of source entry k
    (:func:`sourceEntries`), to a relative tolerance of 1e-6.
    """
    if frequencies.shape != source_frequencies.shape:
        raise ValueError(f"{path}: {frequencies.size} frequencies, "
                         f"{source_frequencies.size} source entries")
    if not np.allclose(frequencies, source_frequencies, rtol=1e-6, atol=0.0):
        k = int(np.argmax(~np.isclose(frequencies, source_frequencies, rtol=1e-6, atol=0.0)))
        raise ValueError(f"{path}: row {k} holds {frequencies[k]} Hz, "
                         f"source entry {k} holds {source_frequencies[k]} Hz")


def parseObservedSpec(spec, components=DATA_COMPONENTS):
    """Split an observed-data entry 'component:file' into (component, file).

    The component is matched case-insensitively against `components`; an
    entry without a known prefix gives (None, spec).
    """
    head, sep, tail = spec.partition(":")
    if sep:
        for name in components:
            if head.lower() == name.lower():
                return name, tail
    return None, spec


def writeInversionPayload(filename, observed,
                          error_level=None, fixed_materials=(), errors=None):
    """Append the inverse-only payload to an existing PETGEM bundle.

    Called after writePetgemInputFile, which already wrote the unified
    /sources group (per-entry frequency) shared by both modes. This adds
    only the data that has no forward counterpart. Uses h5py to append:
    /observed/<component> is an HDF5 compound complex128.

    Bundle additions:
        /observed/<component>                 (HDF5 compound complex128, one per component)
        /observed/<component>_error           (float64 standard errors, one per entry of errors)
        /observed @error_level                (HDF5 group attribute, float64; omitted if None)
        /im_meta/fixed_materials             (int32[], 0-based material ids; omitted if empty)

    Parameters
    ----------
    filename : str
        Bundle path (writes append-mode).
    observed : dict of str to ndarray (N_freq, N_recv), complex
        Per (freq, receiver) observed data of each component of
        :data:`DATA_COMPONENTS`.
    error_level : float or None
        Amplitude-relative noise level used to synthesize the data.
        Stored as a group attribute on /observed; consumed by the C
        kernel (overridable with -im_error_level).  Skipped when None.
    fixed_materials : iterable of int
        0-based material ids to exclude from inversion. Stored as an
        int32 dataset under /im_meta/fixed_materials; consumed by the
        C kernel (overridable with -im_fixed_materials).  Skipped when
        empty.
    errors : dict of str to ndarray (N_freq, N_recv), float, or None
        Standard errors of observed components (im.csem, im.mt).
    """
    fixed_arr = np.asarray(sorted(set(int(i) for i in fixed_materials)),
                           dtype=np.int32)

    with h5py.File(filename, "a") as f:
        for grp in ("/observed", "/im_meta"):
            if grp in f:
                del f[grp]

        obs = f.create_group("/observed")
        # Compound complex128 ({r,i} float64) - matches what
        # loadObservedData reads via the raw H5 API.
        for name, values in observed.items():
            obs.create_dataset(name, data=np.asarray(values, dtype=np.complex128))
        for name, values in (errors or {}).items():
            obs.create_dataset(f"{name}_error", data=np.asarray(values, dtype=float))
        if error_level is not None:
            obs.attrs["error_level"] = float(error_level)

        if fixed_arr.size > 0:
            meta = f.create_group("/im_meta")
            meta.create_dataset("fixed_materials", data=fixed_arr)


def readMtFrequencyText(path):
    """Read the MT frequency (Hz) from a text file: one value, '#' comments allowed."""
    values = [float(tok) for toks in _readTokens(path, commas=True) for tok in toks]
    if len(values) != 1 or values[0] <= 0.0:
        raise ValueError(f"{path}: expected one positive frequency (Hz), got {values}")
    return values[0]


def readMtFrequenciesText(path):
    """Read the MT frequencies (Hz) from a text file: one or more values, '#' comments allowed."""
    values = np.array([float(tok) for toks in _readTokens(path, commas=True) for tok in toks])
    if values.size == 0 or np.any(values <= 0.0):
        raise ValueError(f"{path}: expected one or more positive frequencies (Hz), got {values.tolist()}")
    return values


def readTdSourcesText(path):
    """Parse a time-domain transmitter file into an ``(N, 8)`` array.

    One row per record with 7 fields ``x y z current length dip azimuth``, an
    optional 1-based ``transmitter`` id (``(N, 9)`` result) and an optional
    source type token (``(N, 10)`` result, see :func:`readSourcesText`); the
    frequency column of the result is 0.
    """
    data_lines = _readTokens(path)
    if not data_lines:
        raise ValueError(f"{path}: no source rows found")
    body, types = _splitTypeTokens(data_lines, path)
    rows = []
    for toks in body:
        if len(toks) not in (7, 8):
            raise ValueError(
                f"{path}: expected 7 fields per source row "
                f"(x y z current length dip azimuth [transmitter] [type]), got {len(toks)}: {toks}")
        rows.append([0.0] + [float(tok) for tok in toks])
    if len({len(row) for row in rows}) != 1:
        raise ValueError(f"{path}: the transmitter column must be given on every row or on none")
    rows = np.asarray(rows, dtype=float)
    if rows.shape[1] == 9:
        checkTransmitterColumn(rows[:, 8], path)
    return _withTypes(rows, types, path)


def _printTransmitters(sources8):
    """Print the number of transmitters and records of a source table."""
    if sources8.shape[1] >= 9:
        print(f"  Transmitters            : {int(sources8[:, 8].max())}")
        print(f"  Records                 : {sources8.shape[0]}")
    else:
        print(f"  Transmitters            : {sources8.shape[0]}")
    if sources8.shape[1] == 10:
        names = {code: name for name, code in SOURCE_TYPES.items()}
        kinds, counts = np.unique(sources8[:, 9].astype(int), return_counts=True)
        print("  Source types            : " + ", ".join(f"{c} {names[k]}" for k, c in zip(kinds, counts)))


def sourceEntries(sources8):
    """(frequency, transmitter) entries of an im.csem source table.

    Returns ``(entry, frequencies)``: the 0-based entry of each row and the
    frequency of each entry, entries in order of first appearance (the order
    of the rows of the observed data, as in the im.csem kernel).
    """
    s = np.asarray(sources8, dtype=float)
    tx = s[:, 8] if s.shape[1] >= 9 else np.arange(1, s.shape[0] + 1, dtype=float)
    keys, entry = {}, np.empty(s.shape[0], dtype=int)
    for i, key in enumerate(zip(s[:, 0], tx)):
        entry[i] = keys.setdefault(key, len(keys))
    frequencies = np.empty(len(keys))
    for (f, _), e in keys.items():
        frequencies[e] = f
    return entry, frequencies


def readTdWaveformText(path):
    """Read a source waveform: two columns ``t s(t)``, '#' comments allowed.

    Returns ``(time, waveform)``. Times must increase strictly. A nonzero s(t0)
    (step-off) starts fm.tdcsem from the DC field of s(t0).
    """
    rows = [[float(tok) for tok in toks] for toks in _readTokens(path, commas=True)]
    if len(rows) < 2 or any(len(row) != 2 for row in rows):
        raise ValueError(f"{path}: expected at least 2 rows of 't s(t)'")
    data = np.asarray(rows, dtype=float)
    if np.any(np.diff(data[:, 0]) <= 0.0):
        raise ValueError(f"{path}: times must increase strictly")
    return data[:, 0], data[:, 1]


def writeTdPayload(filename, time, waveform):
    """Append the waveform (/tdcsem/time, /tdcsem/waveform) to an existing bundle."""
    viewer = PETSc.ViewerHDF5().create(filename, "a")
    viewer.pushGroup("/tdcsem")
    _writeArrayAsVec(viewer, time, "time")
    _writeArrayAsVec(viewer, waveform, "waveform")
    viewer.popGroup()
    viewer.destroy()


def writeMtPayload(filename, frequency):
    """Append the MT payload (/mt/freq) to an existing PETGEM input bundle.

    `frequency` is one frequency (fm.mt) or an array of them (im.mt), in Hz.
    """
    viewer = PETSc.ViewerHDF5().create(filename, "a")
    viewer.pushGroup("/mt")
    _writeArrayAsVec(viewer, np.atleast_1d(np.asarray(frequency, dtype=float)), "freq")
    viewer.popGroup()
    viewer.destroy()


def writeBackgroundPayload(filename, layers=None, material_sigma=None):
    """Write the background model (/background) into a bundle or a new HDF5 file.

    Bundle additions::

        /background/layer_ztop      Vec, N layer tops (m, z up), first +inf
        /background/layer_sigma     Vec, 2N: sigma_h, sigma_v per layer (S/m)
        /background/material_sigma  Vec, 3M: sigma_x, sigma_y, sigma_z per material (S/m)

    Parameters
    ----------
    filename : str
        Bundle path (written in append mode).
    layers : tuple of array_like or None
        ``(ztop, sigma_h, sigma_v)`` as returned by
        :func:`readBackgroundLayers`. None skips the layer datasets.
    material_sigma : array_like (M, 3) or None
        Background conductivity per material id. None skips the dataset.
    """
    viewer = PETSc.ViewerHDF5().create(filename, "a")
    viewer.pushGroup("/background")
    if layers is not None:
        ztop, sigma_h, sigma_v = (np.asarray(a, dtype=float) for a in layers)
        _writeArrayAsVec(viewer, ztop, "layer_ztop")
        _writeArrayAsVec(viewer, np.column_stack([sigma_h, sigma_v]).reshape(-1), "layer_sigma")
    if material_sigma is not None:
        _writeArrayAsVec(viewer, np.asarray(material_sigma, dtype=float).reshape(-1), "material_sigma")
    viewer.popGroup()
    viewer.destroy()


def _writeArrayAsVec(viewer, arr, name):
    """View a 1-D float64 ndarray as a named PETSc Vec into the given viewer."""
    arr = np.ascontiguousarray(arr, dtype=float).reshape(-1)
    v = PETSc.Vec().createWithArray(arr, comm=PETSc.COMM_SELF)
    v.setName(name)
    v.view(viewer)
    v.destroy()


def _writeVTKFields(cells, coords, conductivity, materials_id, output_vtk):
    """Emit a VTU with two cell-data fields (conductivity, materials_id).

    Written with meshio, not with PETSc's VTK viewer:
      * For a plain section-based DMPlex (no PetscFE/FV discretization)
        VecView_Plex_Local_VTK writes the whole Vec as a single multi-
        component array, with no separate materials_id field.
      * Viewing per-field sub-DMs into a shared VTK viewer trips
        PetscViewerVTKAddField_VTK's same-DM check
        ("Refusing to write a field from more than one grid").
    """
    cells_arr = np.asarray(cells)
    coords_arr = np.asarray(coords)
    mesh_out = meshio.Mesh(
        coords_arr,
        [("tetra", cells_arr)],
        cell_data={
            "sigma_x":      [conductivity[:, 0]],
            "sigma_y":      [conductivity[:, 1]],
            "sigma_z":      [conductivity[:, 2]],
            "materials_id": [materials_id.astype(np.int32)],
        },
    )
    mesh_out.write(output_vtk)


def writePetgemInputFile(plex, conductivity, materials_id,
                         receivers_arr, sources8, order,
                         output_filename, cells=None, coords=None,
                         output_vtk=None):
    """Write the mesh, model, receivers, order and sources of a bundle.

    Contents of `output_filename` (HDF5):
      DMPlex blocks        mesh ``petgem_mesh`` and the ``model_data`` Vec
                           (sigma_x, sigma_y, sigma_z, material id per cell),
                           written with PETSc's HDF5_PETSC format
      /receivers           Vec, length 3*N_recv, layout [x0 y0 z0 x1 y1 z1 ...]
      /order               Vec, length 1
      /sources/...         one entry per row of `sources8`; skipped when None
      /sources/transmitter 0-based transmitter of each record (9- or 10-column `sources8`)
      /sources/type        source type code of each record (10-column `sources8`)

    Inverse and MT bundles are completed afterwards by
    :func:`writeInversionPayload` and :func:`writeMtPayload`.

    Parameters
    ----------
    plex          : DMPlex (2-field section, from createDM)
    conductivity  : ndarray (num_cells, dim) - sigma_x, sigma_y, sigma_z per cell
    materials_id  : ndarray (num_cells,)     - integer material id per cell
    receivers_arr : ndarray (num_recv, 3)    - receiver positions
    sources8      : ndarray (num_src, 8, 9 or 10) or None - one record per row,
                    columns freq x y z current length dip azimuth [transmitter]
                    [type], transmitter 1-based, type a :data:`SOURCE_TYPES`
                    code. Forward uses
                    one (repeated) frequency with one or more transmitters;
                    inverse carries one row per (frequency, dipole). None skips
                    the /sources group.
    output_filename : path to the unified .h5 file
    cells, coords : ndarrays - required when output_vtk is set (passed to meshio)
    output_vtk    : optional VTU filename for conductivity+materials_id view
    """
    num_cells = conductivity.shape[0]
    dim_cond  = conductivity.shape[1]

    # Combined global vec [σx, σy, σz, mat_id] per cell - for the 2-field section.
    v_model = plex.createGlobalVec()
    arr = v_model.getArray()
    combined = np.zeros((num_cells, dim_cond + 1))
    combined[:, :dim_cond] = conductivity
    combined[:, dim_cond]  = materials_id.reshape(-1)
    arr[:] = combined.reshape(-1)
    v_model.setName("model_data")

    if output_vtk is not None:
        if cells is None or coords is None:
            raise ValueError("writePetgemInputFile: `cells` and `coords` are required "
                             "when `output_vtk` is set (needed by meshio).")
        _writeVTKFields(cells, coords, conductivity, materials_id, output_vtk)

    # Unified HDF5
    viewer = PETSc.ViewerHDF5().create(output_filename, "w")
    plex.setName("petgem_mesh")

    # DMPlex blocks (HDF5_PETSC format).
    viewer.pushFormat(PETSc.Viewer.Format.HDF5_PETSC)
    plex.topologyView(viewer)
    plex.labelsView(viewer)
    plex.coordinatesView(viewer)
    plex.sectionView(viewer, plex)
    plex.globalVectorView(viewer, plex, v_model)
    viewer.popFormat()

    # Receivers (top-level dataset).
    _writeArrayAsVec(viewer, receivers_arr.reshape(-1), "receivers")

    # Polynomial order (top-level scalar, 1-element Vec) - postprocess
    # reads it from here to annotate figures and pick the right responses.
    _writeArrayAsVec(viewer, np.array([order], dtype=float), "order")

    # Sources (under /sources group) - unified per-entry layout for both
    # forward and inverse. Each row of sources8 is one transmitter; the
    # frequency is stored per entry (forward repeats a single frequency).
    if sources8 is not None:
        s = np.asarray(sources8, dtype=float)
        if s.ndim != 2 or s.shape[1] not in (8, 9, 10):
            raise ValueError(
                f"sources8 must be (N, 8) [freq x y z current length dip "
                f"azimuth], (N, 9) with a transmitter column or (N, 10) with "
                f"transmitter and type columns, got shape {s.shape}")
        viewer.pushGroup("/sources")
        _writeArrayAsVec(viewer, s[:, 0],               "freq")
        _writeArrayAsVec(viewer, s[:, 1:4].reshape(-1), "position")
        _writeArrayAsVec(viewer, s[:, 4],               "current")
        _writeArrayAsVec(viewer, s[:, 5],               "length")
        _writeArrayAsVec(viewer, s[:, 6],               "dipAngle")
        _writeArrayAsVec(viewer, s[:, 7],               "azimuthAngle")
        if s.shape[1] >= 9:
            _writeArrayAsVec(viewer, s[:, 8] - 1.0,     "transmitter")
        if s.shape[1] == 10:
            _writeArrayAsVec(viewer, s[:, 9],           "type")
        viewer.popGroup()

    viewer.destroy()
    v_model.destroy()


# Solver block emitted per mode; the same keys work for every kernel.
# "-dm_mat_type is" selects PCBDDC, an AIJ operator a direct MUMPS solve.
#
# The template emits the iterative path for fm and im and the direct path for
# mt; users switch by editing this block or by appending a solver preset with
# a second -options_file.
#
# The blocks differ only in the tolerance: im.csem's adjoint system A_f.nx = nB
# uses the same operator - and so the same KSP - as its forward solve, and the
# adjoint solution enters the objective gradient, so it is solved tightly.
_ITERATIVE_SOLVER_BLOCK = (
    "-dm_mat_type is\n"
    "-ksp_type fgmres\n"
    "-pc_type bddc\n"
    "-pc_bddc_use_deluxe_scaling 1\n"
    "-pc_bddc_coarse_pc_type lu\n"
)

_DIRECT_SOLVER_BLOCK = (
    "-dm_mat_type aij\n"
    "-ksp_type preonly\n"
    "-pc_type lu\n"
    "-pc_factor_mat_solver_type mumps\n"
)

_SOLVER_BLOCK = {
    "fm.csem": _ITERATIVE_SOLVER_BLOCK,
    "im.csem": _ITERATIVE_SOLVER_BLOCK + "-ksp_rtol 1.0e-10\n",
    "fm.mt":   _DIRECT_SOLVER_BLOCK,
    "im.mt":   _DIRECT_SOLVER_BLOCK,
    "fm.tdcsem": _DIRECT_SOLVER_BLOCK.replace("-pc_type lu", "-pc_type cholesky") + "-mat_mumps_icntl_20 10\n",
}

# Inversion tuning block (im.csem and im.mt). Every option is -im_*, matching
# the inverse kernels and the ImParams struct.
# -im_error_level and -im_fixed_materials are left out: they come from the
# bundle (/observed @error_level, /im_meta/fixed_materials).
_IM_TUNING_BLOCK = (
    "-im_max_iter                150\n"
    "-im_lbfgs_memory            2\n"
    "-im_lambda                  0.1\n"
    "-im_gtol                    1.0e-5\n"
    "-im_rms_tol                 1.05\n"
    "-im_snapshot_interval       1\n"
)


def writeParamsFile(mode, output_dir, output_filename, input_filename,
                    params_filename, tdcsem_t_end=None, formulation=None):
    """Emit the PETSc options file for any kernel.

    The mode selects the solver block (BDDC for ``fm.csem`` and ``im.csem``,
    MUMPS LU for ``fm.mt`` and ``im.mt``, MUMPS Cholesky with distributed
    right-hand sides for ``fm.tdcsem``), for ``im.csem`` and ``im.mt`` adds
    the inversion block and for ``fm.tdcsem`` the final time. The
    polynomial order is not written: the kernels read ``/order`` from the
    bundle.

    Parameters
    ----------
    mode : {'fm.csem', 'im.csem', 'fm.mt', 'im.mt', 'fm.tdcsem'}
        Kernel name (see KERNELS).
    output_dir : str
        Case/output directory; also where the params file is written.
    output_filename : str
        Output stem. Both kernels write ``{output_dir}/{stem}.h5``.
    input_filename : str
        Bundle written by writePetgemInputFile, fed back as -input_filename.
    params_filename : str
        Name of the params file to emit inside output_dir.
    tdcsem_t_end : float or None
        Final time (s), ``fm.tdcsem`` only.
    formulation : {'total', 'secondary'} or None
        Written as ``-csem_formulation`` (``fm.csem`` and ``im.csem``); None
        omits the option.
    """
    if mode not in _SOLVER_BLOCK:
        raise ValueError(f"writeParamsFile: unknown mode {mode!r} "
                         f"(expected one of {list(KERNELS)})")

    content = (
        f"-input_filename {output_dir}/{input_filename}\n"
        + _SOLVER_BLOCK[mode]
        + (_IM_TUNING_BLOCK if mode in ("im.csem", "im.mt") else "")
        + (f"-tdcsem_t_end {tdcsem_t_end!r}\n" if mode == "fm.tdcsem" else "")
        + (f"-csem_formulation {formulation}\n" if formulation is not None else "")
        + f"-output_dir {output_dir}/\n"
        + f"-output_filename {output_filename}\n"
    )
    with open(f"{output_dir}/{params_filename}", "w") as f:
        f.write(content)


def _loadXYZText(path):
    """Load an ``x y z`` table from a text file, tolerant of the delimiter.

    Accepts whitespace- or comma-separated columns (or a mix), allows ``#``
    comments and blank lines.  Returns an ``(N, 3)`` float ndarray.  This is
    more forgiving than ``np.loadtxt`` (whitespace-only), so receiver files
    exported from MATLAB/other tools (often comma-separated) load directly
    without a manual conversion step.
    """
    rows = [[float(tok) for tok in toks] for toks in _readTokens(path, commas=True)]
    return np.asarray(rows, dtype=float)


def _extractTetraMaterial(mesh, tetra_idx, path):
    """Return the 0-based per-tetra material id from a meshio mesh.

    Two input conventions are supported, Gmsh ``.msh`` and VTK
    ``.vtk``/``.vtu`` meshes:

    * Gmsh: the canonical 1-based ``gmsh:physical`` tag is used
      (``id = tag - 1``).
    * VTK: an arbitrary integer cell-data array (auto-detected, commonly
      ``cell_scalars``) carries region codes that need not be contiguous
      or 0-based (e.g. ``{10, 20, 30, 40}``). ``np.unique`` maps the
      distinct codes to a sorted 0-based index, so sigma-table row ``i``
      corresponds to the ``i``-th smallest code.

    Returns ``(materials_id, codes)`` where ``codes`` is the sorted array of
    distinct VTK material codes (for a remap report) or ``None`` for the
    Gmsh path.
    """
    cdd = mesh.cell_data_dict
    if "gmsh:physical" in cdd and "tetra" in cdd["gmsh:physical"]:
        mat = np.asarray(cdd["gmsh:physical"]["tetra"]).reshape(-1).astype(int) - 1
        return mat, None

    candidates = ("cell_scalars", "materials_id", "material_id", "MaterialID",
                  "material", "CellEntityIds")
    name = next((candidate for candidate in candidates if candidate in mesh.cell_data), None)
    if name is None:
        raise ValueError(
            f"{path}: no material cell-data array found (looked for "
            f"{candidates}; available {list(mesh.cell_data.keys())}).")
    raw = np.asarray(mesh.cell_data[name][tetra_idx]).reshape(-1)
    codes, mat = np.unique(raw, return_inverse=True)
    return mat.astype(int), codes


def _require_input_file(path, label, hint=None):
    """Raise FileNotFoundError when a required input file is missing."""
    if not os.path.isfile(path):
        msg = f"{label} not found: '{path}'. Check -case_dir and the filename"
        msg += f" ({hint})." if hint else "."
        raise FileNotFoundError(msg)


# Mode-specific input files: required in their mode, rejected in the others.
_MODE_INPUTS = {
    "fm.csem": {"source_filename"},
    "im.csem": {"im_source_filename", "observed_filename"},
    "fm.mt":   {"mt_frequency_filename"},
    "im.mt":   {"mt_frequency_filename", "observed_filename"},
    "fm.tdcsem": {"source_filename", "tdcsem_waveform_filename"},
}

# Optional input files: accepted in their modes only.
_MODE_OPTIONAL_INPUTS = {
    "fm.csem": {"background_layers_file", "background_sigma_file"},
    "im.csem": {"background_layers_file", "background_sigma_file"},
    "fm.mt":   set(),
    "im.mt":   set(),
    "fm.tdcsem": set(),
}


def runPreprocessing(*, mode, order, case_dir,
                     mesh_filename, receiver_filename, source_filename=None,
                     sigma_x, sigma_y, sigma_z,
                     fixed_materials=(),
                     input_filename="input.h5",
                     params_filename="params.txt",
                     im_source_filename=None,
                     observed_filename=None,
                     error_level=None,
                     mt_frequency_filename=None,
                     tdcsem_waveform_filename=None, tdcsem_t_end=None,
                     background_layers_file=None, background_sigma_file=None,
                     output_vtk=None, dm_view=False):
    """Build the input bundle and the parameter file for one kernel run.

    Reads the mesh (Gmsh ``.msh`` or VTK ``.vtk``/``.vtu``), assigns the
    per-cell conductivity by material id, reads receivers and sources (or the
    MT frequency), and writes ``<case_dir>/<input_filename>`` and
    ``<case_dir>/<params_filename>``. All file names are relative to
    `case_dir`.

    Parameters
    ----------
    mode : {'fm.csem', 'im.csem', 'fm.mt', 'im.mt', 'fm.tdcsem'}
        Kernel the bundle is for.
    order : int
        Polynomial order, stored as ``/order``. It also sets the output stem
        ``responses_p<order>`` in the parameter file.
    case_dir : str
        Directory the other file names are relative to.
    mesh_filename, receiver_filename : str
        Mesh and receiver table.
    source_filename : str or None
        Forward sources (``fm.csem`` and ``fm.tdcsem``). For ``fm.csem`` it
        must hold a single frequency; ``fm.tdcsem`` rows carry no frequency.
    sigma_x, sigma_y, sigma_z : array_like
        Per-material conductivity, indexed by 0-based material id.
    fixed_materials : iterable of int
        Material ids held fixed by the inversion (``im.csem`` and ``im.mt``).
    input_filename, params_filename : str
        Names of the bundle and the parameter file to write.
    im_source_filename : str or None
        Multi-frequency sources, one row per (frequency, record); the rows of
        one frequency and transmitter form one entry, the row of the observed
        data at that position (:func:`sourceEntries`) (``im.csem`` only).
    observed_filename : str, list of str or None
        Observed-data HDF5 files, entries ``file`` or ``component:file``
        (``im.csem`` and ``im.mt``; for ``im.mt`` the /<component>_error
        standard errors are embedded too).
    error_level : float or None
        Relative noise level; overrides the one stored in an HDF5
        observed-data file.
    mt_frequency_filename : str or None
        MT frequency file: one frequency (``fm.mt``) or one or more
        (``im.mt``).
    tdcsem_waveform_filename : str or None
        Source waveform ``t s(t)`` (``fm.tdcsem`` only).
    tdcsem_t_end : float or None
        Final time (s), written into the parameter file (``fm.tdcsem`` only).
    background_layers_file, background_sigma_file : str or None
        Layered (:func:`readBackgroundLayers`) and per-material
        (:func:`readSigmaTable`) background models (``fm.csem`` and
        ``im.csem`` only). Either one writes ``/background`` and
        ``-csem_formulation secondary``.
    output_vtk : str or None
        Also write the conductivity and material ids to this VTU file.
    dm_view : bool
        Print the DMPlex summary.

    Raises
    ------
    ValueError
        Unknown mode, a mode-specific input missing or given to the wrong
        mode, material ids outside the conductivity table, more than one
        frequency for ``fm.csem``, observed data whose shape does not match
        the sources and receivers, or a background conductivity table whose
        rows differ from the conductivity table.
    FileNotFoundError
        A required input file does not exist.
    """
    mode = checkMode(mode)
    given = {"source_filename": source_filename,
             "im_source_filename": im_source_filename,
             "observed_filename": observed_filename,
             "mt_frequency_filename": mt_frequency_filename,
             "tdcsem_waveform_filename": tdcsem_waveform_filename}
    for name, value in given.items():
        if name in _MODE_INPUTS[mode] and value is None:
            raise ValueError(f"runPreprocessing: -{name} is required when mode='{mode}'")
        if name not in _MODE_INPUTS[mode] and value is not None:
            raise ValueError(f"runPreprocessing: -{name} is not valid with mode='{mode}'")
    optional = {"background_layers_file": background_layers_file,
                "background_sigma_file": background_sigma_file}
    for name, value in optional.items():
        if name not in _MODE_OPTIONAL_INPUTS[mode] and value is not None:
            raise ValueError(f"runPreprocessing: -{name} is not valid with mode='{mode}'")
    if mode == "im.mt" and error_level is not None:
        raise ValueError("runPreprocessing: -error_level is not valid with mode='im.mt' "
                         "(standard errors: /<component>_error and the kernel's -im_mt_error_floor_*)")
    if (mode == "fm.tdcsem") != (tdcsem_t_end is not None):
        raise ValueError("runPreprocessing: -tdcsem_t_end is required with mode='fm.tdcsem' "
                         "and not valid otherwise")

    sigma_x = np.asarray(sigma_x, dtype=float)
    sigma_y = np.asarray(sigma_y, dtype=float)
    sigma_z = np.asarray(sigma_z, dtype=float)
    if not (len(sigma_x) == len(sigma_y) == len(sigma_z)):
        raise ValueError("sigma_x, sigma_y, sigma_z must have equal length")

    NUM_DIMENSIONS = 3

    def inCase(name):
        return os.path.join(case_dir, name) if name is not None else None

    input_mesh_filename         = inCase(mesh_filename)
    input_receivers_filename    = inCase(receiver_filename)
    input_sources_filename      = inCase(source_filename)
    output_filename             = inCase(input_filename)
    output_petgem_filename      = f"responses_p{order}"
    output_vtk_filename         = inCase(output_vtk)
    input_im_sources_filename   = inCase(im_source_filename)
    if isinstance(observed_filename, str):
        observed_filename = [observed_filename]
    observed_components = MT_DATA_COMPONENTS if mode == "im.mt" else DATA_COMPONENTS
    observed_specs = [parseObservedSpec(spec, observed_components) for spec in (observed_filename or [])]
    observed_specs = [(comp, inCase(path)) for comp, path in observed_specs]
    input_mt_frequency_filename = inCase(mt_frequency_filename)
    input_td_waveform_filename  = inCase(tdcsem_waveform_filename)
    input_background_layers     = inCase(background_layers_file)
    input_background_sigma      = inCase(background_sigma_file)
    has_background              = background_layers_file is not None or background_sigma_file is not None

    print("====================================================")
    print(f" PETGEM INPUT PREPROCESSING ({mode})")
    print("====================================================")
    print(f"  Polynomial order (order): {order}")
    print(f"  Case directory         : {case_dir}")
    print(f"  Mesh file              : {input_mesh_filename}")
    print(f"  Receivers file         : {input_receivers_filename}")
    if mode in ("fm.csem", "fm.tdcsem"):
        print(f"  Sources file           : {input_sources_filename}")
    if mode == "fm.tdcsem":
        print(f"  Waveform file          : {input_td_waveform_filename}")
    if mode in ("fm.mt", "im.mt"):
        print(f"  MT frequency file      : {input_mt_frequency_filename}")
    if mode == "im.csem":
        print(f"  IM sources file        : {input_im_sources_filename}")
    if mode in ("im.csem", "im.mt"):
        for comp, path in observed_specs:
            print(f"  Observed data file     : {path}" + (f"  ({comp})" if comp else ""))
    if input_background_layers:
        print(f"  Background layers file : {input_background_layers}")
    if input_background_sigma:
        print(f"  Background sigma file  : {input_background_sigma}")
    print(f"  Output bundle          : {output_filename}")
    print(f"\n  Number of materials    : {len(sigma_x)}")

    # 0. Required input files must exist
    _require_input_file(input_mesh_filename, "Mesh file",
                        hint="run gmsh on the .geo")
    _require_input_file(input_receivers_filename, "Receivers file")
    if mode == "fm.csem":
        _require_input_file(input_sources_filename, "Sources file")
    elif mode == "fm.tdcsem":
        _require_input_file(input_sources_filename, "Sources file")
        _require_input_file(input_td_waveform_filename, "Waveform file")
    elif mode == "im.csem":
        _require_input_file(input_im_sources_filename, "Inverse sources file")
        for _, path in observed_specs:
            _require_input_file(path, "Observed-data file")
    else:
        _require_input_file(input_mt_frequency_filename, "MT frequency file")
        for _, path in observed_specs:
            _require_input_file(path, "Observed-data file")
    if input_background_layers:
        _require_input_file(input_background_layers, "Background layers file")
    if input_background_sigma:
        _require_input_file(input_background_sigma, "Background sigma file")

    # 1. Import mesh (Gmsh .msh or VTK .vtk/.vtu - meshio auto-detects the
    #    format from the extension/header). PETGEM is tetrahedral-only, so
    #    select the tetra connectivity block explicitly (a VTK/Gmsh file may
    #    also carry lower-dimensional triangle/line blocks).
    print("\nReading mesh")
    mesh = meshio.read(input_mesh_filename)
    coords = mesh.points
    tetra_idx = next((i for i, block in enumerate(mesh.cells) if block.type == "tetra"),
                     None)
    if tetra_idx is None:
        raise ValueError(
            f"{input_mesh_filename}: no tetrahedral cell block found "
            f"(blocks: {[block.type for block in mesh.cells]}); PETGEM is tetra-only.")
    cells = mesh.cells[tetra_idx].data
    num_cells = cells.shape[0]
    print(f"  Total elements          : {num_cells}")
    print(f"  Total vertices          : {coords.shape[0]}")

    # 2. Per-cell conductivity from the material id (Gmsh gmsh:physical or a
    #    VTK cell-data array; see _extractTetraMaterial).
    print("\nAssigning conductivity per cell")
    materials_id, codes = _extractTetraMaterial(mesh, tetra_idx,
                                                input_mesh_filename)
    nmat = len(sigma_x)
    if codes is not None:
        counts = np.bincount(materials_id, minlength=len(codes))
        print("  Material codes -> rows  : " + ", ".join(
            f"{int(code)}->{i} ({int(count)} cells)"
            for i, (code, count) in enumerate(zip(codes, counts))))
    mn, mx = int(materials_id.min()), int(materials_id.max())
    if mn < 0 or mx >= nmat:
        raise ValueError(
            f"{input_mesh_filename}: material ids span [{mn},{mx}] but "
            f"-sigma_file has {nmat} row(s) (need ids in [0,{nmat - 1}]). "
            f"For VTK, sigma row i = i-th smallest material code; for Gmsh, "
            f"row i = physical tag (i+1).")
    conductivity = np.zeros((num_cells, NUM_DIMENSIONS), dtype=float)
    conductivity[:, 0] = sigma_x[materials_id]
    conductivity[:, 1] = sigma_y[materials_id]
    conductivity[:, 2] = sigma_z[materials_id]
    print("  Conductivity assignment completed")

    # 3. Receivers (text → ndarray)
    print("\nReading receivers")
    receivers_arr = _loadXYZText(input_receivers_filename)
    if receivers_arr.ndim == 1:
        receivers_arr = receivers_arr.reshape(1, -1)
    if receivers_arr.shape[1] != NUM_DIMENSIONS:
        raise ValueError(
            f"{input_receivers_filename}: expected {NUM_DIMENSIONS} columns "
            f"(x y z), got {receivers_arr.shape[1]}"
        )
    print(f"  Number of receivers     : {receivers_arr.shape[0]}")

    # 4. Sources (text → unified (N, 8) [freq x y z current length dip az]).
    # The same /sources group is written for fm.csem and im.csem; forward repeats a
    # single frequency across its transmitters, inverse carries one row per
    # (frequency, dipole). mt has no /sources group, only /mt/freq.
    sources8 = None
    if mode == "fm.mt":
        print("\nReading MT frequency")
        mt_frequency = readMtFrequencyText(input_mt_frequency_filename)
        print(f"  Frequency (Hz)          : {mt_frequency}")
    elif mode == "im.mt":
        print("\nReading MT frequencies")
        mt_frequency = readMtFrequenciesText(input_mt_frequency_filename)
        print(f"  Frequencies (Hz)        : {mt_frequency.tolist()}")
    elif mode == "fm.tdcsem":
        print("\nReading sources and waveform")
        sources8 = readTdSourcesText(input_sources_filename)
        td_time, td_waveform = readTdWaveformText(input_td_waveform_filename)
        _printTransmitters(sources8)
        print(f"  Waveform samples        : {td_time.size} ({td_time[0]} .. {td_time[-1]} s)")
        print(f"  Final time (s)          : {tdcsem_t_end}")
    else:
        src_path = input_sources_filename if mode == "fm.csem" else input_im_sources_filename
        print("\nReading sources")
        sources8 = readSourcesText(src_path)
        uniq_freqs = np.unique(sources8[:, 0])
        _printTransmitters(sources8)
        if (sources8.shape[1] == 10 and background_layers_file and not background_sigma_file
                and np.any(sources8[:, 9] == SOURCE_TYPES["magnetic"])):
            raise ValueError(f"{src_path}: the layered background takes electric dipoles and wires; "
                             "magnetic dipoles need -background_sigma_file (model primary)")
        if mode == "im.csem":
            _, entry_frequencies = sourceEntries(sources8)
            print(f"  Entries (freq, tx)      : {entry_frequencies.size}")
        print(f"  Frequencies (Hz)        : {uniq_freqs.tolist()}")
        if mode == "fm.csem" and len(uniq_freqs) != 1:
            raise ValueError(
                f"{src_path}: fm.csem solves one frequency per run, got "
                f"{uniq_freqs.tolist()} Hz; build one bundle per frequency")

    # 4b. Background model of the secondary formulation (layers and/or
    #     per-material conductivity).
    background_layers, background_material_sigma = None, None
    if input_background_layers:
        print("\nReading background layers")
        background_layers = readBackgroundLayers(input_background_layers)
        print(f"  Layers                  : {background_layers[0].size}")
    if input_background_sigma:
        print("\nReading background conductivity per material")
        bx, by, bz, _ = readSigmaTable(input_background_sigma)
        if bx.size != nmat:
            raise ValueError(
                f"{input_background_sigma}: {bx.size} row(s), the conductivity table has {nmat}")
        background_material_sigma = np.column_stack([bx, by, bz])
        print(f"  Materials               : {bx.size}")

    # 5. Build the DMPlex
    print("\nCreating PETSc DM (DMPlex)")
    plex = createDM(NUM_DIMENSIONS, cells, coords, dm_view=dm_view)

    # 6. Write the unified bundle (mesh + model + receivers + /sources or /mt)
    print("\nWriting unified PETGEM input HDF5")
    writePetgemInputFile(plex, conductivity, materials_id,
                         receivers_arr, sources8, order,
                         output_filename,
                         cells=cells, coords=coords,
                         output_vtk=output_vtk_filename)
    if mode in ("fm.mt", "im.mt"):
        writeMtPayload(output_filename, mt_frequency)
    if mode == "fm.tdcsem":
        writeTdPayload(output_filename, td_time, td_waveform)
    print(f"  Output file: {output_filename}")
    if output_vtk_filename:
        print(f"  VTU view  : {output_vtk_filename}")

    # 6b. Inverse-only payload: append /observed/<component> and /im_meta.
    # (The sources already live in the unified /sources group above.)
    if mode in ("im.csem", "im.mt"):
        print("\nReading observed data")
        row_frequencies = entry_frequencies if mode == "im.csem" else mt_frequency
        observed, observed_errors, file_error_level = {}, {}, None
        for comp, path in observed_specs:
            data, frequencies, level = readObservedData(path, comp, observed_components)
            checkObservedFrequencies(path, frequencies, row_frequencies)
            for name in data:
                if name in observed:
                    raise ValueError(f"Observed component {name} given twice ({path})")
            observed.update(data)
            observed_errors.update(readObservedErrors(path, data))
            if file_error_level is None:
                file_error_level = level
            print(f"  Observed source         : {path}  ({', '.join(data)})")
        # -error_level on the CLI overrides the file's attribute.
        observed_error_level = error_level if error_level is not None else file_error_level
        if mode == "im.mt":
            observed_error_level = None
        for name, values in observed.items():
            print(f"  Observed {name:<3} shape      : {values.shape}  (N_freq, N_recv)")
        if mode == "im.csem":
            print(f"  Error level             : "
                  f"{observed_error_level if observed_error_level is not None else '(absent, kernel default)'}")
            print(f"  Standard errors         : {', '.join(observed_errors) or '(absent, error level only)'}")
        else:
            print(f"  Standard errors         : {', '.join(observed_errors) or '(absent, kernel floors)'}")

        n_freq_src = row_frequencies.shape[0]
        for name, values in [*observed.items(), *observed_errors.items()]:
            if values.shape[0] != n_freq_src:
                raise ValueError(
                    f"Mismatch between source entries ({n_freq_src}) and "
                    f"observed {name} frequencies ({values.shape[0]})"
                )
            if values.shape[1] != receivers_arr.shape[0]:
                raise ValueError(
                    f"Observed {name} N_recv={values.shape[1]} disagrees with "
                    f"receivers count {receivers_arr.shape[0]}"
                )

        print("\nEmbedding inverse payload into bundle")
        if fixed_materials:
            print(f"  Fixed material IDs       : {list(fixed_materials)} (from sigmas.txt)")
        writeInversionPayload(output_filename, observed,
                              error_level=observed_error_level,
                              fixed_materials=fixed_materials,
                              errors=observed_errors)
        written = ", ".join(f"/observed/{name}" for name in [*observed, *(f"{n}_error" for n in observed_errors)])
        print(f"  Wrote {written}, /im_meta/fixed_materials "
              f"into {output_filename}")

    # 6c. Background model of the secondary formulation: append /background.
    if has_background:
        print("\nEmbedding background model into bundle")
        writeBackgroundPayload(output_filename, layers=background_layers,
                               material_sigma=background_material_sigma)
        print(f"  Wrote /background into {output_filename}")

    # 7. Params file (one writer for every mode; mode selects the solver block)
    print("\nGenerating PETGEM parameter file")
    writeParamsFile(mode, case_dir, output_petgem_filename,
                    input_filename, params_filename, tdcsem_t_end=tdcsem_t_end,
                    formulation="secondary" if has_background else None)
    print(f"  Params file: {os.path.join(case_dir, params_filename)}")

    print("\n====================================================")
    print(" Preprocessing completed successfully")
    print("====================================================\n")


def readBundle(filename):
    """Read the receivers, order and sources of a CSEM input bundle.

    Returns a dict with keys::

      receivers : (N_recv, 3) ndarray of receiver positions (real-valued)
      order      : int polynomial order
      frequency : float - first transmitter frequency (Hz); for a single-
                  frequency forward case this is the operating frequency
      sources   : (N_src, 8) ndarray, columns =
                  [freq, x, y, z, current, length, dipAngle, azimuthAngle]
      transmitter : (N_src,) int ndarray of 0-based transmitter ids, or None
      type        : (N_src,) int ndarray of :data:`SOURCE_TYPES` codes, or None

    The mesh and the per-cell model are not returned. MT bundles have no
    ``/sources`` group and cannot be read with this function.
    """
    receivers = np.real(np.array(readVectorH5(filename, 'receivers'))).reshape(-1, 3)

    order_arr = readVectorH5(filename, 'order')
    order = int(round(float(np.real(np.array(order_arr)).flatten()[0])))

    # Unified /sources group: per-entry frequency.
    freq    = np.real(np.array(readVectorH5(filename, 'freq',         group='/sources'))).reshape(-1)
    pos     = np.real(np.array(readVectorH5(filename, 'position',     group='/sources'))).reshape(-1, 3)
    current = np.real(np.array(readVectorH5(filename, 'current',      group='/sources'))).reshape(-1)
    length  = np.real(np.array(readVectorH5(filename, 'length',       group='/sources'))).reshape(-1)
    dip     = np.real(np.array(readVectorH5(filename, 'dipAngle',     group='/sources'))).reshape(-1)
    az      = np.real(np.array(readVectorH5(filename, 'azimuthAngle', group='/sources'))).reshape(-1)
    sources = np.column_stack([freq, pos, current, length, dip, az])
    with h5py.File(filename, 'r') as f:
        has_transmitter = '/sources/transmitter' in f
        has_type = '/sources/type' in f
    transmitter = np.rint(np.real(np.array(readVectorH5(filename, 'transmitter', group='/sources')))).reshape(-1).astype(int) \
        if has_transmitter else None
    source_type = np.rint(np.real(np.array(readVectorH5(filename, 'type', group='/sources')))).reshape(-1).astype(int) \
        if has_type else None

    return {
        'receivers': receivers,
        'order':      order,
        'frequency': float(freq[0]),
        'sources':   sources,
        'transmitter': transmitter,
        'type':      source_type,
    }


def readResponses(filename, source=1, group="fields"):
    """Read the fields of one transmitter from an ``fm.csem`` output file.

    Parameters
    ----------
    filename : str
        Path to the responses HDF5 file.
    source : int, optional
        1-based source index (default 1).
    group : str, optional
        ``"fields"`` (default; total field) or ``"secondary_fields"``
        (secondary field of a ``-csem_formulation secondary`` run).

    Returns
    -------
    dict
        Keys::

          Ex, Ey, Ez, Hx, Hy, Hz : ndarrays (complex in PETSc complex builds)
          source      : dict of /sources/src{k} attributes
                        (frequency, x_pos, y_pos, z_pos, current, length,
                         dip_angle, azimuth_angle)
          provenance  : dict of root attributes (provenance block,
                        num_sources, frequency)

    Raises
    ------
    KeyError
        The file has no ``/sources/src{source}`` group or no ``group``
        subgroup in it.
    """
    import h5py

    src_group    = f"/sources/src{int(source)}"
    fields_group = f"{src_group}/{group}"

    out = {}
    with h5py.File(filename, 'r') as f:
        if src_group not in f:
            raise KeyError(
                f"{filename}: missing group {src_group!r} (file holds "
                f"{int(f.attrs.get('num_sources', -1))} sources)"
            )
        if fields_group not in f:
            raise KeyError(
                f"{filename}: missing group {fields_group!r} (formulation "
                f"{_decodeH5Attr(f.attrs.get('formulation', 'total'))!r})"
            )
        out['source']     = {key: _decodeH5Attr(value) for key, value in f[src_group].attrs.items()}
        out['provenance'] = {key: _decodeH5Attr(value) for key, value in f.attrs.items()}

    for name in ('Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'):
        out[name] = np.array(readVectorH5(filename, name, group=fields_group))
    return out


def readAllResponses(filename, group="fields"):
    """Read the fields of every transmitter from an ``fm.csem`` output file.

    Parameters
    ----------
    filename : str
        Path to the responses HDF5 file.
    group : str, optional
        ``"fields"`` (default) or ``"secondary_fields"`` (see ``readResponses``).

    Returns
    -------
    dict
        Keys::

          provenance : dict of root-level attributes (see ``readResponses``)
          num_sources : int
          sources    : dict keyed by 1-based source index; each value has the
                       same shape as ``readResponses(filename, source=k, group=group)``
                       (Ex..Hz arrays + 'source' attrs + 'provenance').

    """
    import h5py

    with h5py.File(filename, 'r') as f:
        provenance = {key: _decodeH5Attr(value) for key, value in f.attrs.items()}
        num_sources = int(provenance.get('num_sources', 0))
        if num_sources <= 0 and '/sources' in f:
            num_sources = len([name for name in f['/sources'].keys() if name.startswith('src')])

    sources = {source: readResponses(filename, source=source, group=group)
               for source in range(1, num_sources + 1)}
    return {
        'provenance':  provenance,
        'num_sources': num_sources,
        'sources':     sources,
    }


def readTdResponses(filename, source=1):
    """Read the time series of one transmitter from an ``fm.tdcsem`` output file.

    Returns a dict with ``times`` (N_t,) and ``Ex, Ey, Ez, dBxdt, dBydt, dBzdt``
    as real (N_t, N_recv) arrays, plus the ``source`` and ``provenance``
    attributes.
    """
    import h5py

    src_group = f"/sources/src{int(source)}"
    out = {}
    with h5py.File(filename, 'r') as f:
        if src_group not in f:
            raise KeyError(f"{filename}: missing group {src_group!r}")
        times = np.asarray(f['times'])
        out['times'] = times[:, 0] if times.ndim == 2 else times
        for name in ('Ex', 'Ey', 'Ez', 'dBxdt', 'dBydt', 'dBzdt'):
            a = np.asarray(f[f"{src_group}/fields/{name}"])
            out[name] = a[..., 0] if a.ndim == 3 else a
        out['source']     = {key: _decodeH5Attr(value) for key, value in f[src_group].attrs.items()}
        out['provenance'] = {key: _decodeH5Attr(value) for key, value in f.attrs.items()}
    return out


def readMtResponses(filename):
    """Read the transfer functions of an ``fm.mt`` output file.

    Returns a dict with ``frequency`` (Hz), the impedance ``Zxx, Zxy, Zyx,
    Zyy`` and the tipper ``Tzx, Tzy`` as complex (N_recv,) arrays (the names
    of :data:`MT_DATA_COMPONENTS`), and the ``provenance`` attributes.
    """
    import h5py

    def _complex(dataset):
        a = np.asarray(dataset)
        return a[:, 0] + 1j * a[:, 1] if a.ndim == 2 else a.astype(np.complex128)

    out = {}
    with h5py.File(filename, 'r') as f:
        for group in ('impedance', 'tipper'):
            if group not in f:
                raise KeyError(f"{filename}: missing group /{group} (not an fm.mt output)")
        for name in MT_DATA_COMPONENTS[:4]:
            out[name] = _complex(f['impedance'][name[1:].lower()])
        for name in MT_DATA_COMPONENTS[4:]:
            out[name] = _complex(f['tipper'][name[2:].lower()])
        out['frequency'] = float(np.ravel(f.attrs['frequency'])[0])
        out['provenance'] = {key: _decodeH5Attr(value) for key, value in f.attrs.items()}
    return out


def compareMagnitude(computed, reference):
    """Magnitude-domain error metrics between a computed and a reference field.

    The comparison is done on ``|field|``, so complex and real inputs are
    both accepted.

    Parameters
    ----------
    computed, reference : array_like
        Field samples to compare (e.g. ``Ex`` at each receiver). Must have the
        same number of elements.

    Returns
    -------
    dict
        ``nrmsd``  - RMS deviation of ``|computed|`` vs ``|reference|``,
        normalized by the reference peak-to-peak range.
        ``rel_l2`` - relative L2 norm of the magnitude difference.
        ``mape``   - mean absolute percentage error (%).
    """
    a = np.abs(np.asarray(computed)).ravel()
    b = np.abs(np.asarray(reference)).ravel()
    if a.shape != b.shape:
        raise ValueError(
            f"compareMagnitude: length mismatch - computed has {a.size} "
            f"samples, reference has {b.size}. They must describe the same "
            f"receivers in the same order.")
    return {
        "nrmsd":  float(np.sqrt(np.mean((a - b) ** 2)) / (b.max() - b.min())),
        "rel_l2": float(np.linalg.norm(a - b) / np.linalg.norm(b)),
        "mape":   float(np.mean(np.abs((a - b) / b)) * 100),
    }


def _decodeH5Attr(v):
    """Normalize an h5py attribute value: bytes → str, 1-element → scalar."""
    if isinstance(v, (bytes, np.bytes_)):
        return v.decode('utf-8', errors='replace')
    if isinstance(v, np.ndarray):
        if v.shape == (1,):
            return _decodeH5Attr(v.item())
        return v
    return v


def readVectorH5(filename, dataset_name, group=None):
    """Read a PETSc Vec from an HDF5 file.

    Parameters
    ----------
    filename : str
        Path to the HDF5 file.
    dataset_name : str
        Vec name (the HDF5 dataset name within the active group).
    group : str or None
        HDF5 group holding the Vec, e.g. ``/sources/src1/fields``.

    Returns
    -------
    ndarray
        The Vec values (complex on a complex PETSc build).
    """
    tmp = PETSc.Vec().create(comm=PETSc.COMM_SELF)
    tmp.setName(dataset_name)
    # Use the dedicated ViewerHDF5 subclass - only that one exposes
    # pushGroup / popGroup in petsc4py. The generic Viewer.createHDF5
    # returns a Viewer whose group methods are missing.
    viewer = PETSc.ViewerHDF5().create(str(filename), mode='r', comm=PETSc.COMM_SELF)
    if group is not None:
        viewer.pushGroup(group)
    tmp.load(viewer)
    if group is not None:
        viewer.popGroup()
    viewer.destroy()
    return tmp.getArray()
