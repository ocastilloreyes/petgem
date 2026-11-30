# Hill MT inversion

`im.mt` on the trapezoidal hill of Nam et al. (2007), the model of
`examples/fm_mt_hill`, in two stages:

| stage   | true model                         | starting model | data mesh      | Z error | stop       |
|---------|------------------------------------|----------------|----------------|---------|------------|
| `topo`  | 100 Ω·m earth and hill             | 1000 Ω·m core  | inversion mesh | 5 %     | RMS 1.0    |
| `block` | hill and a 10 Ω·m block below it   | 100 Ω·m        | true mesh      | 2.5 %   | RMS 1.05   |

```
true model --> fm.mt --> observations + noise --> im.mt --> recovered model
```

In the `topo` stage the true model is in the model space of the inversion
mesh, so the exact answer is 100 Ω·m everywhere and RMS = 1 is attainable. The
`block` stage adds a conductor and computes the data on another mesh.

Geometry, survey and configs are committed. Meshes, bundles, observations and
results are generated in `outputs/`.

## Model

Frame: X east, Y north, Z up (m); the flat ground is z = 0.

| region | extent (m)                                         | resistivity |
|--------|----------------------------------------------------|-------------|
| hill   | base 2000 × 2000 at z = 0, top 450 × 450 at z = 450 | 100 Ω·m     |
| earth  | z < 0                                              | 100 Ω·m     |
| block  | x, y ∈ [-500, 500], z ∈ [-1000, -500] (`block` stage) | 10 Ω·m   |
| air    | z > ground                                         | 10⁸ Ω·m     |

The inversion recovers the **core**: the earth with |x|, |y| ≤ 3 km and
z ≥ -3 km, hill included. Air and the earth outside the core are fixed at
their true values (`fixed` column of `survey/sigmas_start_*.txt`), and so is
the 1D field on the boundaries.

## Survey

| quantity    | value                                                                    |
|-------------|--------------------------------------------------------------------------|
| sites       | forward runs: 256, 16 × 16 grid every 250 m, x, y = -1875 … 1875 m, 2.1 m below the surface, 64 on the hill (`survey/receivers.txt`) |
| inversion   | 244: the same without the 12 sites on the diagonal edges of the flanks (`survey/receivers_im.txt`) |
| frequencies | 300, 100, 30, 10, 3, 1 Hz (skin depth 0.29 to 5 km in 100 Ω·m)          |
| data        | Zxx, Zxy, Zyx, Zyy                                                       |
| noise       | Gaussian, standard error 5 % (`topo`) or 2.5 % (`block`) of sqrt(\|Zxy Zyx\|); seeds 2007 (`topo`), 2022 (`block`) |
| basis order | 2                                                                        |

No site lies on the foot (|x| or |y| = 1000 m) or on the top edge (225 m) of
the hill. At the 12 sites on the diagonal edges, the symmetric pairs of the
`bg` responses differ by 7 to 14 % in apparent resistivity (under 4 % at the
other sites), so the inversion leaves them out.

At 5 %, the block changes the RMS of the true background from 1.00 to 1.07
and an inversion stopped at 1.05 fits 27 % of its signal; at 2.5 % the
background starts at 1.28 and the stop at 1.05 fits 83 %.

## Meshes

Domain [-25, 25]² km × [-25, 25] km. `scripts/make_geometry.py` writes both
geometries with explicit entities of the built-in Gmsh kernel.

| mesh       | geometry                 | volumes                  | tetrahedra | free cells | h at the surface |
|------------|--------------------------|--------------------------|------------|------------|------------------|
| inversion  | `geometry/mesh_inv.geo`  | Air 1, Earth 2, Core 3   | 79,249     | 25,705     | 150 m            |
| true       | `geometry/mesh_true.geo` | Air 1, Earth 2, Block 3  | 146,998    | -          | 120 m            |

The forward model `bg` is the hill without the block on the true mesh. Against
`topo` (same model on the inversion mesh) it gives the modeling error of the
`block` stage; against `block` it gives the signal of the block.

## Directory layout

```
im_mt_hill/
├── geometry/
│   ├── mesh_inv.geo            inversion mesh: Air, Earth, Core
│   └── mesh_true.geo           true model: Air, Earth, Block
├── survey/
│   ├── receivers.txt           256 sites of the forward runs
│   ├── receivers_im.txt        244 sites of the inversion
│   ├── mt_frequencies.txt      the 6 frequencies
│   ├── sigmas_topo.txt         true model of the topo stage (inversion mesh)
│   ├── sigmas_bg.txt           hill without the block (true mesh)
│   ├── sigmas_block.txt        true model of the block stage (true mesh)
│   ├── sigmas_start_topo.txt   starting model of the topo stage
│   └── sigmas_start_block.txt  starting model of the block stage
├── configs/
│   ├── params_fm.txt           fm.mt options
│   ├── params_im.txt           im.mt options of both stages
│   ├── params_im_topo.txt      bundle, output directory and RMS target, topo
│   ├── params_im_block.txt     the same, block
│   └── solver_mumps.txt        MUMPS preset (either kernel)
└── scripts/
    ├── make_geometry.py        writes geometry/*.geo
    ├── gen_survey.py           writes survey/{receivers,mt_frequencies}.txt
    ├── build_bundles.sh        gmsh + preprocess --> bundles
    ├── run_fm.slurm            fm.mt, one array task per frequency
    ├── check_meshes.py         topography, modeling error and block signal
    ├── make_observations.sh    responses + noise --> observed_<stage>.h5
    ├── select_sites.py         observations at the inversion sites
    ├── run_im.slurm            im.mt, one stage
    └── analyze_inversion.py    data fit, recovered resistivity, figure
```

## Running

From the repository root; the SLURM jobs are submitted from
`examples/im_mt_hill`. The Python and gmsh steps run in the container:

```bash
DOCKER="docker run --rm -u $(id -u):$(id -g) -v $PWD:/workspace -w /workspace petgem-env:latest"

# 1. Forward bundles (6 frequencies each)
$DOCKER bash examples/im_mt_hill/scripts/build_bundles.sh fm topo
$DOCKER bash examples/im_mt_hill/scripts/build_bundles.sh fm bg
$DOCKER bash examples/im_mt_hill/scripts/build_bundles.sh fm block

# 2. Forward solves (6 array tasks each)
(cd examples/im_mt_hill && sbatch --export=ALL,MODEL=topo scripts/run_fm.slurm)
(cd examples/im_mt_hill && sbatch --export=ALL,MODEL=bg scripts/run_fm.slurm)
(cd examples/im_mt_hill && sbatch --export=ALL,MODEL=block scripts/run_fm.slurm)

# 3. Topography effect, modeling error and block signal
$DOCKER python3 examples/im_mt_hill/scripts/check_meshes.py

# 4. Observations and inversion bundles
$DOCKER bash examples/im_mt_hill/scripts/make_observations.sh topo
$DOCKER bash examples/im_mt_hill/scripts/make_observations.sh block
$DOCKER bash examples/im_mt_hill/scripts/build_bundles.sh im topo
$DOCKER bash examples/im_mt_hill/scripts/build_bundles.sh im block

# 5. Inversions
(cd examples/im_mt_hill && sbatch --export=ALL,STAGE=topo scripts/run_im.slurm)
(cd examples/im_mt_hill && sbatch --export=ALL,STAGE=block scripts/run_im.slurm)

# 6. Analysis
$DOCKER python3 examples/im_mt_hill/scripts/analyze_inversion.py -stage topo
$DOCKER python3 examples/im_mt_hill/scripts/analyze_inversion.py -stage block
```

| step                       | output in `outputs/`                                         |
|----------------------------|--------------------------------------------------------------|
| `build_bundles.sh fm topo` | `mesh_inv.msh`, `input_topo_f<F>.h5` (6)                     |
| `build_bundles.sh fm bg`   | `mesh_true.msh`, `input_bg_f<F>.h5` (6)                      |
| `build_bundles.sh fm block`| `input_block_f<F>.h5` (6)                                    |
| `run_fm.slurm`             | `<MODEL>_mt_f<F>.h5` (6 per model)                           |
| `make_observations.sh`     | `observed_<stage>_all.h5` (256 sites), `observed_<stage>.h5` (244) |
| `build_bundles.sh im`      | `input_im_topo.h5`, `input_im_block.h5`                      |
| `run_im.slurm`             | `<STAGE>/responses_im_p2.h5`, `<STAGE>/snapshots/`           |
| `analyze_inversion.py`     | `<STAGE>/hill_metrics.json`, `<STAGE>/hill_sections.png`     |

`<F>` is the frequency in Hz as written in `survey/mt_frequencies.txt`. Set
`--account` and `--qos` in the SLURM scripts, or give them to `sbatch`
(`-A`, `-q`). Each rank has 2 cores (4 GB on MareNostrum 5).

## Checks

`check_meshes.py` prints, per frequency, noise-free differences over the
inversion sites in units of the standard error of the `block` stage (2.5 %;
`-floor` changes it), as the RMS of im.mt and the largest value:

| column        | difference                                    | meaning                              |
|---------------|-----------------------------------------------|--------------------------------------|
| topography    | `topo` - 100 Ω·m half-space (analytic)        | signal of the hill                   |
| mesh error    | `bg` - `topo`                                 | modeling error of the `block` stage  |
| block anomaly | `block` - `bg`                                | signal of the block                  |

It also prints the largest apparent-resistivity and phase differences of the
mesh error, the RMS of the true background against the block data, and the
symmetry deviation of `topo` and `bg` per site class (top, flank, diagonal
flank edge, flat).

`analyze_inversion.py` reports the convergence, the data fit per component
and frequency, and log10 ρ of the recovered core:

- `topo`: mean, spread and the volume fraction within 0.1 of log10(100) in
  height bands (hill, then 0–0.5, 0.5–1, 1–2 and 2–3 km below z = 0), over the
  whole core and under the sites (|x|, |y| ≤ 2 km).
- `block`: the block, a 500 m shell around it and the rest of the core; volume,
  centroid and extent of the cells below 50 Ω·m.

Both print the profile below the center and plot the section y = 0 and a depth
slice (z = -250 m for `topo`, -750 m for `block`).

## Notes

- **Stopping.** `topo` stops at RMS = 1.0 and `block` at 1.05
  (`configs/params_im_<stage>.txt`), or on the gradient test `|g|/|x|`
  (1e-5; 1e-8 in `topo`, where |x| ≈ ln(10) √25705 ≈ 370 when the core
  reaches 100 Ω·m and 1e-5 stops at RMS 1.10). The impedance floor of each
  stage is also in that file and matches `make_observations.sh`.
- **Regularization.** λ = 0.01. N in λ‖X‖²/N is the number of cells of the
  mesh (79,249), so the term is about 0.017 for X = -ln 10 in the 25,705 core
  cells. The model is log ρ = S²X + log ρ₀, with S the neighbor average of
  zero self-weight; fixed cells keep X = 0 inside that average.
- **Snapshots.** Every 10 iterations and the last one, in
  `outputs/<STAGE>/snapshots/`. A rerun with other options needs its own
  `-output_dir` (`EXTRA="... -output_dir outputs/<name>/"`).

## References

- Nam, M.J., Kim, H.J., Song, Y., Lee, T.J., Son, J.S., Suh, J.H., 2007. 3D
  magnetotelluric modeling including surface topography. Geophysical
  Prospecting 55, 277–287.
- Castillo-Reyes, O., Modesto, D., Queralt, P., Marcuello, A., Ledo, J.,
  Amor-Martin, A., de la Puente, J., García-Castillo, L.E., 2022. 3D
  magnetotelluric modeling using high-order tetrahedral Nédélec elements on
  massively parallel computing platforms. Computers & Geosciences 160, 105030.
