# Reference benchmark metrics

Acceptance description for the `im_csem_checkerboard` CSEM inversion benchmark (synthetic model
2). `scripts/analyze_inversion.py` reproduces the measured values from a
completed run and checks them against the tolerances in
`reference_metrics.json`.

Coordinates use **z negative downward** (depth is a negative z), the same
convention as `examples/fm_csem_marine` and `examples/im_csem_block`. A *positive* vertical offset
therefore means the recovered body sits shallower than the truth.

Produced on the current `geometry/mesh.geo` (57276 cells, 355502 DOFs at order
2) with the PCBDDC iterative solver (`configs/solver_bddc.txt`) on **112 MPI
tasks** (one node), in 00:12:33.

The L-BFGS path depends on the number of MPI tasks. Two runs of the same job
follow the same RMS for the first tens of steps and can end a few steps apart.

## True model

A checkerboard of four 200 m cubes at the same depth in a uniform halfspace.

| quantity | value |
|---|---|
| background resistivity | 100 Ω·m |
| conductive bodies | 2 × 10 Ω·m |
| resistive bodies | 2 × 1000 Ω·m |
| body size | 200 × 200 × 200 m (8.0 × 10⁶ m³ each) |
| burial depth | 100 m (top at z = −100 m, bottom at z = −300 m) |
| gap between adjacent bodies | 100 m |

| body | polarity | resistivity | center (x, y, z) | footprint |
|---|---|---|---|---|
| C1 | conductor | 10 Ω·m | (+150, −150, −200) m | x ∈ [50, 250], y ∈ [−250, −50] |
| C2 | conductor | 10 Ω·m | (−150, +150, −200) m | x ∈ [−250, −50], y ∈ [50, 250] |
| R1 | resistor | 1000 Ω·m | (+150, +150, −200) m | x ∈ [50, 250], y ∈ [50, 250] |
| R2 | resistor | 1000 Ω·m | (−150, −150, −200) m | x ∈ [−250, −50], y ∈ [−250, −50] |

The conductors sit on the (+,−)/(−,+) diagonal and the resistors on the
(+,+)/(−,−) diagonal, so each quadrant of the survey holds exactly one body.
`search_box_m` in `reference_metrics.json` is the quadrant.

## Survey

| quantity | value |
|---|---|
| source | x-directed electric dipole at (0, −4000, 0) m, unit current and length |
| receivers | 441 (21 × 21), x, y ∈ [−500, 500] m, 50 m spacing, z = 0 |
| frequencies | 1, 10, 50, 100, 300, 800, 1500 Hz |
| data | real and imaginary parts of Ex |
| basis order | 2 (Nédélec edge elements) |

## Mesh

Built from `geometry/mesh.geo` by `scripts/build_meshes.py`.

| mesh | cells | tags |
|---|---|---|
| `mesh.msh` (starting model) | 57276 | AIR = 20040, BG = 15387, INVERT = 21849 |
| `mesh_true.msh` (true model) | 57276 | AIR = 20040, BG = 15387, INVERT = 15519, COND = 3173, RES = 3157 |

Both meshes share one set of nodes and cells and differ only in their material
labels. COND carries both 10 Ω·m cubes and RES both 1000 Ω·m cubes.

## Observed data

| quantity | value |
|---|---|
| noise level | 1 % (`error_level = 0.01`) |
| noise seed | 20260922 |
| RMS of the true model | 0.9864 |

The RMS of the true model is computed by
`utils/make_observed.py` and stored as the `rms_true_model` attribute of
`observed.h5`.

## Inversion configuration

Table 2 of the paper, as set in `configs/params_im.txt`:

| parameter | value |
|---|---|
| starting model | 100 Ω·m uniform halfspace |
| error level | 1 % |
| regularization factor λ | 0.1 |
| target RMS threshold | 1.05 |
| maximum iterations | 150 (Table 2 says 120) |
| L-BFGS memory | 5 |
| initial inverse Hessian | Gauss-Newton diagonal from 8 probes, power 0.5 |
| KSP relative tolerance | 1e-8 |

## Convergence

| quantity | value |
|---|---|
| initial RMS | 6.1086 |
| final RMS | 1.0500 |
| iterations | 26 accepted L-BFGS steps (27 objective-gradient evaluations) |
| termination | `CONVERGED_RMSTOL` (reached the RMS = 1.05 target) |
| wall time | 00:12:33 on 112 MPI tasks (29.0 s per step) |

Each evaluation issues `2 x n_freq` = 14 linear solves (forward and adjoint
share the KSP) and the estimate of the initial inverse Hessian 63 more, so the
run performed 441 solves at 1.68 s each.

`num_iterations` counts the accepted L-BFGS steps and
`num_objgrad_evaluations` the evaluations (length of `/rms_history`), rejected
line-search trials included.

## Recovered model

Background: 100.0 Ω·m (held fixed).

| body | true ρ | peak ρ | mean ρ | contrast | centroid | lat. offset | vert. offset | volume | in box |
|---|---|---|---|---|---|---|---|---|---|
| C1 | 10 Ω·m | 3.66 | 21.5 | 67 % | (137, −158, −181) | 15.2 m | +19.4 m | 5.13 × 10⁶ m³ | 90 % |
| C2 | 10 Ω·m | 2.77 | 20.3 | 69 % | (−147, 153, −183) | 4.7 m | +17.2 m | 5.76 × 10⁶ m³ | 85 % |
| R1 | 1000 Ω·m | 362.6 | 196.8 | 29 % | (137, 183, −191) | 35.7 m | +9.1 m | 1.81 × 10⁶ m³ | 94 % |
| R2 | 1000 Ω·m | 338.6 | 197.5 | 30 % | (−125, −177, −184) | 37.0 m | +15.7 m | 1.79 × 10⁶ m³ | 95 % |

**"Peak"** is the extremum of cell
resistivity inside the body's quadrant - the minimum for a conductor, the
maximum for a resistor - a single-cell value. **"Mean"** is the volume-weighted geometric
mean over the true body box and is the quantity the amplitude tolerance is set
on. **"Contrast"** is the fraction
of the true |log₁₀(ρ_body/ρ_background)| that the mean represents. The centroid
is weighted by cell volume × contrast (1/ρ for a conductor, ρ for a resistor)
over the cells that cross the detection threshold (ρ < 30 Ω·m for a conductor,
ρ > 250 Ω·m for a resistor), and both offsets follow from it. The volume is the sum of those same cells. "In box" is the share of that
volume falling inside the true cube.

### Wrong-sign cells

None of the 6330 cells inside the four true boxes crosses the detection
threshold of the other polarity. Outside the boxes, 178 conductive cells and
19 resistive cells are anomalous, 100-145 m from the nearest body center of
their polarity.

### Amplitude

The conductors recover 67-69 % of their true log-contrast, the resistors 29-30 %.

Volume-weighted geometric mean ρ in each body column (|x−x_c| ≤ 100,
|y−y_c| ≤ 100):

| band | C1 | C2 | R1 | R2 |
|---|---|---|---|---|
| z ∈ [−100, 0] | 83.9 | 84.9 | 107.4 | 109.7 |
| **z ∈ [−200, −100]** | **16.8** | **16.0** | **199.1** | **209.0** |
| z ∈ [−300, −200] | 27.7 | 26.4 | 194.6 | 186.1 |
| z ∈ [−400, −300] | 51.4 | 52.9 | 143.3 | 133.8 |

## Convergence record

`reference/` also ships the optimization history of this run, so a new run can
be compared step by step and not only on its final metrics:

| file | content |
|---|---|
| `lbfgs_log.txt` | one row per accepted step with evaluations, RMS, regularization term, \|g\|, \|g\|/\|x\|, step length, KSP iterations and wall time, plus the stopping test. 27 rows, iteration 0 (the starting model) to 26. |
| `rms_history.txt` | the 27 entries of `/rms_history`, one per objective-gradient evaluation. No line-search trial was rejected in this run, so they match the RMS of the accepted steps. |

## Regenerating this file

After a new complete pipeline run:

```bash
python3 examples/im_csem_checkerboard/scripts/analyze_inversion.py \
    -run_dir   examples/im_csem_checkerboard/outputs \
    -reference examples/im_csem_checkerboard/reference/reference_metrics.json
```

It reports PASS when every value falls inside the tolerances in
`reference_metrics.json`.

The commands that extract the convergence record are in the case README under "Convergence record".
The step count in `lbfgs_log.txt` must match `iterations` in
`reference_metrics.json`, and the row count in `rms_history.txt` must match
`objgrad_evaluations`.
