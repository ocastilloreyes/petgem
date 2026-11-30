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
tasks** (one node), in 00:39:45.

The domain decomposition is part of the configuration: the L-BFGS path follows
the preconditioned solves, so reproduce these metrics at 112 tasks.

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
That is what makes the quadrant a valid search region for attributing a smeared
reconstruction to the right target, and it is how `search_box_m` is set in
`reference_metrics.json`.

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
labels. COND carries both 10 Ω·m cubes and RES both 1000 Ω·m cubes, so the four
bodies need two tags rather than four.

## Observed data

| quantity | value |
|---|---|
| noise level | 1 % (`error_level = 0.01`) |
| noise seed | 20260922 |
| RMS of the true model | 0.9864 |

RMS ≈ 1 for the true model confirms the observed data lies exactly one
noise-level away from the truth - i.e. the noise model is statistically
consistent with how the inversion weights the misfit. The value is computed by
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

## Convergence

| quantity | value |
|---|---|
| initial RMS | 6.1086 |
| final RMS | 1.0483 |
| iterations | 79 accepted L-BFGS steps (84 objective-gradient evaluations) |
| termination | `CONVERGED_RMSTOL` (reached the RMS = 1.05 target) |
| wall time | 00:39:45 on 112 MPI tasks (30.2 s per step) |

Each evaluation issues `2 x n_freq` = 14 linear solves (forward and adjoint
share the KSP), so the run performed 1176 solves at 2.03 s each.

**The step count is not reproducible to the unit.** Two runs from the same
bundle on 112 tasks can differ by one step.

`num_iterations` (accepted L-BFGS steps) and `num_objgrad_evaluations` (length
of `/rms_history`) are two different counters, and conflating them is the
classic mistake here. `/rms_history` also records rejected line-search trials,
so it is not monotone even though the accepted steps are.

## Recovered model

Background: 100.0 Ω·m, unchanged - only the `INVERT` region is free, and the
recovered model holds air at 1e8 and BG at 100.0000 exactly.

| body | true ρ | peak ρ | mean ρ | contrast | centroid | lat. offset | vert. offset | volume | in box |
|---|---|---|---|---|---|---|---|---|---|
| C1 | 10 Ω·m | 7.10 | 31.6 | 50 % | (137, −163, −151) | 18.9 m | +49.2 m | 3.32 × 10⁶ m³ | 87 % |
| C2 | 10 Ω·m | 6.58 | 28.9 | 54 % | (−151, 177, −162) | 27.1 m | +38.2 m | 4.26 × 10⁶ m³ | 83 % |
| R1 | 1000 Ω·m | 300.8 | 167.2 | 22 % | (164, 181, −153) | 33.4 m | +47.4 m | 5.41 × 10⁵ m³ | 98 % |
| R2 | 1000 Ω·m | 338.2 | 163.8 | 21 % | (−136, −157, −139) | 15.6 m | +61.4 m | 7.09 × 10⁵ m³ | 100 % |

Definitions, as the analyzer computes them. **"Peak"** is the extremum of cell
resistivity inside the body's quadrant - the minimum for a conductor, the
maximum for a resistor - a single-cell value. **"Mean"** is the volume-weighted geometric
mean over the true body box and is the quantity the amplitude tolerance is set
on. **"Contrast"** is the fraction
of the true |log₁₀(ρ_body/ρ_background)| that the mean represents. The centroid
is weighted by cell volume × contrast (1/ρ for a conductor, ρ for a resistor)
over the cells that cross the detection threshold (ρ < 30 Ω·m for a conductor,
ρ > 250 Ω·m for a resistor), and both offsets follow from it. The volume is the sum of those same cells. "In box" is the share of that
volume falling inside the true cube.

### Cross-contamination: none

Of the 6330 cells inside the four true boxes, **zero** have the wrong sign - no
resistive cell in a conductor, no conductive cell in a resistor. Outside the
boxes, only 88 conductive cells and 1 resistive cell are anomalous, and all of them
lie 104-148 m from their own body center; a cube corner is at 173 m, so that is
the smearing halo, not an artifact elsewhere in the model.

### Amplitude: the expected asymmetry

The conductors recover 50-54 % of their true log-contrast, the resistors 21-22 % -
a factor 2.4. This is physics, not a solver deficiency: a CSEM field is far more
sensitive to a conductor than to a resistor of the same contrast.

The depth profile shows the same limitation and the shallow bias, as volume-
weighted geometric mean ρ in each body column (|x−x_c| ≤ 100, |y−y_c| ≤ 100):

| band | C1 | C2 | R1 | R2 |
|---|---|---|---|---|
| z ∈ [−100, 0] | 77.8 | 82.5 | 111.1 | 114.9 |
| **z ∈ [−200, −100]** | **22.2** | **20.1** | **199.9** | **198.5** |
| z ∈ [−300, −200] | 45.5 | 43.3 | 139.8 | 134.0 |
| z ∈ [−400, −300] | 57.0 | 54.9 | 115.9 | 113.2 |

The anomaly concentrates in the upper half of the true body and decays below
it - source and receivers both sit on the air/earth interface at a 4 km offset,
so the airwave dominates and |Ex| is nearly flat above 10 Hz (median 5.15e-10 at
10 Hz against 4.03e-10 at 1500 Hz).

### What this case tests, and how it answered

`examples/im_csem_block` asks whether a single conductor is recovered at all. This one asks
three further questions. All three are answered by the run above.

1. **Polarity.** Does each quadrant come back with the correct sign? **Yes**, all
   four. The analyzer checks this first, before any quantitative tolerance.
2. **Cross-contamination.** Does a conductor leak into the neighboring
   resistor's quadrant? **No** - zero wrong-sign cells among the 6330 inside the
   true boxes.
3. **Separation.** Are the bodies resolved as four distinct anomalies across
   their 100 m gaps, or smeared into one structure? **Distinct.** Every body's
   recovered volume is at or below the true 8 x 10^6 m^3 with an in-box fraction
   of 83-100 %, so nothing has merged; the failure mode to watch for is the
   opposite one, a volume much larger than the truth with a low in-box fraction.

What the case does *not* demonstrate is amplitude recovery. The conductors come
back at 50-54 % of their true log-contrast and the resistors at 21-22 %, so any
claim that the inversion "recovers the amplitude" of these bodies is not
supported by these numbers. The location and the sign are recovered; the
magnitude is not, and the 2.4x conductor/resistor asymmetry is the expected
physics rather than a defect.

## Convergence record

`reference/` also ships the optimization history of this run, so a new run can
be compared step by step and not only on its final metrics:

| file | content |
|---|---|
| `lbfgs_log.txt` | one row per accepted step with evaluations, RMS, regularization term, \|g\|, \|g\|/\|x\|, step length, KSP iterations and wall time, plus the exit reason. 80 rows, iteration 0 (the starting model) to 79. |
| `rms_history.txt` | the 84 entries of `/rms_history`, one per objective-gradient evaluation, including the 4 rejected line-search trials. Not monotone, while the accepted steps are. |

## Regenerating this file

After a new complete pipeline run:

```bash
python3 examples/im_csem_checkerboard/scripts/analyze_inversion.py \
    -run_dir   examples/im_csem_checkerboard/outputs \
    -reference examples/im_csem_checkerboard/reference/reference_metrics.json
```

It reports PASS when every value falls inside the tolerances in
`reference_metrics.json`. Those bands are set around the run recorded here, wide
enough for the run-to-run drift noted above and for a re-meshed discretization,
tight enough to fail if a body is lost, misplaced or comes back with the wrong
sign. Re-meshing changes the discretization, so it requires the whole pipeline
to be rerun and this file regenerated.

The convergence record is extracted from a finished run rather than written by
the kernel; the two commands are in the case README under "Convergence record".
The step count in `lbfgs_log.txt` must match `iterations` in
`reference_metrics.json`, and the row count in `rms_history.txt` must match
`objgrad_evaluations`.
