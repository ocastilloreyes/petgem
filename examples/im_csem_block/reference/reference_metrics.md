# Reference benchmark metrics

Validated results for the `im_csem_block` CSEM inversion benchmark. `analyze_inversion.py`
reproduces these values from a completed run and checks them against the
tolerances in `reference_metrics.json`.

Coordinates use **z negative downward** (depth is a negative z), the same
convention as `examples/fm_csem_marine`. A *positive* vertical offset therefore means the
recovered body sits shallower than the truth.

Produced on the current `geometry/mesh.geo` (58022 cells, 360234 DOFs at order
2) with `configs/params_im.txt` (L-BFGS memory 5, initial inverse Hessian from
8 probes, `-ksp_rtol 1e-8`) and the PCBDDC iterative solver
(`configs/solver_bddc.txt`) on **112 MPI tasks** (one node), in 00:20:16.

The L-BFGS path depends on the number of MPI tasks. Two runs of the same job
follow the same RMS for the first tens of steps and can end a few steps apart.

## True model

| quantity | value |
|---|---|
| background resistivity | 100 Ω·m |
| anomaly resistivity | 10 Ω·m |
| anomaly centroid | (0, 0, -200) m |
| anomaly volume | 8.0 × 10⁶ m³ (200 m cube) |

## Observed data

| quantity | value |
|---|---|
| noise level | 1 % (`error_level = 0.01`) |
| noise seed | 20260720 |
| RMS of the true model | 0.994 |

The RMS of the true model is computed by
`utils/make_observed.py` and stored as the `rms_true_model` attribute of
`observed.h5`.

## Convergence

| quantity | value |
|---|---|
| initial RMS | 11.058 |
| final RMS | 1.0488 |
| iterations | 30 accepted L-BFGS steps (33 objective-gradient evaluations) |
| termination | `CONVERGED_RMSTOL` (reached the RMS = 1.05 target) |

The 33 evaluations are the initial one at the starting model plus 32
line-search trials, of which 30 were accepted and 2 rejected: 1.1 evaluations
per accepted step. Each evaluation issues `2 x n_freq` = 14 linear solves
(forward and adjoint share the KSP) and the estimate of the initial inverse
Hessian 63 more, so the run performed 525 solves.

`/rms_history` in `responses_im_p2.h5` has one entry per objective-gradient
evaluation (`num_objgrad_evaluations`), including the rejected line-search
trials; `num_iterations` counts the accepted steps.

## Recovered model

| quantity | value | true |
|---|---|---|
| background resistivity | 100 Ω·m | 100 |
| peak (minimum) resistivity | 4.47 Ω·m | 10 |
| conductor centroid | (2.4, -3.2, -190.5) m | (0, 0, -200) |
| lateral offset | 4.1 m | 0 |
| vertical offset | +9.5 m (shallower than true) | 0 |
| conductor volume (ρ < 30 Ω·m) | 5.44 × 10⁶ m³ | 8.0 × 10⁶ |
| fraction inside the true box | 85 % | - |

The peak is the minimum cell resistivity in the earth, a single-cell value
below the true 10 Ω·m. The centroid is weighted by cell volume / cell
resistivity over the cells with ρ < 30 Ω·m, and both offsets follow from it.
The volume is the sum of those cells, 68 % of the true volume. "Fraction inside the true box" is the share of the recovered volume
within the true cube.
