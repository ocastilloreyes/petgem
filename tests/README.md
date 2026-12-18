# PETGEM test suite

Verification tests for the kernels **`fm.csem`**, **`fm.mt`**, **`im.csem`**, **`im.mt`** and **`fm.tdcsem`**. The
C harnesses link against the production sources and the end-to-end tests drive the built binaries.

| Level | What it verifies | Orders | How |
|------:|------------------|:------:|-----|
| 1 | Basis functions | 1-6 | C harness `test_basis.c` |
| 2 | dof ordering | 1-6 | C harness `test_dofs.c` |
| 3 | Element matrices | 1-6 | C harness `test_elements.c` |
| 4 | Global assembly | 1-3 | `fm.csem` on `examples/fm_csem_unit_cube` (assembly only) |
| 5 | Basic physics | 1-3 | `fm.csem` on `examples/fm_csem_unit_cube`, direct LU vs goldens |
| 5 | Frequency sweep without Slurm | 1 | `scripts/generic/run_fm_sweep.sh`: three unit-cube bundles, 2 at a time, identical responses; a missing bundle fails only its run |
| 6 | Order of accuracy (MMS) | 1, 3, 6 | `build/mms` (`make mms`) vs golden errors |
| MT | Boundary tools, 1D field, boundary RHS | 1-6 | C harnesses `test_boundary.c`, `test_mt1d.c`, `test_mt_rhs.c` |
| CSEM | Dipole fields in a layered VTI medium | - | C harness `test_csem_layered.c` vs empymod and the whole space |
| CSEM | Formulation options, background model input | - | C harness `test_csem_background.c`; `unit/test_background_io.py` |
| CSEM | Primary field, secondary right-hand side, receivers on interfaces | 1-3 | C harness `test_csem_primary.c` on 1 and 3 ranks |
| IM | Neighbor smoother: transpose (dot-product identity), fixed cells, two values per cell, explicit S^2 matrix | - | C harness `test_smoother.c` on 1 and 3 ranks |
| Teams | Request (N, auto), auto rule, split into teams, cell star forest, shared task counter; frequency tasks, LPT assignment and reassignment | - | C harnesses `test_teams.c` (3 and 4 ranks), `test_tasks.c` |
| Extrae | Event types and labels; event nesting and report timers in the traces of fm.csem, fm.mt, fm.tdcsem and im.mt | 1 | C harness `test_trace.c`; `extrae/smoke.sh` (CI `release-check`) |
| CSEM | Response readers, total and secondary fields | - | `unit/test_responses_io.py` |
| MT | Half-space | 2 | `fm.mt` on 1 and 3 ranks |
| TD-CSEM | Half-space step-on | 1-2 | `fm.tdcsem` vs empymod (order 2); 1 and 3 ranks (order 1) |
| TD-CSEM | Teams | 1 | Three transmitters on 2 and 3 teams and auto vs one team (1e-10); more teams than transmitters stops |
| IM | Reduced im_csem_block inversion | 1 | `im.csem`, 2 L-BFGS iterations vs `im/reference/im_golden.json` (rtol 1e-8) |
| IM | Data components | 1 | `im.csem -im_gradient_check` on Hy and Ex+Zxy (central differences, error ~ eps²); 1 L-BFGS iteration on Zxy |
| IM | Entries and data misfit | 1 | Two transmitters per frequency (2x derivatives, same operator setups); `-im_huber` gradient check, L2 RMS; `/observed/Ex_error` weights; `-im_restart` on 3 ranks |
| IM | L-BFGS preconditioner | 1 | `-im_precond_probes 8` with 4 receivers: `/hessian_diagonal` vs central differences of the predicted Ex at two cells (rtol 1e-4); 2 preconditioned L-BFGS iterations |
| IM | VTI model | 1 | `-im_anisotropy vti` from rho_v = 2 rho_h: data-misfit and objective gradient checks with `-im_lambda_anisotropy`; 2 preconditioned L-BFGS iterations, fixed cells and sigma_x = sigma_y kept; `-im_restart` on 3 ranks; isotropic run on the anisotropic model stops |
| IM | Jacobian | 1 | `im.csem -im_jacobian` on Ex+Zxy: 2 adjoint solves per receiver and frequency, J vs the adjoint gradient of a probe (1e-10) and J v vs central differences of the data; sensitivity 0 only at fixed cells; `-im_posterior` (rank 32) posterior std at most the prior one |
| IM MT | Layered earth, analytic 1D response | 1-2 | `im.mt` predictions vs the 1D impedance (order 2); `-im_gradient_check` on Z and T (2 ranks), Zxy+T (3 ranks) and Zxy+Zyx in VTI; objective gradient check; `-im_huber` gradient check; 1 L-BFGS iteration; `/hessian_diagonal` (64 probes) vs central differences at two cells; `-im_jacobian` checks on Z (2 solves per site), Z+T (3, 3 ranks) and VTI, J of 1 and 3 ranks, memory limit; `-im_posterior_check` (randomized vs dense eigendecomposition) on Z at the default and full rank and in VTI, posterior of 1 and 3 ranks, input errors stop before the solves |
| IM | Teams | 1 | `-petgem_teams` 2 and 3, static and dynamic schedule: L-BFGS (CSEM, MT with an idle team), probes (isotropic, VTI), gradient check and Jacobian vs one team; auto (2 teams on 4 ranks, 1 team on 3 ranks or with -petgem_team_min_ranks 3) vs one team and its errors; fm.csem with 2 teams stops |
| Secondary | Secondary-field formulation | 1 | `fm.csem` and `im.csem` on `examples/im_csem_block`, model and layered backgrounds against the total field; Jacobian check with the model background, sensitivity equal to the total field |

Orders 1, 2 and 3 exercise every dof class (edge, face, interior).

## Layout

```
tests/
├── conftest.py            fixtures: harness build, binary lookup, fm.csem runner
├── fmcsem_testlib.py      shared constants and helpers
├── csrc/                  C harnesses (petgem_test.h, box_mesh.h, test_*.c);
│                          make_csem_layered_reference.py writes csem_layered_reference.h (empymod)
├── unit/test_harnesses.py runs every C harness per order and rank count
├── unit/test_layers.py    layered architecture of src/ and include/
├── unit/test_observed_io.py observed-data HDF5 input and text converter
├── unit/test_background_io.py background model input of preprocess.py
├── unit/test_responses_io.py fm.csem response readers (fields, secondary_fields)
├── e2e/                   levels 4-5
├── mms/                   level 6: MMS program (mms.c, mms.h), mesh.geo, inputs, build_bundle.sh,
│                          regen_golden.sh, reference/mms_golden.json
├── mt/                    MT half-space: mesh.geo, inputs, build_bundle.sh
├── im/                    reduced im_csem_block inversion (Ex, Hy, Zxy data): build_bundle.sh, reference/im_golden.json
├── im_mt/                 MT inversion on a layered earth: mesh.geo, inputs, make_case.py (retag, 1D data), build_bundle.sh
├── secondary/             secondary-field formulation on im_csem_block: background models, build_bundle.sh
├── tdcsem/                TD-CSEM half-space: mesh.geo, inputs, build_bundle.sh, make_reference.py,
│                          reference/empymod_golden.json, teams
└── extrae/                Extrae configuration, Paraver configuration, smoke.sh, check_trace.py
```

The level 4-5 dataset lives in `examples/fm_csem_unit_cube`; its bundle is built with
`bash examples/fm_csem_unit_cube/scripts/build_bundles.sh`.

## Validation criteria

* **Level 1**: dof-count closed forms (`p(p+2)(p+3)/2` for H(curl),
  `(p+1)(p+2)(p+3)/6` for H1); constant-vector reproduction of the Nédélec
  basis; H1 partition of unity and zero gradient sum.
* **Level 2**: per-entity dof partition from the dof nodes; nodes inside the
  reference tetrahedron; edge dofs first.
* **Level 3**: finite, symmetric `Me` and `Ke`; `Me` positive definite, `Ke`
  positive semidefinite; `Ke·G = 0`; positive cell Jacobian; the Nédélec
  interpolation of `grad φ_j` equals column `j` of `G` and reproduces a field of
  degree `p-1`.
* **Level 4**: no `Error element` from the gradient-kernel check; unit-cube
  topology; dof-per-entity closed forms; `0 < global dofs <= total dofs`.
* **Level 5**: fields finite and non-trivial; relative difference to the LU
  goldens `< 1e-3`.
* **Level 6**: the four MMS error norms and the dof count against
  `mms/reference/mms_golden.json` within `atol + rtol·|golden|`
  (`rtol = 1e-3`, `atol = 1e-8`); residual `< 1e-10`.
* **Layered dipole**: E and H against empymod (`csrc/csem_layered_reference.h`,
  relative `1e-7`) for marine VTI, land and whole-space models, with points on
  interfaces, in the air and on the dipole axis; one layer against the
  closed-form whole space (`1e-6`, `2e-5` at the source depth); four equal
  layers against one layer (`1e-12`); reciprocity of E across layers (`1e-8`);
  a point on an interface evaluated in the layers above and below has the
  same tangential E and H and the same `σ_v E_z` (`1e-8`).
* **Background model**: `readCsemParams` defaults and options;
  `loadCsemBackground` reads the layered, whole-space and per-material
  `/background` datasets exactly, selects layered when both are present and
  rejects a missing group or model, a finite first layer top, increasing tops,
  a `layer_sigma` of wrong size and a non-positive conductivity; preprocessing
  writes `/background` and `-csem_formulation secondary`, and rejects the
  background files with `fm.mt` and `fm.tdcsem`.
* **Primary field**: the secondary right-hand side equals
  `iωμ Ms(σ - σ_b) E_p,h` (`1e-12`); with the model background,
  `x_s + E_p,h = x_t` (`1e-8`); the interpolated layered `E_p,h` matches the
  analytic E and H (order-dependent tolerances); receivers on an interface
  take the layer of the cell that interpolates them.
* **Secondary formulation**: on the im_csem_block true model (1 Hz) the model
  background reproduces the total fields (`1e-8`), a background equal to the
  model gives zero secondary fields, the layered and model backgrounds give
  the same secondary fields within `5e-2`, the layered total fields agree with
  the total-field formulation within its order-1 error, and 2 and 3 ranks
  agree (`1e-8`). In the inversion (1 and 10 Hz) the gradient check passes
  with both backgrounds, one L-BFGS iteration with the model background
  equals the total-field one (`1e-8`), and a layered background with a
  transmitter in a free cell is rejected.
* **MT half-space**: `ρ_xy = ρ_yx = 100 Ω·m` (1 %), `φ_xy = 135°`,
  `φ_yx = -45°` (0.5°), vanishing `Zxx`, `Zyy` and tipper, same impedance on
  1 and 3 ranks.
* **MT inversion**: on the layered model (100 Ω·m over 10 Ω·m below 600 m,
  1 and 10 Hz) the `im.mt` predictions match the 1D `ρ_a` (0.2 %) and phase
  (0.25°), `|Zxx|, |Zyy| < 5e-3 |Zxy|`, `|T| < 2e-3`, and `rms_predicted`
  matches the RMS recomputed with the error floors (`1e-8`). With a 20 Ω·m
  block, the gradient check of Z, of T (with `-im_mt_core_box`) and of
  Zxy+T on 3 ranks is below `1e-6` at `eps = 1e-4` and falls at least 50
  times from `1e-2` to `1e-3`; one L-BFGS iteration lowers the RMS.

Levels 5 and 6 use a direct LU solve (MUMPS).

## Running

```bash
pytest tests/unit                                   # C harnesses (PETSc + mpicc)

bash examples/fm_csem_unit_cube/scripts/build_bundles.sh
PETGEM_FM_CSEM=build/fm.csem PETGEM_NP=2 pytest tests/e2e

bash tests/mms/build_bundle.sh 4
PETGEM_MMS=build/mms PETGEM_NP=2 pytest tests/mms

bash tests/mt/build_bundle.sh
PETGEM_FM_MT=build/fm.mt pytest tests/mt

bash tests/im/build_bundle.sh
PETGEM_IM_CSEM=build/im.csem pytest tests/im

bash tests/im_mt/build_bundle.sh
PETGEM_IM_MT=build/im.mt pytest tests/im_mt

bash tests/tdcsem/build_bundle.sh
PETGEM_FM_TDCSEM=build/fm.tdcsem pytest tests/tdcsem

bash tests/secondary/build_bundle.sh
PETGEM_FM_CSEM=build/fm.csem PETGEM_IM_CSEM=build/im.csem pytest tests/secondary

pytest                                              # everything available
```

Serial runs start the binary directly. Set `PETGEM_SERIAL_MPIRUN=1` to start
them with `mpirun -n 1` where MPI singletons fail, e.g. inside a batch job.

Tests whose toolchain, binary or bundle is missing are skipped.

## Regenerating the goldens

After a change of the forward result:

```bash
bash examples/fm_csem_unit_cube/scripts/regen_golden.sh  # levels 4-5
bash tests/mms/regen_golden.sh                           # level 6
python3 tests/csrc/make_csem_layered_reference.py        # layered dipole (needs empymod)
```

Review the diff of the regenerated files before committing them.

## CI

[`ci.yml`](../.github/workflows/ci.yml) builds the binaries once and runs one
job per suite with [`scripts/ci/run_suite.sh`](../scripts/ci/run_suite.sh):
`unit`, `e2e`, `mms`, `mt`, `im`, `im_mt`, `tdcsem` and `secondary`. The `ci-ok` job summarizes the
result. All jobs run in the CI image built by
[`image.yml`](../.github/workflows/image.yml).

The full inversion benchmarks in `examples/im_csem_block` and
`examples/im_csem_checkerboard` are run by hand, not in CI.
