/*
 * Filename: im_mt.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-11-26
 *
 * Description:
 * Inverse MT kernel (runMtInverse), linked into im.mt and petgem.
 */

/* PETGEM functions */
#include "common.h"
#include "constants.h"
#include "grid.h"
#include "inversion.h"
#include "inversion_mt.h"
#include "io.h"
#include "kernels.h"
#include "mt_transfer.h"
#include "teams.h"
#include "runtime.h"
#include "trace.h"

static char imMtHelp[] = "================================================================\n\
 PETGEM  im.mt  --  MT inversion kernel\n\
================================================================\n\
\n\
 Recovers a 3D conductivity model from MT impedance and tipper\n\
 data by L-BFGS with an adjoint-state gradient; both\n\
 polarizations are solved together at every frequency.\n\
\n\
QUICK START\n\
  mpirun -n <np> ./im.mt -options_file params.txt -output_dir out/\n\
\n\
REQUIRED\n\
  -input_filename <file.h5>  Unified PETGEM bundle (mesh, start\n\
                             model, receivers, /mt/freq, /observed).\n\
  -output_dir <dir>          Output directory (created if absent).\n\
  -output_filename <stem>    Output stem; writes <dir>/<stem>.h5.\n\
\n\
OPTIONAL  (inversion control; defaults in brackets)\n\
  -order <1..6>              Override bundle basis order.\n\
  -petgem_teams <G|auto>     Rank teams (PETGEM_TEAMS)        [1]\n\
  -petgem_team_min_ranks <n> Min ranks per team with auto     [1]\n\
  -im_max_iter <n>           Max L-BFGS iterations            [80]\n\
  -im_lbfgs_memory <m>       L-BFGS history depth M            [5]\n\
  -im_lambda <r>             Tikhonov regularization weight  [0.1]\n\
  -im_gtol <r>               Gradient-norm tolerance        [1e-5]\n\
  -im_rms_tol <r>            Absolute RMS early stop (0=off)   [0]\n\
  -im_rms_rtol <r>           RMS-plateau rel. threshold     [1e-3]\n\
  -im_rms_stall_window <n>   Stalled iters before stopping     [3]\n\
  -im_fixed_materials <ids>  Material IDs frozen in smoothing\n\
  -im_snapshot_interval <n>  Write VTU every N steps (0=off)   [0]\n\
  -im_observed_file <f>      Observed-data file   [input bundle]\n\
  -im_restart <f>            Start from a previous output\n\
  -im_huber <r>              Huber threshold (0=L2)           [0]\n\
  -im_anisotropy <a>         iso | vti                      [iso]\n\
  -im_lambda_anisotropy <r>  Weight of ||X_h - X_v||^2 (vti)  [0]\n\
  -im_precond_probes <n>     Probes of L-BFGS H0 (0=off)      [0]\n\
  -im_precond_power <r>      Exponent of L-BFGS H0          [0.5]\n\
  -im_precond_refresh <n>    Iters between H0 (0=once)        [0]\n\
  -im_gradient_check         Check the gradients and stop\n\
  -im_gradient_check_eps <l> Check step sizes   [1e-1,1e-2,1e-3,1e-4]\n\
\n\
JACOBIAN AND POSTERIOR  (no inversion; defaults in brackets)\n\
  -im_jacobian               Compute Jacobian and sensitivity\n\
  -im_jacobian_check         Check the Jacobian\n\
  -im_jacobian_write         Write the Jacobian\n\
  -im_jacobian_batch <n>     Adjoint RHS per solve           [16]\n\
  -im_jacobian_memory <r>    Memory limit per rank (GiB)      [1]\n\
  -im_posterior              Posterior (needs -im_jacobian)\n\
  -im_posterior_rank <n>     Max eigenpairs (0=memory limit)  [0]\n\
  -im_posterior_tol <r>      Smallest eigenvalue           [0.03]\n\
  -im_posterior_modes <n>    Eigenvectors written             [0]\n\
  -im_posterior_psf <l>      x,y,z points of the PSF\n\
  -im_posterior_check        Check the posterior\n\
\n\
MT DATA  (defaults in brackets)\n\
  -im_mt_components <l>      Fitted, of Zxx,Zxy,Zyx,Zyy,Tzx,Tzy\n\
                             [Zxx,Zxy,Zyx,Zyy]\n\
  -im_mt_error_floor_z <r>   Impedance floor, relative to\n\
                             sqrt(|Zxy Zyx|)                [0.05]\n\
  -im_mt_error_floor_t <r>   Tipper floor, absolute         [0.02]\n\
  -im_mt_core_box <l>        xmin,xmax,ymin,ymax,zmin,zmax; cells\n\
                             with the centroid outside are fixed\n\
\n\
 /observed/<component> holds the observed Zij or Tzj [N_freq x\n\
 N_recv] (complex, NaN = missing); /observed/<component>_error,\n\
 when present, its standard errors, raised to the floors. Cells\n\
 with a face on the lateral or bottom boundary are always fixed.\n\
\n\
EXAMPLES\n\
  mpirun -n 56 ./im.mt -options_file params.txt -output_dir out/\n\
\n\
UNIFIED BINARY\n\
  mpirun -n 56 ./petgem im.mt -options_file params.txt\n\
\n" PETGEM_HELP_FOOTER;

/**
 * @brief Runs the MT inversion kernel (im.mt).
 */
int runMtInverse(int argc, char **argv) {

  if (isVersionRequest(argc, argv)) return printVersion();

  /* Variables declaration */
  KernelRun      run;
  DM             dm;
  Vec            conductivity, materialsId, receivers;
  ImParams       imParams; /* imParams.common holds the parameters shared with fm.mt */
  ImMtParams     imMtParams;
  Grid           grid;
  InversionStats stats;

  PetscFunctionBeginUser;
  PetscCall(beginKernelRun(&argc, &argv, imMtHelp, "im.mt", "Field interpolation", &run));

  /* Parse user parameters */
  PetscCall(beginPhase(&run, PHASE_PARSE));
  PetscCall(readPetgemParams(&imParams.common));
  PetscCall(readImParams(&imParams));
  PetscCall(readImMtParams(&imMtParams));
  PetscCall(endPhase(&run, PHASE_PARSE));
  if (run.helpRequested) {
    PetscCall(endHelpRun(&run));
    return 0;
  }
  PetscCall(logInversionFiles(&imParams));

  /* Case defaults stored in the bundle (fixed materials); CLI values win */
  PetscCall(beginPhase(&run, PHASE_PARSE));
  PetscCall(loadInversionMetaFromBundle(imParams.common.inputFile, &imParams));
  PetscCall(endPhase(&run, PHASE_PARSE));

  /* Load mesh, conductivity, materials, receivers and frequencies */
  PetscCall(beginPhase(&run, PHASE_LOAD));
  PetscCall(loadModelInputs(&imParams.common, &dm, &conductivity, &materialsId, &receivers));
  traceBeginStep(TRACE_STEP_SOURCES);
  PetscCall(loadImMtFrequencies(&imParams, &imMtParams));
  traceEndStep();
  PetscCall(endPhase(&run, PHASE_LOAD));

  /* Setup grid */
  PetscCall(beginPhase(&run, PHASE_GRID));
  traceBeginStep(TRACE_STEP_SPACES);
  PetscCall(setupNedelecGrid(imParams.common.order, PETGEM_BC_NATURAL, &dm, &grid));
  traceEndStep();
  PetscCall(endPhase(&run, PHASE_GRID));
  PetscCall(logGridSummary(dm, &grid, NULL));
  PetscCall(logImMtSummary(&imParams, &imMtParams));

  /* L-BFGS inversion */
  PetscCall(beginPhase(&run, PHASE_SOLVE));
  PetscCall(runMtInversion(&imParams, &imMtParams, dm, &grid, conductivity, materialsId, receivers, &stats));
  PetscCall(endPhase(&run, PHASE_SOLVE));

  PetscCall(printInversionSummary(&run, &imParams, &stats, "forward + adjoint, 2 polarizations"));

  /* Free memory */
  PetscCall(destroyGrid(&grid));
  PetscCall(DMDestroy(&dm));
  PetscCall(VecDestroy(&conductivity));
  PetscCall(VecDestroy(&materialsId));
  PetscCall(VecDestroy(&receivers));

  return petgemTeamsFinalize();
}
