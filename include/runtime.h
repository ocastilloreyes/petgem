/*
 * Filename: runtime.h
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-10-09
 *
 * Description:
 * Run scaffolding shared by the PETGEM kernels: PETSc start-up, timed log
 * stages with their Extrae phase events (trace.h) and the common run-report
 * sections.
 */

#ifndef RUNTIME_H
#define RUNTIME_H

#include <petsc.h>

#include "inversion.h"
#include "io.h"
#include "solver.h"

/** @brief Closing lines of every kernel's -help intro text. */
#define PETGEM_HELP_FOOTER                                                                                                                 \
  "MORE\n"                                                                                                                                 \
  "  -help        Full option database, incl. advanced PETSc flags.\n"                                                                     \
  "  -help intro  This concise usage summary, then exit.\n"                                                                                \
  "  --version    Print the PETGEM version and exit.\n"                                                                                    \
  "\n"                                                                                                                                     \
  " Docs: github.com/ocastilloreyes/petgem\n"                                                                                              \
  "================================================================\n"

/**
 * @brief Phases of a kernel run, in execution order.
 *
 * Each phase is a PETSc log stage and an Extrae event of type
 * TRACE_TYPE_PHASE (TRACE_PHASE_PARSE to TRACE_PHASE_OUTPUT, trace.h).
 */
typedef enum { PHASE_PARSE, PHASE_LOAD, PHASE_GRID, PHASE_ASSEMBLY, PHASE_SOLVE, PHASE_OUTPUT, NUM_PHASES } KernelPhase;

/**
 * @brief State of one kernel run.
 */
typedef struct {
  const char    *name;                /**< Kernel name, e.g. "fm.csem". */
  const char    *outputStage;         /**< Name of the PHASE_OUTPUT stage. */
  PetscBool      helpRequested;       /**< -help was given: parse options and exit. */
  PetscLogStage  stage[NUM_PHASES];   /**< PETSc log stage per phase. */
  PetscLogDouble elapsed[NUM_PHASES]; /**< Accumulated wall time per phase (s). */
  PetscLogDouble start;               /**< Start time of the open phase. */
} KernelRun;

/**
 * @brief Returns PETSC_TRUE when argv[1] is --version.
 *
 * @param[in] argc  Argument count from main().
 * @param[in] argv  Argument vector from main().
 *
 * @return PetscBool PETSC_TRUE when argv[1] is --version.
 */
PetscBool isVersionRequest(int argc, char **argv);

/**
 * @brief Prints "PETGEM version X.Y.Z" with plain printf (no PETSc needed).
 *
 * @return int 0, to be used as the process exit status.
 */
int printVersion(void);

/**
 * @brief Initializes PETSc, registers the phase stages and prints the header.
 *
 * The header is skipped under -help. With -petgem_teams (or PETGEM_TEAMS)
 * above 1, MPI_COMM_WORLD is split first and PETSC_COMM_WORLD is the team
 * (teams.h); im.csem, im.mt and fm.tdcsem accept more than one team.
 *
 * @param[in,out] argc         Argument count from main().
 * @param[in,out] argv         Argument vector from main().
 * @param[in]     help         Usage text shown by -help intro.
 * @param[in]     name         Kernel name.
 * @param[in]     outputStage  Name of the PHASE_OUTPUT stage.
 * @param[out]    run          Run state.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode beginKernelRun(int *argc, char ***argv, const char help[], const char *name, const char *outputStage, KernelRun *run);

/**
 * @brief Opens a phase: pushes its log stage and starts its timer.
 *
 * @param[in,out] run    Kernel run.
 * @param[in]     phase  Phase.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode beginPhase(KernelRun *run, KernelPhase phase);

/**
 * @brief Closes a phase: adds the elapsed time and pops its log stage.
 *
 * @param[in,out] run    Kernel run.
 * @param[in]     phase  Phase.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode endPhase(KernelRun *run, KernelPhase phase);

/**
 * @brief Ends a -help run: prints the usage tip and finalizes PETSc (and MPI when PETGEM initialized it).
 *
 * @param[in] run  Kernel run.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode endHelpRun(const KernelRun *run);

/**
 * @brief Prints the timers, the peak memory and the closing banner.
 *
 * Collective on MPI_COMM_WORLD.
 *
 * @param[in] labels  Timer labels.
 * @param[in] times   Timer values in seconds.
 * @param[in] n       Number of timers.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode printRunSummary(const char *const labels[], const PetscLogDouble times[], PetscInt n);

/**
 * @brief Time spent reading parameters, loading the bundle and setting up the grid.
 *
 * @param[in] run  Kernel run.
 *
 * @return Sum of the PHASE_PARSE, PHASE_LOAD and PHASE_GRID times (s).
 */
PetscLogDouble setupTime(const KernelRun *run);

/**
 * @brief Prints the timers of a forward kernel (load + grid, assembly, solve, output) and the footer.
 *
 * @param[in] run  Kernel run.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode printForwardSummary(const KernelRun *run);

/**
 * @brief Prints the "Solve" section: solver name, right-hand sides, setup and
 *        solve times, KSP iterations and convergence status.
 *
 * @param[in] comm  Communicator (rank 0 prints).
 * @param[in] info  Summary of the solve (solveMaxwellSystem).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logSolve(MPI_Comm comm, const SolveInfo *info);

/**
 * @brief Prints the "Files" section: input bundle and output file.
 *
 * @param[in] comm    Communicator (rank 0 prints).
 * @param[in] params  Parameters carrying the input bundle and the output path.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logFiles(MPI_Comm comm, const PetgemParams *params);

/**
 * @brief Prints the "Files" section of an inversion: input bundle, output
 *        file, external observed data, snapshot directory and interval, and
 *        the sensitivity VTU of -im_jacobian.
 *
 * @param[in] imParams  Inversion parameters.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logInversionFiles(const ImParams *imParams);

/**
 * @brief Prints the "Solve" section of an inversion (solver, right-hand
 *        sides, linear solves, operator setups, L-BFGS H0 solves, status),
 *        the timers, the peak memory and the closing banner.
 *
 * Collective on MPI_COMM_WORLD (every team calls it).
 *
 * @param[in] run       Kernel run (phase times).
 * @param[in] imParams  Inversion parameters.
 * @param[in] stats     Inversion statistics.
 * @param[in] solves    What the linear solves count (e.g. "forward + adjoint").
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode printInversionSummary(const KernelRun *run, const ImParams *imParams, const InversionStats *stats, const char *solves);

#endif
