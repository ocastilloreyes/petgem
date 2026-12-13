/*
 * Filename: runtime.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-10-09
 *
 * Description:
 * Run scaffolding shared by the PETGEM kernels: PETSc start-up, timed log
 * stages (with optional Extrae events) and the common run-report sections.
 */

/* C libraries */
#include <stdio.h>
#include <string.h>

/* PETGEM functions */
#include "common.h"
#include "inversion.h"
#include "io.h"
#include "runtime.h"
#include "teams.h"
#include "version.h"

/* Extrae library for performance analysis */
#ifdef USE_EXTRAE
#include "extrae_user_events.h"
#endif

#define EXTRAE_EVENT_TYPE  1000
#define EXTRAE_INIT        1
#define EXTRAE_HEADER      2
#define EXTRAE_FIRST_PHASE 3
#define EXTRAE_SUMMARY     9

/**
 * @brief Emits an Extrae event of type EXTRAE_EVENT_TYPE.
 *
 * No-op unless built with USE_EXTRAE.
 *
 * @param[in] value  Event value; 0 closes the current event.
 */
static void extraeEvent(int value) {
#ifdef USE_EXTRAE
  Extrae_event(EXTRAE_EVENT_TYPE, value);
#else
  (void)value;
#endif
}

/**
 * @brief Returns PETSC_TRUE when argv[1] is --version.
 */
PetscBool isVersionRequest(int argc, char **argv) {
  return (PetscBool)(argc > 1 && strcmp(argv[1], "--version") == 0);
}

/**
 * @brief Prints "PETGEM version X.Y.Z" with plain printf (no PETSc
 *        needed).
 */
int printVersion(void) {
  printf("PETGEM version %d.%d.%d\n", VERSION_MAJOR, VERSION_MINOR, VERSION_PATCH);
  return 0;
}

/**
 * @brief Initializes PETSc, registers the phase stages and prints the
 *        header.
 */
PetscErrorCode beginKernelRun(int *argc, char ***argv, const char help[], const char *name, const char *outputStage, KernelRun *run) {
  PetscFunctionBeginUser;

  const char *stageNames[NUM_PHASES] = {"Read parameters", "Load input bundle", "Setup grid", "Assembly", "Linear solve", outputStage};

  PetgemTeamUnits units = PETGEM_TEAM_UNITS_NONE;

  if (strcmp(name, "im.csem") == 0)
    units = PETGEM_TEAM_UNITS_FREQUENCIES;
  else if (strcmp(name, "im.mt") == 0)
    units = PETGEM_TEAM_UNITS_MT_FREQUENCIES;
  else if (strcmp(name, "fm.tdcsem") == 0)
    units = PETGEM_TEAM_UNITS_TRANSMITTERS;
  extraeEvent(EXTRAE_INIT);
  if (petgemTeamsInitialize(argc, argv, units)) return PETSC_ERR_ARG_WRONG;
  PetscCall(PetscInitialize(argc, argv, NULL, help));
  PetscCall(petgemTeamsSetup());
  PetscCheck(petgemTeams()->numTeams == 1 || units != PETGEM_TEAM_UNITS_NONE, PETSC_COMM_WORLD, PETSC_ERR_SUP,
             "%s does not support -petgem_teams > 1", name);
  PetscCall(PetscMemzero(run, sizeof(*run)));
  run->name        = name;
  run->outputStage = outputStage;
  PetscCall(PetscOptionsHasHelp(NULL, &run->helpRequested));
  for (PetscInt p = 0; p < NUM_PHASES; p++) PetscCall(PetscLogStageRegister(stageNames[p], &run->stage[p]));
  extraeEvent(0);

  extraeEvent(EXTRAE_HEADER);
  if (!run->helpRequested) PetscCall(printHeader(name));
  if (!run->helpRequested && petgemTeams()->numUnits > 0) {
    const char *unitNames[] = {"work units", "frequencies", "frequencies", "transmitters"};
    int         worldSize;

    PetscCallMPI(MPI_Comm_size(MPI_COMM_WORLD, &worldSize));
    PetscCall(logKvf(PETSC_COMM_WORLD, "Teams (auto)", "%d x %d ranks (largest divisor of %d ranks <= %d %s; >= %d ranks per team)",
                     petgemTeams()->numTeams, worldSize / petgemTeams()->numTeams, worldSize, petgemTeams()->numUnits,
                     unitNames[petgemTeams()->units], petgemTeams()->minRanks));
  }
  if (!run->helpRequested && !petgemTeams()->aligned)
    PetscCall(logWarning(
        PETSC_COMM_WORLD,
        "A socket holds ranks of more than one team: use whole sockets per team (srun --distribution=block:block --hint=nomultithread)"));
  extraeEvent(0);

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Opens a phase: pushes its log stage and starts its timer.
 */
PetscErrorCode beginPhase(KernelRun *run, KernelPhase phase) {
  PetscFunctionBeginUser;
  extraeEvent(EXTRAE_FIRST_PHASE + (int)phase);
  PetscCall(PetscLogStagePush(run->stage[phase]));
  PetscCall(PetscTime(&run->start));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Closes a phase: adds the elapsed time and pops its log stage.
 */
PetscErrorCode endPhase(KernelRun *run, KernelPhase phase) {
  PetscFunctionBeginUser;
  PetscLogDouble now;
  PetscCall(PetscTime(&now));
  run->elapsed[phase] += now - run->start;
  PetscCall(PetscLogStagePop());
  extraeEvent(0);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Ends a -help run: prints the usage tip and finalizes PETSc (and MPI when PETGEM initialized it).
 */
PetscErrorCode endHelpRun(const KernelRun *run) {
  PetscFunctionBeginUser;
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "\nTip: '%s -help intro' shows the concise usage summary.\n", run->name));
  PetscCall((PetscErrorCode)petgemTeamsFinalize());
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the timers, the peak memory and the closing banner.
 */
PetscErrorCode printRunSummary(const char *const labels[], const PetscLogDouble times[], PetscInt n) {
  PetscFunctionBeginUser;
  extraeEvent(EXTRAE_SUMMARY);
  PetscCall(printTimers(labels, times, n));
  PetscCall(printPeakMemory());
  PetscCall(printFooter());
  extraeEvent(0);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Time spent reading parameters, loading the bundle and setting up
 *        the grid.
 */
PetscLogDouble setupTime(const KernelRun *run) {
  return run->elapsed[PHASE_PARSE] + run->elapsed[PHASE_LOAD] + run->elapsed[PHASE_GRID];
}

/**
 * @brief Prints the timers of a forward kernel (load + grid, assembly,
 *        solve, output) and the footer.
 */
PetscErrorCode printForwardSummary(const KernelRun *run) {
  PetscFunctionBeginUser;
  const char *const    labels[] = {"Load + grid", "Assembly", "Linear solve", run->outputStage};
  const PetscLogDouble times[]  = {setupTime(run), run->elapsed[PHASE_ASSEMBLY], run->elapsed[PHASE_SOLVE], run->elapsed[PHASE_OUTPUT]};
  PetscCall(printRunSummary(labels, times, 4));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "Solve" section: solver name, right-hand sides, setup and
 *        solve times, KSP iterations and convergence status.
 */
PetscErrorCode logSolve(MPI_Comm comm, const SolveInfo *info) {
  PetscFunctionBeginUser;
  PetscCall(logSection(comm, "Solve"));
  PetscCall(logKvStr(comm, "Solver", info->solver));
  PetscCall(logKvInt(comm, "Right-hand sides", info->numRhs));
  PetscCall(logKvf(comm, "Setup / solve (s)", "%.1f / %.1f", (double)info->tSetup, (double)info->tSolve));
  PetscCall(logKvInt(comm, "KSP iterations", info->its));
  PetscCall(logKvStr(comm, "Status", info->reason > 0 ? "converged" : KSPConvergedReasons[info->reason]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "Files" section: input bundle and output file.
 */
PetscErrorCode logFiles(MPI_Comm comm, const PetgemParams *params) {
  PetscFunctionBeginUser;
  char outFile[PETSC_MAX_PATH_LEN];
  PetscCall(buildOutputPath(params, ".h5", outFile, sizeof(outFile)));
  PetscCall(logSection(comm, "Files"));
  PetscCall(logKvStr(comm, "Input file", params->inputFile));
  PetscCall(logKvStr(comm, "Output file", outFile));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "Files" section of an inversion: input bundle, output
 *        file, external observed data, snapshot directory and sensitivity VTU.
 */
PetscErrorCode logInversionFiles(const ImParams *imParams) {
  PetscFunctionBeginUser;
  MPI_Comm comm = PETSC_COMM_WORLD;
  char     path[PETSC_MAX_PATH_LEN], name[PETSC_MAX_PATH_LEN];

  PetscCall(logFiles(comm, &imParams->common));
  if (imParams->observedFile[0] != '\0') PetscCall(logKvStr(comm, "Observed data file", imParams->observedFile));
  if (imParams->snapshotInterval > 0) {
    PetscCall(joinPath(imParams->common.outputDirectory, "snapshots", path, sizeof(path)));
    PetscCall(logKvf(comm, "VTU snapshots", "%s, every %s accepted step(s)", path, formatGroupedInt(imParams->snapshotInterval)));
  }
  if (imParams->jacobian) {
    PetscCall(PetscSNPrintf(name, sizeof(name), "%s_sensitivity.pvtu", imParams->common.outputFilename));
    PetscCall(joinPath(imParams->common.outputDirectory, name, path, sizeof(path)));
    PetscCall(logKvStr(comm, "Sensitivity VTU", path));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "Solve" section of an inversion, the timers, the peak
 *        memory and the closing banner.
 */
PetscErrorCode printInversionSummary(const KernelRun *run, const ImParams *imParams, const InversionStats *stats, const char *solves) {
  PetscFunctionBeginUser;
  MPI_Comm             comm      = PETSC_COMM_WORLD;
  const PetscBool      multiTeam = (PetscBool)(petgemTeams()->numTeams > 1);
  const char *const    labels[]  = {"Load + grid",
                                    "Setup",
                                    "Assembly",
                                    "Linear solve",
                                imParams->jacobian ? "Jacobian products" : "Gradient + L-BFGS",
                                multiTeam ? "Team synchronization" : "Output",
                                    "Output"};
  const PetscLogDouble times[]   = {setupTime(run), stats->tSetup,    stats->tAssembly,
                                    stats->tSolver, stats->tGradient, multiTeam ? stats->tTeamWait : stats->tOutput,
                                    stats->tOutput};

  PetscCall(logSection(comm, "Solve"));
  PetscCall(logKvStr(comm, "Solver", stats->solver));
  PetscCall(logKvInt(comm, "Right-hand sides", stats->numRhs));
  PetscCall(logKvf(comm, "Linear solves", "%s (%s)", formatGroupedInt(stats->numSolves), solves));
  PetscCall(logKvStr(comm, "Operator setups", formatGroupedInt(stats->numOperators)));
  if (stats->numPrecond > 0)
    PetscCall(
        logKvf(comm, "L-BFGS H0 solves", "%s (%" PetscInt_FMT " estimates)", formatGroupedInt(stats->numPrecondSolves), stats->numPrecond));
  PetscCall(logKvStr(comm, "Status", stats->failReason == 0 ? "converged" : KSPConvergedReasons[stats->failReason]));
  PetscCall(printRunSummary(labels, times, multiTeam ? 7 : 6));
  PetscFunctionReturn(PETSC_SUCCESS);
}
