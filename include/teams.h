/*
 * Filename: teams.h
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-12-12
 *
 * Description:
 * MPI rank teams: MPI_COMM_WORLD split into equal blocks of consecutive
 * ranks. Each team runs PETGEM on its own communicator (PETSC_COMM_WORLD);
 * the rank 0 of every team forms the leaders communicator and the ranks
 * with the same rank in every team form the peers communicator.
 */

#ifndef TEAMS_H
#define TEAMS_H

#include <mpi.h>
#include <petscis.h>
#include <petscsys.h>

/** @brief Environment variable with the number of teams (the -petgem_teams command-line option wins). */
#define PETGEM_TEAMS_ENV "PETGEM_TEAMS"

/** @brief Number of teams returned by petgemTeamsRequested for -petgem_teams auto. */
#define PETGEM_TEAMS_AUTO 0

/** @brief Work units of a kernel, the bound of -petgem_teams auto. */
typedef enum {
  PETGEM_TEAM_UNITS_NONE           = 0, /**< No teams: auto gives one team. */
  PETGEM_TEAM_UNITS_FREQUENCIES    = 1, /**< Distinct values of /sources/freq of the bundle. */
  PETGEM_TEAM_UNITS_MT_FREQUENCIES = 2, /**< Distinct values of /mt/freq of the bundle. */
  PETGEM_TEAM_UNITS_TRANSMITTERS   = 3  /**< Distinct values of /sources/transmitter, or the records of /sources. */
} PetgemTeamUnits;

/** @brief Assignment of tasks to rank teams (-petgem_team_schedule). */
typedef enum {
  PETGEM_SCHEDULE_STATIC  = 0, /**< Fixed owners (LPT), reassigned between evaluations. */
  PETGEM_SCHEDULE_DYNAMIC = 1  /**< Each team takes the next task from a shared counter. */
} PetgemSchedule;

/** @brief Names of PetgemSchedule, the values of -petgem_team_schedule. */
extern const char *const PetgemScheduleNames[];

/** @brief Rank teams of a run. */
typedef struct {
  MPI_Comm        world;    /**< MPI_COMM_WORLD. */
  MPI_Comm        team;     /**< Communicator of this rank's team (PETSC_COMM_WORLD with more than one team). */
  MPI_Comm        leaders;  /**< Rank 0 of every team; MPI_COMM_NULL on the other ranks. */
  MPI_Comm        peers;    /**< Ranks with this rank's rank in every team; MPI_COMM_NULL with one team. */
  int             numTeams; /**< Number of teams. */
  int             teamId;   /**< Team of this rank, 0..numTeams-1. */
  int             teamSize; /**< Ranks per team. */
  PetgemSchedule  schedule; /**< Assignment of tasks to the teams. */
  PetgemTeamUnits units;    /**< Work units of the kernel. */
  int             numUnits; /**< Work units read by -petgem_teams auto; 0 without auto. */
  int             minRanks; /**< Ranks per team at least, for -petgem_teams auto (-petgem_team_min_ranks, default 1). */
  PetscBool       ownsMpi;  /**< PETGEM called MPI_Init and calls MPI_Finalize. */
  PetscBool       aligned;  /**< Every socket holds ranks of one team only (set by petgemTeamsSetup). */
} PetgemTeams;

/** @brief Counter shared by the rank teams, held by rank 0 of the world communicator. */
typedef struct {
  MPI_Win    win;    /**< Window of the counter. */
  long long *value;  /**< Counter on world rank 0; no memory elsewhere. */
  MPI_Comm   team;   /**< Team communicator. */
  MPI_Comm   world;  /**< World communicator. */
  int        leader; /**< 1 on rank 0 of each team. */
} PetgemCounter;

/**
 * @brief Number of teams requested on the command line (-petgem_teams N|auto) or in PETGEM_TEAMS.
 *
 * Needs neither MPI nor PETSc. Without a request, numTeams is 1; for auto it
 * is PETGEM_TEAMS_AUTO.
 *
 * @param[in]  argc       Argument count.
 * @param[in]  argv       Argument vector.
 * @param[out] numTeams  Number of teams.
 *
 * @return 0 on success, 1 when the value is neither a positive integer nor auto.
 */
int petgemTeamsRequested(int argc, char **argv, int *numTeams);

/**
 * @brief Number of teams of -petgem_teams auto: the largest divisor G of
 *        numRanks with G <= numUnits and numRanks / G >= minRanks (1 when
 *        none).
 *
 * @param[in] numRanks  Number of MPI ranks.
 * @param[in] numUnits  Work units (at least 1).
 * @param[in] minRanks  Ranks per team at least (at least 1).
 *
 * @return Number of teams.
 */
int petgemTeamsAuto(int numRanks, int numUnits, int minRanks);

/**
 * @brief Splits world into numTeams teams of consecutive ranks.
 *
 * Team g holds world ranks g*teamSize .. (g+1)*teamSize-1. Collective on
 * world; needs MPI only.
 *
 * @param[in]  world      Communicator to split.
 * @param[in]  numTeams  Number of teams; must divide the size of world.
 * @param[out] teams     Teams (ownsMpi is PETSC_FALSE).
 *
 * @return MPI_SUCCESS, or MPI_ERR_ARG when numTeams does not divide the size of world, or an MPI error code.
 */
int petgemTeamsSplit(MPI_Comm world, int numTeams, PetgemTeams *teams);

/**
 * @brief Frees the team, leaders and peers communicators.
 *
 * @param[in,out] teams  Teams.
 */
void petgemTeamsFree(PetgemTeams *teams);

/**
 * @brief Checks that no socket holds ranks of more than one team.
 *
 * The socket of a rank is the physical package of the cores it is bound to.
 * Ranks that are not bound to the cores of one package count as one socket
 * per node. Collective on teams->world.
 *
 * @param[in]  teams   Teams.
 * @param[out] aligned  PETSC_TRUE when every socket holds ranks of one team only.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode petgemTeamsSocketAligned(const PetgemTeams *teams, PetscBool *aligned);

/**
 * @brief Star forest from the cells of team 0 to the same cells of the other teams.
 *
 * Roots: the bs values of every local cell of team 0, in local cell order.
 * Leaves: the bs values of every local cell on the ranks of the other teams.
 * Cells are matched by their bundle cell index. Collective on teams->world.
 *
 * @param[in]  teams     Teams.
 * @param[in]  cellIndex  Bundle cell index of every local cell (on the team communicator).
 * @param[in]  bs         Values per cell.
 * @param[out] sf         Star forest on teams->world.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode petgemTeamsCreateCellSf(const PetgemTeams *teams, IS cellIndex, PetscInt bs, PetscSF *sf);

/**
 * @brief Reduces values over the rank teams; every rank of every team gets the result.
 *
 * The values must be equal on the ranks of a team. The team leaders reduce
 * them, then rank 0 of each team broadcasts the result to its team. No-op
 * with one team. Collective on teams->world.
 *
 * @param[in]     teams  Teams.
 * @param[in,out] v       Values, replaced by the reduction.
 * @param[in]     n       Number of values.
 * @param[in]     type    MPI datatype of v.
 * @param[in]     op      MPI reduction.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode petgemTeamsAllreduce(const PetgemTeams *teams, void *v, int n, MPI_Datatype type, MPI_Op op);

/**
 * @brief Creates the shared counter at 0 (MPI_Win_allocate, passive target).
 *
 * Collective on teams->world.
 *
 * @param[in]  teams   Teams.
 * @param[out] counter  Counter.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode petgemCounterCreate(const PetgemTeams *teams, PetgemCounter *counter);

/**
 * @brief Value of the counter before adding 1, the same on every rank of the team.
 *
 * Rank 0 of the team calls MPI_Fetch_and_op and broadcasts the value to the
 * team. Collective on the team communicator.
 *
 * @param[in,out] counter  Counter.
 * @param[out]    value    Value before the increment.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode petgemCounterNext(PetgemCounter *counter, long long *value);

/**
 * @brief Frees the counter. Collective on the world communicator.
 *
 * @param[in,out] counter  Counter.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode petgemCounterDestroy(PetgemCounter *counter);

/**
 * @brief Teams of the current run (one team spanning MPI_COMM_WORLD by default).
 *
 * @return Teams set by beginKernelRun.
 */
const PetgemTeams *petgemTeams(void);

/**
 * @brief Splits MPI_COMM_WORLD before PetscInitialize when more than one team or auto is requested.
 *
 * With one team nothing is done (PETSc initializes MPI). Otherwise calls
 * MPI_Init, splits MPI_COMM_WORLD and sets PETSC_COMM_WORLD to the team.
 * With auto, world rank 0 reads the work units from the HDF5 bundle of
 * -input_filename (command line, the files of -options_file on the command
 * line, or PETSC_OPTIONS) and the number of teams is petgemTeamsAuto, with
 * the ranks per team bounded below by -petgem_team_min_ranks (same sources;
 * 1 with -help). On a
 * bad request, rank 0 prints the reason and MPI_COMM_WORLD is aborted.
 *
 * @param[in,out] argc   Argument count.
 * @param[in,out] argv   Argument vector.
 * @param[in]     units  Work units of the kernel.
 *
 * @return 0 on success, non-zero on a bad request before MPI is initialized.
 */
int petgemTeamsInitialize(int *argc, char ***argv, PetgemTeamUnits units);

/**
 * @brief After PetscInitialize: checks the options database and silences PETSc standard output outside team 0.
 *
 * Fails when -petgem_teams in the options database (for instance from an
 * options file) differs from the value used to split. Sets aligned with
 * petgemTeamsSocketAligned. Reads -petgem_team_schedule static|dynamic
 * (default static). With more than one team, a PETSc error prints its
 * message and aborts MPI_COMM_WORLD.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode petgemTeamsSetup(void);

/**
 * @brief PetscFinalize, then frees the teams and calls MPI_Finalize when PETGEM initialized MPI.
 *
 * @return 0 on success, or the error code of PetscFinalize.
 */
int petgemTeamsFinalize(void);

#endif /* TEAMS_H */
