/*
 * Filename: teams.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-12-12
 *
 * Description:
 * MPI rank teams: MPI_COMM_WORLD split into equal blocks of consecutive
 * ranks. Each team runs PETGEM on its own communicator (PETSC_COMM_WORLD);
 * the rank 0 of every team forms the leaders communicator and the ranks
 * with the same rank in every team form the peers communicator.
 */

#if defined(__linux__)
#define _GNU_SOURCE
#include <sched.h>
#endif

/* C libraries */
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* PETSc libraries */
#include <petscsf.h>
#include <petscviewerhdf5.h>

/* PETGEM functions */
#include "common.h"
#include "teams.h"

/** Rules of countDatasetValues: every value, distinct values, largest value plus one. */
#define COUNT_ALL      0
#define COUNT_DISTINCT 1
#define COUNT_MAX_ID   2

/** -petgem_teams auto was requested on the command line or in PETGEM_TEAMS. */
static int autoRequested = 0;

static PetgemTeams runTeams = {.world    = MPI_COMM_WORLD,
                               .team     = MPI_COMM_WORLD,
                               .leaders  = MPI_COMM_NULL,
                               .peers    = MPI_COMM_NULL,
                               .numTeams = 1,
                               .teamId   = 0,
                               .teamSize = 0,
                               .schedule = PETGEM_SCHEDULE_STATIC,
                               .units    = PETGEM_TEAM_UNITS_NONE,
                               .numUnits = 0,
                               .minRanks = 1,
                               .aligned  = PETSC_TRUE,
                               .ownsMpi  = PETSC_FALSE};

const char *const PetgemScheduleNames[] = {"static", "dynamic"};

/**
 * @brief Ends a run stopped before PetscInitialize: flushes the messages, finalizes MPI on every rank and exits with status 1.
 */
static void exitWorld(void) {
  fflush(stderr);
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize();
  exit(1);
}

/**
 * @brief Parses a positive int.
 *
 * @param[in]  s      Text.
 * @param[out] value  Parsed value, set on success.
 *
 * @return 0 on success, 1 when s is not a positive int.
 */
static int parsePositiveInt(const char *s, int *value) {
  char *end;
  long  v;

  if (!s || !*s) return 1;
  errno = 0;
  v     = strtol(s, &end, 10);
  if (errno || *end != '\0' || v < 1 || v > INT_MAX) return 1;
  *value = (int)v;
  return 0;
}

/**
 * @brief qsort comparison of doubles.
 *
 * @param[in] a  First value.
 * @param[in] b  Second value.
 *
 * @return -1, 0 or 1.
 */
static int compareDoubles(const void *a, const void *b) {
  const double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/**
 * @brief Value of an option in a whitespace-separated options text read from a stream (# starts a comment).
 *
 * @param[in]  fp     Stream.
 * @param[in]  key    Option, with its leading dash.
 * @param[out] value  Value of the last occurrence, set when found.
 * @param[in]  len    Size of value.
 *
 * @return 1 when the option is found, 0 otherwise.
 */
static int scanOptionStream(FILE *fp, const char *key, char *value, size_t len) {
  char token[PETSC_MAX_PATH_LEN];
  int  found = 0, take = 0;

  while (fscanf(fp, "%4095s", token) == 1) {
    if (token[0] == '#') {
      int c;
      while ((c = fgetc(fp)) != EOF && c != '\n') continue;
      take = 0;
      continue;
    }
    if (take) {
      snprintf(value, len, "%s", token);
      found = 1;
    }
    take = (strcmp(token, key) == 0);
  }
  return found;
}

/**
 * @brief Value of an option on the command line, else in the files of -options_file on the command line, else in PETSC_OPTIONS.
 *
 * @param[in]  argc   Argument count.
 * @param[in]  argv   Argument vector.
 * @param[in]  key    Option, with its leading dash.
 * @param[out] value  Value, set when found.
 * @param[in]  len    Size of value.
 *
 * @return 1 when the option is found, 0 otherwise.
 */
static int findOptionValue(int argc, char **argv, const char *key, char *value, size_t len) {
  const char *env   = getenv("PETSC_OPTIONS");
  int         found = 0;

  for (int i = 1; i + 1 < argc; i++)
    if (strcmp(argv[i], key) == 0) {
      snprintf(value, len, "%s", argv[i + 1]);
      found = 1;
    }
  if (found) return 1;
  for (int i = 1; i + 1 < argc; i++) {
    FILE *fp;

    if (strcmp(argv[i], "-options_file") != 0 || !(fp = fopen(argv[i + 1], "r"))) continue;
    found = scanOptionStream(fp, key, value, len) || found;
    fclose(fp);
  }
  if (found || !env) return found;
  {
    FILE *fp = tmpfile();

    if (!fp) return 0;
    fputs(env, fp);
    rewind(fp);
    found = scanOptionStream(fp, key, value, len);
    fclose(fp);
  }
  return found;
}

/**
 * @brief Number of values of an HDF5 dataset written by PETSc (a trailing dimension of 2 holds complex values; real parts count).
 *
 * @param[in]  file   HDF5 file.
 * @param[in]  path   Dataset.
 * @param[in]  rule   COUNT_ALL, COUNT_DISTINCT or COUNT_MAX_ID (largest value rounded, plus one).
 * @param[out] count  Number of values.
 *
 * @return 0 on success, 1 when the dataset cannot be read.
 */
static int countDatasetValues(hid_t file, const char *path, int rule, int *count) {
  hid_t   dset, space;
  hsize_t dims[2] = {0, 1};
  int     ndims, stride;
  size_t  total, n;
  double *buf;

  if ((dset = H5Dopen2(file, path, H5P_DEFAULT)) < 0) return 1;
  space = H5Dget_space(dset);
  ndims = H5Sget_simple_extent_ndims(space);
  if (ndims < 1 || ndims > 2 || H5Sget_simple_extent_dims(space, dims, NULL) < 0) {
    H5Sclose(space);
    H5Dclose(dset);
    return 1;
  }
  H5Sclose(space);
  total  = (size_t)dims[0] * (ndims == 2 ? (size_t)dims[1] : 1);
  stride = (ndims == 2 && dims[1] == 2) ? 2 : 1;
  n      = total / (size_t)stride;
  if (!(buf = malloc((total ? total : 1) * sizeof(double))) || H5Dread(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) < 0) {
    free(buf);
    H5Dclose(dset);
    return 1;
  }
  H5Dclose(dset);
  for (size_t i = 0; i < n; i++) buf[i] = buf[i * (size_t)stride];
  *count = (int)n;
  if (rule == COUNT_MAX_ID) {
    double top = -1.0;
    for (size_t i = 0; i < n; i++) top = buf[i] > top ? buf[i] : top;
    *count = (int)floor(top + 0.5) + 1;
  }
  if (rule == COUNT_DISTINCT && n > 0) {
    qsort(buf, n, sizeof(double), compareDoubles);
    *count = 1;
    for (size_t i = 1; i < n; i++)
      if (buf[i] != buf[i - 1]) (*count)++;
  }
  free(buf);
  return 0;
}

/**
 * @brief Work units of a kernel in an HDF5 bundle.
 *
 * @param[in]  bundle    Bundle file.
 * @param[in]  units     Work units of the kernel.
 * @param[out] numUnits  Number of work units.
 *
 * @return 0 on success, 1 when the bundle or its dataset cannot be read.
 */
static int countBundleUnits(const char *bundle, PetgemTeamUnits units, int *numUnits) {
  H5E_auto2_t handler;
  void       *data;
  hid_t       file;
  int         err = 1;

  *numUnits = 1;
  if (units == PETGEM_TEAM_UNITS_NONE) return 0;
  H5Eget_auto2(H5E_DEFAULT, &handler, &data);
  H5Eset_auto2(H5E_DEFAULT, NULL, NULL);
  if ((file = H5Fopen(bundle, H5F_ACC_RDONLY, H5P_DEFAULT)) >= 0) {
    switch (units) {
    case PETGEM_TEAM_UNITS_FREQUENCIES:
      err = countDatasetValues(file, "/sources/freq", COUNT_DISTINCT, numUnits);
      break;
    case PETGEM_TEAM_UNITS_MT_FREQUENCIES:
      err = countDatasetValues(file, "/mt/freq", COUNT_DISTINCT, numUnits);
      break;
    case PETGEM_TEAM_UNITS_TRANSMITTERS:
      if (H5Lexists(file, "/sources", H5P_DEFAULT) > 0 && H5Lexists(file, "/sources/transmitter", H5P_DEFAULT) > 0)
        err = countDatasetValues(file, "/sources/transmitter", COUNT_MAX_ID, numUnits);
      else
        err = countDatasetValues(file, "/sources/freq", COUNT_ALL, numUnits);
      break;
    default:
      break;
    }
    H5Fclose(file);
  }
  H5Eset_auto2(H5E_DEFAULT, handler, data);
  return err || *numUnits < 1;
}

/**
 * @brief Work units of -petgem_teams auto, read on world rank 0 and broadcast; aborts MPI_COMM_WORLD on failure.
 *
 * @param[in] argc   Argument count.
 * @param[in] argv   Argument vector.
 * @param[in] units  Work units of the kernel.
 *
 * @return Number of work units.
 */
static int autoUnits(int argc, char **argv, PetgemTeamUnits units) {
  char bundle[PETSC_MAX_PATH_LEN] = "";
  int  rank, numUnits = 1, status = 0;

  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank == 0 && units != PETGEM_TEAM_UNITS_NONE) {
    if (!findOptionValue(argc, argv, "-input_filename", bundle, sizeof(bundle)))
      status = 1;
    else if (countBundleUnits(bundle, units, &numUnits))
      status = 2;
  }
  {
    int pair[2] = {status, numUnits};

    if (MPI_Bcast(pair, 2, MPI_INT, 0, MPI_COMM_WORLD) != MPI_SUCCESS) MPI_Abort(MPI_COMM_WORLD, 1);
    status   = pair[0];
    numUnits = pair[1];
  }
  if (status) {
    if (rank == 0) {
      if (status == 1)
        fprintf(stderr,
                "PETGEM: -petgem_teams auto needs -input_filename on the command line, in an -options_file file or in PETSC_OPTIONS\n");
      else
        fprintf(stderr, "PETGEM: -petgem_teams auto cannot read the work units of %s\n", bundle);
    }
    exitWorld();
  }
  return numUnits;
}

/**
 * @brief Socket (physical package) of the cores the calling process is bound to.
 *
 * @return Package id, or -1 when the process is not bound to the cores of one
 *         package or the platform does not report it.
 */
static int boundPackage(void) {
  int package = -1;
#if defined(__linux__)
  cpu_set_t mask;

  if (sched_getaffinity(0, sizeof(mask), &mask) != 0) return -1;
  for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
    char  path[96];
    FILE *fp;
    int   id;

    if (!CPU_ISSET(cpu, &mask)) continue;
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
    if (!(fp = fopen(path, "r"))) return -1;
    if (fscanf(fp, "%d", &id) != 1) id = -1;
    fclose(fp);
    if (id < 0 || (package >= 0 && id != package)) return -1;
    package = id;
  }
#endif
  return package;
}

/**
 * @brief PETSc error handler with more than one team: prints the error and aborts MPI_COMM_WORLD.
 *
 * @param[in] comm  Communicator of the error.
 * @param[in] line  Line of the error.
 * @param[in] fun   Function of the error.
 * @param[in] file  File of the error.
 * @param[in] n     PETSc error code.
 * @param[in] p     PETSC_ERROR_INITIAL or PETSC_ERROR_REPEAT.
 * @param[in] mess  Error message.
 * @param[in] ctx   Unused.
 *
 * @return The error code (not reached: MPI_COMM_WORLD is aborted).
 */
static PetscErrorCode abortWorldErrorHandler(MPI_Comm comm, int line, const char *fun, const char *file, PetscErrorCode n, PetscErrorType p,
                                             const char *mess, void *ctx) {
  (void)PetscTraceBackErrorHandler(comm, line, fun, file, n, p, mess, ctx);
  MPI_Abort(MPI_COMM_WORLD, n == PETSC_SUCCESS ? 1 : (int)n);
  return n;
}

/**
 * @brief PetscVFPrintf of the ranks outside team 0: discards standard output, prints the rest (errors).
 *
 * @param[in] fd      Output stream.
 * @param[in] format  Format string.
 * @param[in] argp    Arguments of the format.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode silentVFPrintf(FILE *fd, const char format[], va_list argp) {
  if (fd != PETSC_STDOUT) return PetscVFPrintfDefault(fd, format, argp);
  return PETSC_SUCCESS;
}

/**
 * @brief Number of teams requested on the command line (-petgem_teams N) or in PETGEM_TEAMS.
 */
int petgemTeamsRequested(int argc, char **argv, int *numTeams) {
  const char *env = getenv(PETGEM_TEAMS_ENV);

  *numTeams = 1;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "-petgem_teams") == 0) {
      if (i + 1 < argc && strcmp(argv[i + 1], "auto") == 0) {
        *numTeams = PETGEM_TEAMS_AUTO;
        return 0;
      }
      if (i + 1 >= argc || parsePositiveInt(argv[i + 1], numTeams)) {
        fprintf(stderr, "PETGEM: -petgem_teams needs a positive integer or auto\n");
        return 1;
      }
      return 0;
    }
  }
  if (env && strcmp(env, "auto") == 0) {
    *numTeams = PETGEM_TEAMS_AUTO;
    return 0;
  }
  if (env && parsePositiveInt(env, numTeams)) {
    fprintf(stderr, "PETGEM: %s=%s is neither a positive integer nor auto\n", PETGEM_TEAMS_ENV, env);
    return 1;
  }
  return 0;
}

/**
 * @brief Number of teams of -petgem_teams auto: the largest divisor of numRanks not above numUnits with at least minRanks ranks per team.
 */
int petgemTeamsAuto(int numRanks, int numUnits, int minRanks) {
  for (int g = PetscMin(numRanks, numUnits); g > 1; g--)
    if (numRanks % g == 0 && numRanks / g >= minRanks) return g;
  return 1;
}

/**
 * @brief Splits world into numTeams teams of consecutive ranks.
 */
int petgemTeamsSplit(MPI_Comm world, int numTeams, PetgemTeams *teams) {
  int rank, size, err;

  if ((err = MPI_Comm_rank(world, &rank)) != MPI_SUCCESS) return err;
  if ((err = MPI_Comm_size(world, &size)) != MPI_SUCCESS) return err;
  if (numTeams < 1 || size % numTeams != 0) return MPI_ERR_ARG;

  teams->world    = world;
  teams->numTeams = numTeams;
  teams->teamSize = size / numTeams;
  teams->teamId   = rank / teams->teamSize;
  teams->ownsMpi  = PETSC_FALSE;
  teams->aligned  = PETSC_TRUE;
  if ((err = MPI_Comm_split(world, teams->teamId, rank, &teams->team)) != MPI_SUCCESS) return err;
  if ((err = MPI_Comm_split(world, (rank % teams->teamSize == 0) ? 0 : MPI_UNDEFINED, rank, &teams->leaders)) != MPI_SUCCESS) return err;
  teams->peers = MPI_COMM_NULL;
  if (numTeams == 1) return MPI_SUCCESS;
  return MPI_Comm_split(world, rank % teams->teamSize, rank, &teams->peers);
}

/**
 * @brief Frees the team, leaders and peers communicators.
 */
void petgemTeamsFree(PetgemTeams *teams) {
  if (teams->team != MPI_COMM_NULL && teams->team != MPI_COMM_WORLD) MPI_Comm_free(&teams->team);
  if (teams->leaders != MPI_COMM_NULL) MPI_Comm_free(&teams->leaders);
  if (teams->peers != MPI_COMM_NULL) MPI_Comm_free(&teams->peers);
  teams->team    = MPI_COMM_NULL;
  teams->leaders = MPI_COMM_NULL;
  teams->peers   = MPI_COMM_NULL;
}

/**
 * @brief Checks that no socket holds ranks of more than one team.
 */
PetscErrorCode petgemTeamsSocketAligned(const PetgemTeams *teams, PetscBool *aligned) {
  PetscFunctionBeginUser;
  MPI_Comm node, socket;
  int      rank, ids[2], local;

  PetscCallMPI(MPI_Comm_rank(teams->world, &rank));
  PetscCallMPI(MPI_Comm_split_type(teams->world, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node));
  PetscCallMPI(MPI_Comm_split(node, boundPackage() + 1, rank, &socket));
  PetscCallMPI(MPI_Comm_free(&node));
  ids[0] = teams->teamId;
  ids[1] = -teams->teamId;
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, ids, 2, MPI_INT, MPI_MIN, socket));
  PetscCallMPI(MPI_Comm_free(&socket));
  local = (ids[0] == -ids[1]);
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &local, 1, MPI_INT, MPI_LAND, teams->world));
  *aligned = local ? PETSC_TRUE : PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Star forest from the cells of team 0 to the same cells of the other teams.
 */
PetscErrorCode petgemTeamsCreateCellSf(const PetgemTeams *teams, IS cellIndex, PetscInt bs, PetscSF *sf) {
  PetscFunctionBeginUser;
  PetscInt        numLocal, numCells, range[2];
  const PetscInt *idx;
  PetscInt       *values;
  PetscLayout     layout;

  PetscCall(ISGetLocalSize(cellIndex, &numLocal));
  PetscCallMPI(MPI_Allreduce(&numLocal, &numCells, 1, MPIU_INT, MPI_SUM, teams->team));
  range[0] = numCells;
  range[1] = -numCells;
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, range, 2, MPIU_INT, MPI_MIN, teams->world));
  PetscCheck(range[0] == -range[1], teams->world, PETSC_ERR_ARG_SIZ,
             "The teams hold meshes of %" PetscInt_FMT " to %" PetscInt_FMT " cells", range[0], -range[1]);

  PetscCall(PetscMalloc1(PetscMax(bs * numLocal, 1), &values));
  PetscCall(ISGetIndices(cellIndex, &idx));
  for (PetscInt i = 0; i < numLocal; i++)
    for (PetscInt j = 0; j < bs; j++) values[bs * i + j] = bs * idx[i] + j;
  PetscCall(ISRestoreIndices(cellIndex, &idx));

  PetscCall(PetscLayoutCreate(teams->world, &layout));
  PetscCall(PetscLayoutSetSize(layout, bs * numCells));
  PetscCall(PetscLayoutSetUp(layout));
  if (teams->teamId == 0)
    PetscCall(PetscSFCreateByMatchingIndices(layout, bs * numLocal, values, NULL, 0, 0, NULL, NULL, 0, NULL, sf));
  else
    PetscCall(PetscSFCreateByMatchingIndices(layout, 0, NULL, NULL, 0, bs * numLocal, values, NULL, 0, NULL, sf));
  PetscCall(PetscLayoutDestroy(&layout));
  PetscCall(PetscFree(values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Reduces values over the rank teams; every rank of every team gets the result.
 */
PetscErrorCode petgemTeamsAllreduce(const PetgemTeams *teams, void *v, int n, MPI_Datatype type, MPI_Op op) {
  PetscFunctionBeginUser;
  if (teams->numTeams == 1) PetscFunctionReturn(PETSC_SUCCESS);
  if (teams->leaders != MPI_COMM_NULL) PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, v, n, type, op, teams->leaders));
  PetscCallMPI(MPI_Bcast(v, n, type, 0, teams->team));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Creates the shared counter at 0 (MPI_Win_allocate, passive target).
 */
PetscErrorCode petgemCounterCreate(const PetgemTeams *teams, PetgemCounter *counter) {
  PetscFunctionBeginUser;
  int rank, grank;

  PetscCallMPI(MPI_Comm_rank(teams->world, &rank));
  PetscCallMPI(MPI_Comm_rank(teams->team, &grank));
  counter->world  = teams->world;
  counter->team   = teams->team;
  counter->leader = (grank == 0);
  PetscCallMPI(MPI_Win_allocate(rank == 0 ? (MPI_Aint)sizeof(long long) : 0, (int)sizeof(long long), MPI_INFO_NULL, teams->world,
                                &counter->value, &counter->win));
  if (rank == 0) *counter->value = 0;
  PetscCallMPI(MPI_Win_lock_all(0, counter->win));
  if (rank == 0) PetscCallMPI(MPI_Win_sync(counter->win));
  PetscCallMPI(MPI_Barrier(teams->world));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Value of the counter before adding 1, the same on every rank of the team.
 */
PetscErrorCode petgemCounterNext(PetgemCounter *counter, long long *value) {
  PetscFunctionBeginUser;
  if (counter->leader) {
    const long long one = 1;
    PetscCallMPI(MPI_Fetch_and_op(&one, value, MPI_LONG_LONG, 0, 0, MPI_SUM, counter->win));
    PetscCallMPI(MPI_Win_flush(0, counter->win));
  }
  PetscCallMPI(MPI_Bcast(value, 1, MPI_LONG_LONG, 0, counter->team));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Frees the counter.
 */
PetscErrorCode petgemCounterDestroy(PetgemCounter *counter) {
  PetscFunctionBeginUser;
  if (counter->win == MPI_WIN_NULL) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCallMPI(MPI_Win_unlock_all(counter->win));
  PetscCallMPI(MPI_Win_free(&counter->win));
  counter->value = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Teams of the current run.
 */
const PetgemTeams *petgemTeams(void) {
  return &runTeams;
}

/**
 * @brief Splits MPI_COMM_WORLD before PetscInitialize when more than one team is requested.
 */
int petgemTeamsInitialize(int *argc, char ***argv, PetgemTeamUnits units) {
  int numTeams, rank, err;

  runTeams.units = units;
  if (petgemTeamsRequested(*argc, *argv, &numTeams)) return 1;
  autoRequested = (numTeams == PETGEM_TEAMS_AUTO);
  for (int i = 1; i < *argc && numTeams == PETGEM_TEAMS_AUTO; i++)
    if (strcmp((*argv)[i], "-help") == 0 || strcmp((*argv)[i], "--help") == 0) numTeams = 1;
  runTeams.numTeams = numTeams;
  if (numTeams == 1) return 0;

  MPI_Init(argc, argv);
  if (numTeams == PETGEM_TEAMS_AUTO) {
    int size;

    char text[64];

    MPI_Comm_size(MPI_COMM_WORLD, &size);
    runTeams.numUnits = autoUnits(*argc, *argv, units);
    if (findOptionValue(*argc, *argv, "-petgem_team_min_ranks", text, sizeof(text)) && parsePositiveInt(text, &runTeams.minRanks)) {
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      if (rank == 0) {
        fprintf(stderr, "PETGEM: -petgem_team_min_ranks needs a positive integer\n");
      }
      exitWorld();
    }
    numTeams = petgemTeamsAuto(size, runTeams.numUnits, runTeams.minRanks);
  }
  err = petgemTeamsSplit(MPI_COMM_WORLD, numTeams, &runTeams);
  if (err != MPI_SUCCESS) {
    int size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank == 0) {
      fprintf(stderr, "PETGEM: %d teams do not divide %d MPI ranks\n", numTeams, size);
    }
    exitWorld();
  }
  runTeams.ownsMpi = PETSC_TRUE;
  PETSC_COMM_WORLD = runTeams.team;
  return 0;
}

/**
 * @brief After PetscInitialize: checks the options database and silences PETSc standard output outside team 0.
 */
PetscErrorCode petgemTeamsSetup(void) {
  PetscFunctionBeginUser;
  PetscInt  schedule = PETGEM_SCHEDULE_STATIC;
  PetscBool set;
  char      text[64];
  int       value = 0;

  PetscCall(PetscOptionsGetString(NULL, NULL, "-petgem_teams", text, sizeof(text), &set));
  if (set && strcmp(text, "auto") != 0 && parsePositiveInt(text, &value)) value = -1;
  PetscCheck(!set || (autoRequested ? strcmp(text, "auto") == 0 : value == runTeams.numTeams), PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP,
             "-petgem_teams %s in the options database differs from the request used to split MPI_COMM_WORLD: give it on the command line "
             "or in %s",
             text, PETGEM_TEAMS_ENV);
  PetscCall(PetscOptionsGetEList(NULL, NULL, "-petgem_team_schedule", PetgemScheduleNames, 2, &schedule, NULL));
  PetscCall(PetscOptionsHasName(NULL, NULL, "-petgem_team_min_ranks", &set));
  runTeams.schedule = (PetgemSchedule)schedule;
  if (runTeams.numTeams == 1) {
    PetscMPIInt size;

    PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
    runTeams.teamSize = size;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  if (runTeams.teamId != 0) PetscVFPrintf = silentVFPrintf;
  PetscCall(PetscPushErrorHandler(abortWorldErrorHandler, NULL));
  PetscCall(petgemTeamsSocketAligned(&runTeams, &runTeams.aligned));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief PetscFinalize, then frees the teams and calls MPI_Finalize when PETGEM initialized MPI.
 */
int petgemTeamsFinalize(void) {
  PetscErrorCode ierr = PetscFinalize();

  if (runTeams.ownsMpi) {
    petgemTeamsFree(&runTeams);
    MPI_Finalize();
  }
  return (int)ierr;
}
