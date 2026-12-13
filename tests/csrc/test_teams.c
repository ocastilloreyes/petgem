/*
 * Filename: test_teams.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-12-12
 *
 * Description:
 * petgemTeamsSplit and petgemTeamsRequested: team sizes and ids,
 * consecutive ranks per team, leaders and peers communicators, rejection of
 * a team count that does not divide the ranks, and the
 * command-line/environment request. petgemTeamsCreateCellSf: broadcast and
 * sum of two values per cell between teams that number and distribute the
 * cells differently. petgemCounter*: over three rounds of N tasks, every
 * value goes to one team, the same on all its ranks, and each team stops
 * on one value past the round. Usage: test_teams <order> (order ignored).
 */

#include <stdlib.h>

#include <petscis.h>
#include <petscsf.h>
#include <petscsys.h>

#include "teams.h"
#include "petgem_test.h"

/**
 * @brief Bundle cell of local position p in team g: N cells split unevenly, numbered differently per team.
 *
 * @param[in] g  Team.
 * @param[in] p  Local position.
 * @param[in] N  Number of cells.
 *
 * @return Bundle cell index.
 */
static PetscInt cellOf(int g, PetscInt p, PetscInt N) {
  const PetscInt c = (p + 3 * g) % N;
  return (g % 2) ? N - 1 - c : c;
}

/**
 * @brief Checks the broadcast and the sum of petgemTeamsCreateCellSf with two values per cell.
 *
 * @param[in] g  Teams.
 */
static void checkCellSF(const PetgemTeams *g) {
  const PetscInt bs = 2, N = 5 * g->teamSize + 2;
  int            grank;
  PetscInt       start = 0, n, *idx;
  PetscScalar   *root, *leaf;
  IS             cellIndex;
  PetscSF        sf;

  MPI_Comm_rank(g->team, &grank);
  for (int r = 0; r < grank; r++) start += N / g->teamSize + (r < N % g->teamSize ? 1 : 0);
  n = N / g->teamSize + (grank < N % g->teamSize ? 1 : 0);
  PetscMalloc1(n, &idx);
  for (PetscInt i = 0; i < n; i++) idx[i] = cellOf(g->teamId, start + i, N);
  ISCreateGeneral(g->team, n, idx, PETSC_OWN_POINTER, &cellIndex);
  PT_CHECK(petgemTeamsCreateCellSf(g, cellIndex, bs, &sf) == PETSC_SUCCESS, "G=%d: petgemTeamsCreateCellSf failed", g->numTeams);
  ISGetIndices(cellIndex, (const PetscInt **)&idx);

  PetscMalloc2(bs * n + 1, &root, bs * n + 1, &leaf);
  for (PetscInt i = 0; i < n; i++)
    for (PetscInt j = 0; j < bs; j++) {
      root[bs * i + j] = (g->teamId == 0) ? (PetscScalar)(1000 * idx[i] + j) : 0.0;
      leaf[bs * i + j] = -1.0;
    }
  PetscSFBcastBegin(sf, MPIU_SCALAR, root, leaf, MPI_REPLACE);
  PetscSFBcastEnd(sf, MPIU_SCALAR, root, leaf, MPI_REPLACE);
  for (PetscInt i = 0; g->teamId != 0 && i < n; i++)
    for (PetscInt j = 0; j < bs; j++)
      PT_CHECK(PetscRealPart(leaf[bs * i + j]) == (PetscReal)(1000 * idx[i] + j),
               "G=%d team %d: cell %" PetscInt_FMT " value %" PetscInt_FMT " got %g", g->numTeams, g->teamId, idx[i], j,
               (double)PetscRealPart(leaf[bs * i + j]));

  for (PetscInt i = 0; i < n; i++)
    for (PetscInt j = 0; j < bs; j++) {
      root[bs * i + j] = 0.0;
      leaf[bs * i + j] = (PetscScalar)(bs * idx[i] + j + 1);
    }
  PetscSFReduceBegin(sf, MPIU_SCALAR, leaf, root, MPIU_SUM);
  PetscSFReduceEnd(sf, MPIU_SCALAR, leaf, root, MPIU_SUM);
  for (PetscInt i = 0; g->teamId == 0 && i < n; i++)
    for (PetscInt j = 0; j < bs; j++)
      PT_CHECK(PetscRealPart(root[bs * i + j]) == (PetscReal)((g->numTeams - 1) * (bs * idx[i] + j + 1)),
               "G=%d: sum at cell %" PetscInt_FMT " value %" PetscInt_FMT " is %g", g->numTeams, idx[i], j,
               (double)PetscRealPart(root[bs * i + j]));

  ISRestoreIndices(cellIndex, (const PetscInt **)&idx);
  PetscFree2(root, leaf);
  PetscSFDestroy(&sf);
  ISDestroy(&cellIndex);
}

/**
 * @brief Checks that petgemCounterNext gives every value of three rounds to one team, the same on its ranks.
 *
 * @param[in] g  Teams.
 */
static void checkCounter(const PetgemTeams *g) {
  const int     N = 5, rounds = 3, span = N + g->numTeams;
  PetgemCounter counter;
  int          *hits;
  long long     base = 0;

  PT_CHECK(petgemCounterCreate(g, &counter) == PETSC_SUCCESS, "G=%d: petgemCounterCreate failed", g->numTeams);
  hits = (int *)calloc((size_t)(rounds * span), sizeof(int));
  for (int r = 0; r < rounds; r++) {
    if (g->leaders != MPI_COMM_NULL) MPI_Barrier(g->leaders);
    for (;;) {
      long long v, lo, hi;
      int       grank;

      PT_CHECK(petgemCounterNext(&counter, &v) == PETSC_SUCCESS, "G=%d: petgemCounterNext failed", g->numTeams);
      MPI_Allreduce(&v, &lo, 1, MPI_LONG_LONG, MPI_MIN, g->team);
      MPI_Allreduce(&v, &hi, 1, MPI_LONG_LONG, MPI_MAX, g->team);
      PT_CHECK(lo == hi, "G=%d: ranks of team %d got %lld and %lld", g->numTeams, g->teamId, lo, hi);
      PT_CHECK(v >= base && v < base + span, "G=%d round %d: value %lld outside [%lld, %lld)", g->numTeams, r, v, base, base + span);
      MPI_Comm_rank(g->team, &grank);
      if (grank == 0 && v >= 0 && v < rounds * span) hits[v]++;
      if (v - base >= N) break;
    }
    base += span;
  }
  MPI_Allreduce(MPI_IN_PLACE, hits, rounds * span, MPI_INT, MPI_SUM, g->world);
  for (int v = 0; v < rounds * span; v++) PT_CHECK(hits[v] == 1, "G=%d: value %d drawn %d times", g->numTeams, v, hits[v]);
  free(hits);
  PT_CHECK(petgemCounterDestroy(&counter) == PETSC_SUCCESS, "G=%d: petgemCounterDestroy failed", g->numTeams);
}

/**
 * @brief Checks petgemTeamsSplit with numTeams teams: sizes, ids, leaders, peers and the checks above.
 *
 * @param[in] numTeams  Number of teams.
 */
static void checkSplit(int numTeams) {
  PetgemTeams g;
  int         rank, size, grank, gsize, lsize = -1;

  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size % numTeams != 0) {
    PT_CHECK(petgemTeamsSplit(MPI_COMM_WORLD, numTeams, &g) == MPI_ERR_ARG, "%d teams on %d ranks not rejected", numTeams, size);
    return;
  }
  PT_CHECK(petgemTeamsSplit(MPI_COMM_WORLD, numTeams, &g) == MPI_SUCCESS, "split into %d teams failed", numTeams);
  MPI_Comm_rank(g.team, &grank);
  MPI_Comm_size(g.team, &gsize);
  PT_CHECK(g.numTeams == numTeams && g.teamSize == size / numTeams, "G=%d: numTeams %d teamSize %d", numTeams, g.numTeams, g.teamSize);
  PT_CHECK(gsize == g.teamSize, "G=%d: team communicator size %d, expected %d", numTeams, gsize, g.teamSize);
  PT_CHECK(g.teamId == rank / g.teamSize && grank == rank % g.teamSize, "G=%d: rank %d in team %d as %d", numTeams, rank, g.teamId, grank);
  PT_CHECK((grank == 0) == (g.leaders != MPI_COMM_NULL), "G=%d: rank %d leaders membership", numTeams, rank);
  if (g.leaders != MPI_COMM_NULL) {
    int lrank;

    MPI_Comm_size(g.leaders, &lsize);
    MPI_Comm_rank(g.leaders, &lrank);
    PT_CHECK(lsize == numTeams && lrank == g.teamId, "G=%d: leaders size %d rank %d", numTeams, lsize, lrank);
  }
  PT_CHECK((numTeams == 1) == (g.peers == MPI_COMM_NULL), "G=%d: peers communicator %s", numTeams,
           g.peers == MPI_COMM_NULL ? "missing" : "with one team");
  if (g.peers != MPI_COMM_NULL) {
    int prank, psize;

    MPI_Comm_size(g.peers, &psize);
    MPI_Comm_rank(g.peers, &prank);
    PT_CHECK(psize == numTeams && prank == g.teamId, "G=%d: peers size %d rank %d", numTeams, psize, prank);
    checkCellSF(&g);
    checkCounter(&g);
  }
  {
    int sum = 1, expect = g.teamSize;

    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_INT, MPI_SUM, g.team);
    PT_CHECK(sum == expect, "G=%d: reduction on the team gives %d, expected %d", numTeams, sum, expect);
  }
  {
    PetscBool aligned;

    PT_CHECK(petgemTeamsSocketAligned(&g, &aligned) == PETSC_SUCCESS, "G=%d: socket check failed", numTeams);
    PT_CHECK(numTeams > 1 || aligned, "one team must be socket aligned");
  }
  petgemTeamsFree(&g);
  PT_CHECK(g.team == MPI_COMM_NULL && g.leaders == MPI_COMM_NULL && g.peers == MPI_COMM_NULL, "G=%d: communicators not freed", numTeams);
}

/**
 * @brief Checks petgemTeamsRequested on the command line and in PETGEM_TEAMS.
 */
static void checkRequested(void) {
  char *a1[] = {"x", "-petgem_teams", "3", NULL};
  char *a2[] = {"x", "-petgem_teams", "0", NULL};
  char *a3[] = {"x", "-petgem_teams", NULL};
  char *a4[] = {"x", "-order", "2", NULL};
  char *a5[] = {"x", "-petgem_teams", "auto", NULL};
  int   n;

  unsetenv(PETGEM_TEAMS_ENV);
  PT_CHECK(petgemTeamsRequested(3, a1, &n) == 0 && n == 3, "argv 3 -> %d", n);
  PT_CHECK(petgemTeamsRequested(3, a2, &n) != 0, "argv 0 accepted");
  PT_CHECK(petgemTeamsRequested(2, a3, &n) != 0, "missing value accepted");
  PT_CHECK(petgemTeamsRequested(3, a4, &n) == 0 && n == 1, "default -> %d", n);
  PT_CHECK(petgemTeamsRequested(3, a5, &n) == 0 && n == PETGEM_TEAMS_AUTO, "argv auto -> %d", n);
  setenv(PETGEM_TEAMS_ENV, "4", 1);
  PT_CHECK(petgemTeamsRequested(3, a4, &n) == 0 && n == 4, "environment 4 -> %d", n);
  PT_CHECK(petgemTeamsRequested(3, a1, &n) == 0 && n == 3, "command line must win over the environment (%d)", n);
  setenv(PETGEM_TEAMS_ENV, "auto", 1);
  PT_CHECK(petgemTeamsRequested(3, a4, &n) == 0 && n == PETGEM_TEAMS_AUTO, "environment auto -> %d", n);
  setenv(PETGEM_TEAMS_ENV, "2x", 1);
  PT_CHECK(petgemTeamsRequested(3, a4, &n) != 0, "environment 2x accepted");
  unsetenv(PETGEM_TEAMS_ENV);
}

/**
 * @brief Checks the rule of -petgem_teams auto: the largest divisor of the ranks not above the work units.
 */
static void checkAuto(void) {
  const int ranks[] = {4, 4, 6, 7, 4, 1, 112, 336, 336, 336, 4}, units[] = {3, 2, 4, 3, 10, 5, 9, 6, 12, 12, 4},
            minRanks[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 56, 8}, teams[] = {2, 2, 3, 1, 4, 1, 8, 6, 12, 6, 1};

  for (int i = 0; i < 11; i++)
    PT_CHECK(petgemTeamsAuto(ranks[i], units[i], minRanks[i]) == teams[i], "auto(%d ranks, %d units, >= %d ranks) = %d, expected %d",
             ranks[i], units[i], minRanks[i], petgemTeamsAuto(ranks[i], units[i], minRanks[i]), teams[i]);
}

/**
 * @brief Runs the request and auto checks, then the team checks for 1 to 4 teams and one team per rank.
 */
int main(int argc, char **argv) {
  int size;

  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  checkRequested();
  checkAuto();
  for (int g = 1; g <= 4; g++) checkSplit(g);
  checkSplit(size);
  {
    int failures = pt_failures;

    MPI_Allreduce(MPI_IN_PLACE, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    pt_failures = failures;
  }
  int rc = pt_report("test_teams");
  PetscCall(PetscFinalize());
  return rc;
}
