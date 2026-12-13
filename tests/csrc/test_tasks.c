/*
 * Filename: test_tasks.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-12-12
 *
 * Description:
 * petgemTasksByFrequency, petgemTasksAssignLpt, petgemTasksMakespan and
 * petgemTasksRebalance: tasks of an evaluation order, the LPT owners of a
 * fixed example and the reassignment threshold. petgemTasksUpdate: a
 * reassignment that lowers the measured makespan is kept; one that does not
 * is undone and stops the reassignments. Usage: test_tasks <order> (order
 * ignored).
 */

#include <petscsys.h>

#include "petgem_test.h"
#include "tasks.h"

/**
 * @brief Checks petgemTasksByFrequency: one task per frequency of the evaluation order and its cost.
 */
static void checkByFrequency(void) {
  const PetscReal freqs[] = {1.0, 10.0, 1.0, 10.0, 100.0};
  const PetscInt  order[] = {0, 2, 1, 3, 4};
  PetgemTask     *tasks;
  PetscInt        n;

  PT_CHECK(petgemTasksByFrequency(freqs, order, 5, 2, &n, &tasks) == PETSC_SUCCESS, "petgemTasksByFrequency failed");
  PT_CHECK(n == 3, "%" PetscInt_FMT " tasks, expected 3", n);
  if (n == 3) {
    PT_CHECK(tasks[0].first == 0 && tasks[0].count == 2 && tasks[0].cost == 4.0, "task 0: first %" PetscInt_FMT " count %" PetscInt_FMT,
             tasks[0].first, tasks[0].count);
    PT_CHECK(tasks[1].first == 2 && tasks[1].count == 2 && tasks[1].cost == 4.0, "task 1: first %" PetscInt_FMT " count %" PetscInt_FMT,
             tasks[1].first, tasks[1].count);
    PT_CHECK(tasks[2].first == 4 && tasks[2].count == 1 && tasks[2].cost == 2.0, "task 2: first %" PetscInt_FMT " count %" PetscInt_FMT,
             tasks[2].first, tasks[2].count);
  }
  PetscFree(tasks);
}

/**
 * @brief Checks the LPT owners and the case of more teams than tasks.
 */
static void checkLpt(void) {
  const PetscReal cost[]  = {5.0, 4.0, 3.0, 3.0, 2.0, 2.0, 1.0};
  const int       owner[] = {0, 1, 2, 2, 1, 0, 1};
  PetgemTask      tasks[7];

  for (PetscInt t = 0; t < 7; t++) tasks[t] = (PetgemTask){.first = t, .count = 1, .cost = cost[t], .owner = 0};
  PT_CHECK(petgemTasksMakespan(7, tasks, 3) == 20.0, "makespan of one owner %g", (double)petgemTasksMakespan(7, tasks, 3));
  PT_CHECK(petgemTasksAssignLpt(7, tasks, 3) == PETSC_SUCCESS, "petgemTasksAssignLpt failed");
  for (PetscInt t = 0; t < 7; t++)
    PT_CHECK(tasks[t].owner == owner[t], "task %" PetscInt_FMT ": owner %d, expected %d", t, tasks[t].owner, owner[t]);
  PT_CHECK(petgemTasksMakespan(7, tasks, 3) == 7.0, "LPT makespan %g, expected 7", (double)petgemTasksMakespan(7, tasks, 3));

  for (PetscInt t = 0; t < 7; t++) tasks[t].owner = 0;
  PT_CHECK(petgemTasksAssignLpt(7, tasks, 9) == PETSC_SUCCESS, "petgemTasksAssignLpt with more teams than tasks failed");
  for (PetscInt t = 0; t < 7; t++) PT_CHECK(tasks[t].owner == (int)t, "9 teams: task %" PetscInt_FMT " owner %d", t, tasks[t].owner);
}

/**
 * @brief Checks that petgemTasksRebalance moves tasks only when the makespan falls by PETGEM_TASKS_REBALANCE.
 */
static void checkRebalance(void) {
  PetgemTask tasks[4] = {{0, 1, 10.0, 0}, {1, 1, 10.0, 1}, {2, 1, 1.0, 0}, {3, 1, 1.0, 0}};
  PetscBool  changed;

  PT_CHECK(petgemTasksRebalance(4, tasks, 2, &changed) == PETSC_SUCCESS, "petgemTasksRebalance failed");
  PT_CHECK(changed && petgemTasksMakespan(4, tasks, 2) == 11.0, "12 -> 11 not reassigned (makespan %g)",
           (double)petgemTasksMakespan(4, tasks, 2));
  PT_CHECK(petgemTasksRebalance(4, tasks, 2, &changed) == PETSC_SUCCESS && !changed, "LPT assignment reassigned");

  tasks[2]       = (PetgemTask){2, 1, 0.3, 0};
  tasks[3]       = (PetgemTask){3, 1, 0.3, 0};
  tasks[0].owner = 0;
  tasks[1].owner = 1;
  PT_CHECK(petgemTasksRebalance(4, tasks, 2, &changed) == PETSC_SUCCESS, "petgemTasksRebalance failed");
  PT_CHECK(!changed && tasks[2].owner == 0 && tasks[3].owner == 0, "10.6 -> 10.3 (below the threshold) reassigned");
}

/**
 * @brief Checks petgemTasksUpdate: a reassignment kept, one undone with the assignment frozen, none after the freeze.
 */
static void checkUpdate(void) {
  PetgemTasksBalance balance  = {0};
  PetgemTask         tasks[4] = {{0, 1, 10.0, 0}, {1, 1, 10.0, 1}, {2, 1, 1.0, 0}, {3, 1, 1.0, 0}};
  int                owners[4];

  /* 12 -> 11 proposed; measured 10.5 after it: kept, LPT already, no change */
  PT_CHECK(petgemTasksUpdate(4, tasks, 2, &balance) == PETSC_SUCCESS && balance.numReassign == 1, "first update did not reassign");
  for (PetscInt t = 0; t < 4; t++) owners[t] = tasks[t].owner;
  tasks[0].cost = tasks[1].cost = 9.5;
  PT_CHECK(petgemTasksUpdate(4, tasks, 2, &balance) == PETSC_SUCCESS && !balance.frozen && balance.numReverted == 0,
           "a reassignment that lowered the makespan was undone");

  /* Team 1 slower: costs follow the team; a new reassignment does not pay and is undone */
  tasks[1].cost = 14.0;
  PT_CHECK(petgemTasksUpdate(4, tasks, 2, &balance) == PETSC_SUCCESS && balance.numReassign == 2, "second update did not reassign");
  for (PetscInt t = 0; t < 4; t++) owners[t] = balance.previous[t];
  for (PetscInt t = 0; t < 4; t++) tasks[t].cost = (tasks[t].owner == 1) ? 14.0 : 9.5;
  PT_CHECK(petgemTasksUpdate(4, tasks, 2, &balance) == PETSC_SUCCESS && balance.frozen && balance.numReverted == 1,
           "a reassignment without gain was kept");
  for (PetscInt t = 0; t < 4; t++) PT_CHECK(tasks[t].owner == owners[t], "task %" PetscInt_FMT " not restored", t);
  tasks[0].cost = 30.0;
  PT_CHECK(petgemTasksUpdate(4, tasks, 2, &balance) == PETSC_SUCCESS && balance.numReassign == 2, "reassigned after the freeze");
  PT_CHECK(petgemTasksBalanceDestroy(&balance) == PETSC_SUCCESS, "petgemTasksBalanceDestroy failed");
}

/**
 * @brief Runs the task checks.
 */
int main(int argc, char **argv) {
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  checkByFrequency();
  checkLpt();
  checkRebalance();
  checkUpdate();
  int rc = pt_report("test_tasks");
  PetscCall(PetscFinalize());
  return rc;
}
