/*
 * Filename: tasks.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-12-12
 *
 * Description:
 * Tasks of a multi-frequency run (the entries of one frequency) and their
 * assignment to rank teams: longest processing time first (LPT).
 */

/* PETGEM functions */
#include "tasks.h"

/**
 * @brief Owners of the LPT assignment of the tasks.
 *
 * @param[in]  numTasks   Number of tasks.
 * @param[in]  tasks      Tasks with their costs.
 * @param[in]  numTeams  Number of teams.
 * @param[out] owner      Team of every task.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode lptOwners(PetscInt numTasks, const PetgemTask tasks[], int numTeams, int owner[]) {
  PetscFunctionBeginUser;
  PetscInt  *sorted;
  PetscReal *load;

  PetscCall(PetscMalloc2(PetscMax(numTasks, 1), &sorted, numTeams, &load));
  for (PetscInt t = 0; t < numTasks; t++) {
    PetscInt j = t;
    while (j > 0 && tasks[sorted[j - 1]].cost < tasks[t].cost) {
      sorted[j] = sorted[j - 1];
      j--;
    }
    sorted[j] = t;
  }
  for (int g = 0; g < numTeams; g++) load[g] = 0.0;
  for (PetscInt i = 0; i < numTasks; i++) {
    const PetscInt t    = sorted[i];
    int            best = 0;
    for (int g = 1; g < numTeams; g++)
      if (load[g] < load[best]) best = g;
    owner[t] = best;
    load[best] += tasks[t].cost;
  }
  PetscCall(PetscFree2(sorted, load));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Tasks of an evaluation order grouped by frequency.
 */
PetscErrorCode petgemTasksByFrequency(const PetscReal freqs[], const PetscInt order[], PetscInt n, PetscInt numColumns, PetscInt *numTasks,
                                      PetgemTask **tasks) {
  PetscFunctionBeginUser;
  PetscInt m = 0;

  PetscCall(PetscMalloc1(PetscMax(n, 1), tasks));
  for (PetscInt j = 0; j < n; j++) {
    if (m > 0 && freqs[order[j]] == freqs[order[(*tasks)[m - 1].first]]) {
      (*tasks)[m - 1].count++;
      continue;
    }
    (*tasks)[m].first = j;
    (*tasks)[m].count = 1;
    (*tasks)[m].owner = 0;
    m++;
  }
  for (PetscInt t = 0; t < m; t++) (*tasks)[t].cost = (PetscReal)((*tasks)[t].count * numColumns);
  *numTasks = m;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Largest team load of an assignment.
 */
PetscReal petgemTasksMakespan(PetscInt numTasks, const PetgemTask tasks[], int numTeams) {
  PetscReal max = 0.0;

  for (int g = 0; g < numTeams; g++) {
    PetscReal load = 0.0;
    for (PetscInt t = 0; t < numTasks; t++)
      if (tasks[t].owner == g) load += tasks[t].cost;
    max = PetscMax(max, load);
  }
  return max;
}

/**
 * @brief LPT assignment: tasks in decreasing cost, each to the least loaded team.
 */
PetscErrorCode petgemTasksAssignLpt(PetscInt numTasks, PetgemTask tasks[], int numTeams) {
  PetscFunctionBeginUser;
  int *owner;

  PetscCall(PetscMalloc1(PetscMax(numTasks, 1), &owner));
  PetscCall(lptOwners(numTasks, tasks, numTeams, owner));
  for (PetscInt t = 0; t < numTasks; t++) tasks[t].owner = owner[t];
  PetscCall(PetscFree(owner));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Replaces the assignment by the LPT one when it lowers the makespan by more than PETGEM_TASKS_REBALANCE.
 */
PetscErrorCode petgemTasksRebalance(PetscInt numTasks, PetgemTask tasks[], int numTeams, PetscBool *changed) {
  PetscFunctionBeginUser;
  const PetscReal current = petgemTasksMakespan(numTasks, tasks, numTeams);
  PetgemTask     *trial;

  *changed = PETSC_FALSE;
  PetscCall(PetscMalloc1(PetscMax(numTasks, 1), &trial));
  PetscCall(PetscArraycpy(trial, tasks, numTasks));
  PetscCall(petgemTasksAssignLpt(numTasks, trial, numTeams));
  if (petgemTasksMakespan(numTasks, trial, numTeams) < (1.0 - PETGEM_TASKS_REBALANCE) * current) {
    for (PetscInt t = 0; t < numTasks; t++) {
      if (tasks[t].owner != trial[t].owner) *changed = PETSC_TRUE;
      tasks[t].owner = trial[t].owner;
    }
  }
  PetscCall(PetscFree(trial));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Reassigns the tasks after an evaluation, from the measured task times.
 */
PetscErrorCode petgemTasksUpdate(PetscInt numTasks, PetgemTask tasks[], int numTeams, PetgemTasksBalance *balance) {
  PetscFunctionBeginUser;
  const PetscReal measured = petgemTasksMakespan(numTasks, tasks, numTeams);
  PetscBool       changed;

  if (!balance->previous) PetscCall(PetscMalloc1(PetscMax(numTasks, 1), &balance->previous));
  if (balance->before > 0.0) {
    const PetscReal before = balance->before;

    balance->before = 0.0;
    if (measured > (1.0 - 0.5 * PETGEM_TASKS_REBALANCE) * before) {
      for (PetscInt t = 0; t < numTasks; t++) tasks[t].owner = balance->previous[t];
      balance->frozen = PETSC_TRUE;
      balance->numReverted++;
      PetscFunctionReturn(PETSC_SUCCESS);
    }
  }
  if (balance->frozen) PetscFunctionReturn(PETSC_SUCCESS);
  for (PetscInt t = 0; t < numTasks; t++) balance->previous[t] = tasks[t].owner;
  PetscCall(petgemTasksRebalance(numTasks, tasks, numTeams, &changed));
  if (changed) {
    balance->before = measured;
    balance->numReassign++;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Frees the state of the reassignments.
 */
PetscErrorCode petgemTasksBalanceDestroy(PetgemTasksBalance *balance) {
  PetscFunctionBeginUser;
  PetscCall(PetscFree(balance->previous));
  balance->before = 0.0;
  balance->frozen = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}
