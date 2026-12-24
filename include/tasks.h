/*
 * Filename: tasks.h
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-12-12
 *
 * Description:
 * Tasks of a multi-frequency run (the entries of one frequency) and their
 * assignment to rank teams: longest processing time first (LPT).
 */

#ifndef TASKS_H
#define TASKS_H

#include <petscsys.h>

/** @brief Relative makespan reduction that triggers a reassignment (petgemTasksRebalance). */
#define PETGEM_TASKS_REBALANCE 0.05

/** @brief Entries of one frequency, run by one team. */
typedef struct {
  PetscInt  first; /**< First position of the task in the evaluation order. */
  PetscInt  count; /**< Entries of the task. */
  PetscReal cost;  /**< Cost estimate (s after the first measurement). */
  int       owner; /**< Team that runs the task. */
} PetgemTask;

/**
 * @brief Tasks of an evaluation order grouped by frequency.
 *
 * Consecutive entries of order with the same frequency form one task. The
 * cost estimate is count x numColumns; the owner is 0.
 *
 * @param[in]  freqs       Frequency of every entry.
 * @param[in]  order       Entries in evaluation order, grouped by frequency.
 * @param[in]  n           Number of entries.
 * @param[in]  numColumns  Right-hand sides per entry.
 * @param[out] numTasks    Number of tasks.
 * @param[out] tasks       Tasks (caller frees with PetscFree).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode petgemTasksByFrequency(const PetscReal freqs[], const PetscInt order[], PetscInt n, PetscInt numColumns, PetscInt *numTasks,
                                      PetgemTask **tasks);

/**
 * @brief Largest team load of an assignment.
 *
 * @param[in] numTasks   Number of tasks.
 * @param[in] tasks      Tasks with cost and owner.
 * @param[in] numTeams  Number of teams.
 *
 * @return Sum of the task costs of the most loaded team.
 */
PetscReal petgemTasksMakespan(PetscInt numTasks, const PetgemTask tasks[], int numTeams);

/**
 * @brief LPT assignment: tasks in decreasing cost, each to the least loaded team.
 *
 * Ties go to the lower task index and the lower team id, so equal inputs
 * give equal assignments on every rank.
 *
 * @param[in]     numTasks   Number of tasks.
 * @param[in,out] tasks      Tasks; owner is set here.
 * @param[in]     numTeams  Number of teams.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode petgemTasksAssignLpt(PetscInt numTasks, PetgemTask tasks[], int numTeams);

/**
 * @brief Replaces the assignment by the LPT one when it lowers the makespan by more than PETGEM_TASKS_REBALANCE.
 *
 * @param[in]     numTasks   Number of tasks.
 * @param[in,out] tasks      Tasks with their current costs; owner may change.
 * @param[in]     numTeams  Number of teams.
 * @param[out]    changed    PETSC_TRUE when the owners changed.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode petgemTasksRebalance(PetscInt numTasks, PetgemTask tasks[], int numTeams, PetscBool *changed);

/** @brief State of the reassignments between evaluations (petgemTasksUpdate). */
typedef struct {
  int      *previous;    /**< Owners before the last reassignment. */
  PetscReal before;      /**< Measured makespan before the last reassignment; 0 when none is pending. */
  PetscBool frozen;      /**< A reassignment did not lower the measured makespan: no more reassignments. */
  PetscInt  numReassign; /**< Reassignments made. */
  PetscInt  numReverted; /**< Reassignments undone. */
} PetgemTasksBalance;

/**
 * @brief Reassigns the tasks after an evaluation, from the measured task times.
 *
 * The costs of tasks are the times of the evaluation just measured. A
 * reassignment of the previous evaluation is kept when the measured makespan
 * fell by at least PETGEM_TASKS_REBALANCE / 2; otherwise the previous owners
 * are restored and no further reassignment is made (the measured times then
 * depend on the team that runs a task). Without a pending check,
 * petgemTasksRebalance proposes the next reassignment.
 *
 * @param[in]     numTasks   Number of tasks.
 * @param[in,out] tasks      Tasks with the measured costs; owner may change.
 * @param[in]     numTeams  Number of teams.
 * @param[in,out] balance    State, zero-initialized before the first call; free with petgemTasksBalanceDestroy().
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode petgemTasksUpdate(PetscInt numTasks, PetgemTask tasks[], int numTeams, PetgemTasksBalance *balance);

/**
 * @brief Frees the state of the reassignments.
 *
 * @param[in,out] balance  State.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode petgemTasksBalanceDestroy(PetgemTasksBalance *balance);

#endif /* TASKS_H */
