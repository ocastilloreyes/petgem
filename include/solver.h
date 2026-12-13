/*
 * Filename: solver.h
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-02-03
 *
 * Description:
 * Linear solves of the Maxwell system: KSP setup, PCBDDC with the discrete
 * gradient, and the optional BDDC primal vertices.
 */

#ifndef SOLVER_H
#define SOLVER_H

#include <petsc.h>
#include <petscdmplex.h>

/**
 * @brief Convergence summary of a linear solve, for the run report.
 */
typedef struct {
  PetscInt           its;        /**< KSP iterations (last right-hand side). */
  KSPConvergedReason reason;     /**< KSP converged reason (last right-hand side). */
  char               solver[64]; /**< Solver name (getSolverName). */
  PetscInt           numRhs;     /**< Right-hand sides. */
  PetscLogDouble     tSetup;     /**< Wall time of KSPSetUp (s): factorization or preconditioner setup. */
  PetscLogDouble     tSolve;     /**< Wall time of KSPMatSolve (s). */
} SolveInfo;

/**
 * @brief Solves the linear system A·X = B using PETSc KSP.
 *
 * When A is a MATIS matrix and G is provided, the preconditioner is set to
 * PCBDDC and G is registered via PCBDDCSetDiscreteGradient at order = order to
 * capture the curl kernel for H(curl) problems. G is the high-order discrete
 * gradient G: Nedelec_order -> P_order H1 from assembleMaxwellOperator.
 *
 * @param[in]  dm    DMPlex mesh; its communicator drives the parallel solve.
 * @param[in]  A     System matrix (H(curl) FEM operator).
 * @param[in]  B     Right-hand side matrix, one column per source.
 * @param[in]  G     Discrete-gradient hint for PCBDDC; may be NULL when A is
 *                   not of type MATIS.
 * @param[in]  order  Nedelec basis order (registered with the gradient in PCBDDC).
 * @param[in]  primalVertices  Optional PCBDDC primal vertices (may be NULL).
 * @param[out] X     Solution matrix, created internally (caller destroys).
 * @param[out] info  Iterations, converged reason, solver name, right-hand
 *                   sides and the setup and solve times.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode solveMaxwellSystem(const DM dm, const Mat A, const Mat B, const Mat G, const PetscInt order, IS primalVertices, Mat *X,
                                  SolveInfo *info);

/**
 * @brief Returns the solver name of a configured KSP: "<ksp> + <pc>", with
 *        the factorization package in parentheses for LU/Cholesky
 *        (e.g. "preonly + lu (mumps)", "gmres + bddc").
 *
 * @param[in]  ksp   KSP after KSPSetFromOptions().
 * @param[out] name  Solver name.
 * @param[in]  len   Size of @p name.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode getSolverName(KSP ksp, char name[], size_t len);

/**
 * @brief Converged reason of a KSP; for KSP_DIVERGED_PC_FAILED also the PC
 *        failure and, with a MUMPS factorization, INFOG(1) and INFOG(2)
 *        (e.g. "DIVERGED_PC_FAILED, FACTOR_OUTMEMORY, MUMPS INFOG(1) = -9, INFOG(2) = 1234").
 *
 * @param[in]  ksp   KSP after a solve.
 * @param[out] text  Description.
 * @param[in]  len   Size of @p text.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode describeKspReason(KSP ksp, char text[], size_t len);

/**
 * @brief Configures `ksp`'s PC as PCBDDC with the discrete-gradient hint, if
 *        the operator is MATIS and a gradient was supplied.
 *
 * Used by the forward solver (solveMaxwellSystem) and the inverse solver
 * (createFrequencyKsp). When A is MATIS and G is non-NULL, sets PC to PCBDDC,
 * registers one local field spanning all local dofs and registers G via
 * PCBDDCSetDiscreteGradient(). Otherwise it is a no-op and the caller's PC
 * stays in place.
 *
 * @param[in,out] ksp             KSP whose preconditioner is configured.
 * @param[in]     A               System matrix (probed for MATIS).
 * @param[in]     G               Discrete gradient (may be NULL).
 * @param[in]     order           Nedelec basis order registered with the gradient.
 * @param[in]     primalVertices  Extra PCBDDC primal vertices in global numbering (may be NULL).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode setupBddcFromPetgemGradient(KSP ksp, Mat A, Mat G, PetscInt order, IS primalVertices);

/**
 * @brief Builds the optional PCBDDC primal vertices from the options database.
 *
 * Off unless -petgem_bddc_primal_sigma <S/m> is given: the dofs of the cells
 * above that conductivity become primal. -petgem_bddc_primal_check verifies
 * the selection against the diagonal of @p A.
 *
 * @param[in]  dm            DMPlex mesh carrying the H(curl) section.
 * @param[in]  A             System matrix.
 * @param[in]  conductivity  Per-cell conductivity Vec.
 * @param[out] primal        Primal vertices, or NULL when the option is off.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode setupPrimalVerticesFromOptions(const DM dm, const Mat A, const Vec conductivity, IS *primal);

#endif
