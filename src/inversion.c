/*
 * Filename: inversion.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-05-20
 *
 * Description:
 * Inversion core based on L-BFGS optimization (Nocedal 1980) with an
 * adjoint-state gradient and graph (Jacobi) gradient smoothing. The
 * right-hand sides and the data functional come from the InversionProblem
 * of each inverse kernel.
 */

/*
 * Notes:
 * Inversion parameterization: log(rho) = X0 + S^2 X, S the neighbor smoother (zero self-weight)
 * Objective: ||W(dObs - d)||^2 / Ndata + lambda*||X||^2/N, d the fitted data of the problem
 * Gradient:  adjoint method (forward + adjoint solve of every right-hand side per frequency),
 *            mapped to X by (S^2)^T
 */

/* PETSc libraries */
#include <petsc.h>
#include <petscdmplex.h>
#include <petscksp.h>

/* PETGEM functions */
#include "assembly.h"
#include "common.h"
#include "constants.h"
#include "fem.h"
#include "grid.h"
#include "inversion.h"
#include "inversion_internal.h"
#include "io.h"
#include "lbfgs.h"
#include "solver.h"

/**
 * @brief Adds the wall time elapsed since t0 to an accumulator.
 *
 * @param[in]     t0   Start time (PetscTime).
 * @param[in,out] acc  Accumulated time (s).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode addElapsed(PetscLogDouble t0, PetscLogDouble *acc) {
  PetscFunctionBeginUser;
  PetscLogDouble now;
  PetscCall(PetscTime(&now));
  *acc += now - t0;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Creates the KSP that serves both the forward and the adjoint solve.
 *
 * Defaults to FGMRES + PCBDDC with the discrete gradient G; the options
 * database can select a direct factorization when A is AIJ.
 *
 * @param[in]  order  Basis order.
 * @param[in]  A      Operator (MATIS for PCBDDC, AIJ for a direct solve).
 * @param[in]  G      Discrete gradient for PCBDDC.
 * @param[out] ksp    KSP bound to A.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode createFrequencyKsp(PetscInt order, Mat A, Mat G, KSP *ksp) {
  PetscFunctionBeginUser;
  PetscCall(KSPCreate(PetscObjectComm((PetscObject)A), ksp));
  PetscCall(KSPSetOperators(*ksp, A, A));
  PetscCall(KSPSetType(*ksp, KSPFGMRES));
  PetscCall(setupBddcFromPetgemGradient(*ksp, A, G, order, NULL));
  PetscCall(KSPSetFromOptions(*ksp));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Allocates the iterate-independent workspace of the inversion.
 *
 * Quadrature and elemental buffers, the solution blocks (one column per
 * right-hand side), the fields at the receivers needed by the data
 * functional, K and G (assembled once; K is the fused operator with
 * constFactor = 0), the Ms pattern, the right-hand sides of every frequency
 * (problem->rhs.setup), and the operator and KSP shared by the frequencies.
 *
 * @param[in,out] ctx  Inversion context.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode setupInversionWorkspace(InversionContext *ctx) {
  PetscFunctionBeginUser;
  const InversionProblem *problem = ctx->problem;
  const PetscInt          numDof  = ctx->grid.fem.numDofInCell;
  char                    matType[PETSC_MAX_PATH_LEN];
  PetscBool               matTypeSet;
  Vec                     b;

  ctx->numColumns = problem->rhs.numColumns;
  PetscCheck(ctx->numColumns >= 1 && ctx->numColumns <= IM_MAX_RHS_COLUMNS, PetscObjectComm((PetscObject)ctx->dm), PETSC_ERR_ARG_OUTOFRANGE,
             "Inversion problem with %" PetscInt_FMT " right-hand sides per frequency (1..%d)", ctx->numColumns, IM_MAX_RHS_COLUMNS);
  PetscCall(createQuadrature3D(ctx->grid.fem.order, &ctx->quad3d));
  PetscCall(createDenseRows(numDof, numDof, &ctx->Me));
  PetscCall(createDenseRows(numDof, numDof, &ctx->Ke));

  PetscCall(createRhsVector(ctx->dm, &b));
  PetscCall(createRhsMatrix(b, ctx->numColumns, &ctx->X));
  PetscCall(createRhsMatrix(b, ctx->numColumns, &ctx->NB));
  PetscCall(createRhsMatrix(b, ctx->numColumns, &ctx->NX));
  PetscCall(VecDestroy(&b));
  PetscCall(VecCreateMPI(PetscObjectComm((PetscObject)ctx->dm), PETSC_DECIDE, ctx->Q->numReceivers, &ctx->dPre));
  for (PetscInt col = 0; col < ctx->numColumns; col++)
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++) {
      if (!problem->data.fields[fld]) continue;
      PetscCall(VecDuplicate(ctx->dPre, &ctx->recv[col][fld]));
      PetscCall(VecDuplicate(ctx->dPre, &ctx->adjSrc[col][fld]));
    }

  /* MATIS (PCBDDC) unless the parameter file chose another operator type */
  PetscCall(PetscOptionsGetString(NULL, NULL, "-dm_mat_type", matType, sizeof(matType), &matTypeSet));
  if (!matTypeSet) PetscCall(DMSetMatType(ctx->dm, MATIS));
  PetscCall(assembleMaxwellOperator(ctx->dm, &ctx->grid, ctx->conductivity, 0.0, &ctx->K, NULL, &ctx->G));
  PetscCall(MatDuplicate(ctx->K, MAT_DO_NOT_COPY_VALUES, &ctx->Ms));

  ctx->numFreqs = ctx->imParams->numFreqs;
  PetscCall(PetscMalloc1(ctx->numFreqs, &ctx->iwmu));
  PetscCall(PetscCalloc1(ctx->numFreqs, &ctx->B));
  for (PetscInt k = 0; k < ctx->numFreqs; k++) ctx->iwmu[k] = iOmegaMu(problem->frequencies[k]);
  PetscCall(problem->rhs.setup(problem->rhs.ctx, ctx));
  PetscCall(MatDuplicate(ctx->K, MAT_DO_NOT_COPY_VALUES, &ctx->A));
  PetscCall(createFrequencyKsp(ctx->grid.fem.order, ctx->A, ctx->G, &ctx->ksp));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Destroys the operators, solvers and per-frequency right-hand sides
 *        of the inversion context.
 *
 * @param[in,out] ctx  Inversion context.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode destroyInversionWorkspace(InversionContext *ctx) {
  PetscFunctionBeginUser;
  PetscCall(destroyQuadrature3D(&ctx->quad3d));
  PetscCall(destroyDenseRows(&ctx->Me));
  PetscCall(destroyDenseRows(&ctx->Ke));
  PetscCall(MatDestroy(&ctx->X));
  PetscCall(MatDestroy(&ctx->NB));
  PetscCall(MatDestroy(&ctx->NX));
  PetscCall(VecDestroy(&ctx->dPre));
  for (PetscInt col = 0; col < IM_MAX_RHS_COLUMNS; col++)
    for (PetscInt f = 0; f < NUM_RECEIVER_FIELDS; f++) {
      PetscCall(VecDestroy(&ctx->recv[col][f]));
      PetscCall(VecDestroy(&ctx->adjSrc[col][f]));
    }
  for (PetscInt k = 0; k < ctx->numFreqs; k++) PetscCall(MatDestroy(&ctx->B[k]));
  PetscCall(PetscFree(ctx->B));
  PetscCall(PetscFree(ctx->iwmu));
  PetscCall(MatDestroy(&ctx->A));
  PetscCall(KSPDestroy(&ctx->ksp));
  ctx->numFreqs = 0;
  PetscCall(MatDestroy(&ctx->K));
  PetscCall(MatDestroy(&ctx->Ms));
  PetscCall(MatDestroy(&ctx->G));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Solves a block of right-hand sides and records its time, iterations
 *        and failure reason.
 *
 * @param[in,out] c    Inversion context.
 * @param[in]     ksp  Solver.
 * @param[in]     rhs  Right-hand sides, one per column.
 * @param[out]    sol  Solutions.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode solve(InversionContext *c, KSP ksp, Mat rhs, Mat sol) {
  PetscFunctionBeginUser;
  PetscLogDouble     t0;
  PetscInt           its;
  KSPConvergedReason reason;

  PetscCall(PetscTime(&t0));
  PetscCall(KSPMatSolve(ksp, rhs, sol));
  PetscCall(addElapsed(t0, &c->tSolver));
  PetscCall(KSPGetIterationNumber(ksp, &its));
  PetscCall(KSPGetConvergedReason(ksp, &reason));
  c->numSolves += c->numColumns;
  if (reason < 0 && c->failReason == 0) c->failReason = reason;
  c->kspItsMinRow = PetscMin(c->kspItsMinRow, its);
  c->kspItsMaxRow = PetscMax(c->kspItsMaxRow, its);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adds the adjoint gradient of one frequency to c->DfDm.
 *
 * Per cell: DfDm[e] += Re( sum_p sum_j (sum_k -2 iwmu Me[j][k] x_p,e[k]) nx_p,e[j] ),
 * with Me the unit-conductivity mass matrix and p the right-hand side.
 *
 * @param[in,out] c        Inversion context.
 * @param[in]     xLocal   Forward solution of each right-hand side (local).
 * @param[in]     nxLocal  Adjoint solution of each right-hand side (local).
 * @param[in]     iwmu     i omega mu.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode accumulateGradient(InversionContext *c, Vec xLocal[], Vec nxLocal[], PetscScalar iwmu) {
  PetscFunctionBeginUser;
  const PetscInt n = c->grid.fem.numDofInCell;
  PetscSection   section;

  PetscCall(DMGetLocalSection(c->dm, &section));
  for (PetscInt i = c->grid.cellStart; i < c->grid.cellEnd; i++) {
    Cell        cell;
    PetscScalar contrib = 0.0, grad;

    PetscCall(extractCellCoordinates(c->dm, i, &cell));
    cell.conductivity[0] = cell.conductivity[1] = cell.conductivity[2] = 1.0;
    PetscCall(computeElementalMatrices(&c->grid.fem, &cell, &c->quad3d, c->Me, c->Ke));

    for (PetscInt p = 0; p < c->numColumns; p++) {
      PetscInt     closureSize = n;
      PetscScalar *x_e = NULL, *nx_e = NULL;

      PetscCall(DMPlexVecGetClosure(c->dm, section, xLocal[p], i, &closureSize, &x_e));
      PetscCall(DMPlexVecGetClosure(c->dm, section, nxLocal[p], i, &closureSize, &nx_e));
      for (PetscInt j = 0; j < n; j++) {
        PetscScalar iGj = 0.0;
        for (PetscInt k = 0; k < n; k++) iGj += (-2.0 * iwmu * c->Me[j][k]) * x_e[k];
        contrib += iGj * nx_e[j];
      }
      PetscCall(DMPlexVecRestoreClosure(c->dm, section, xLocal[p], i, &closureSize, &x_e));
      PetscCall(DMPlexVecRestoreClosure(c->dm, section, nxLocal[p], i, &closureSize, &nx_e));
    }

    grad = PetscRealPart(contrib);
    PetscCall(DMPlexVecSetClosure(c->dmInversion, NULL, c->DfDm, i, &grad, ADD_VALUES));
  }
  PetscCall(VecAssemblyBegin(c->DfDm));
  PetscCall(VecAssemblyEnd(c->DfDm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Fields at the receivers for the solutions c->X of one frequency.
 *
 * H is divided by i omega mu. The provider adds its primary fields, if any.
 *
 * @param[in,out] c  Inversion context; recv is set here.
 * @param[in]     k  Frequency index.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode interpolateFields(InversionContext *c, PetscInt k) {
  PetscFunctionBeginUser;
  const InversionRhsProvider *rhs = &c->problem->rhs;

  for (PetscInt col = 0; col < c->numColumns; col++) {
    Vec x;
    PetscCall(MatDenseGetColumnVecRead(c->X, col, &x));
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++) {
      if (!c->recv[col][fld]) continue;
      PetscCall(MatMult(c->Q->mat[fld], x, c->recv[col][fld]));
      if (fld >= RECV_HX) PetscCall(VecScale(c->recv[col][fld], 1.0 / c->iwmu[k]));
    }
    PetscCall(MatDenseRestoreColumnVecRead(c->X, col, &x));
  }
  if (rhs->addReceiverPrimary) PetscCall(rhs->addReceiverPrimary(rhs->ctx, c, k));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Forms A_f = K - i omega mu Ms of one frequency.
 *
 * @param[in,out] c  Inversion context; A is set here.
 * @param[in]     k  Frequency index.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode formFrequencyOperator(InversionContext *c, PetscInt k) {
  PetscFunctionBeginUser;
  PetscCall(MatCopy(c->K, c->A, SAME_NONZERO_PATTERN));
  PetscCall(MatAXPY(c->A, -c->iwmu[k], c->Ms, SAME_NONZERO_PATTERN));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Misfit and gradient contribution of one frequency.
 *
 * Forms A_f = K - i omega mu Ms, solves the forward problems of every
 * right-hand side, forms the adjoint right-hand sides Q^T adjSrc column by
 * column, solves the adjoint problems and adds the gradient contribution of
 * the solutions (plus the provider's primary field) to c->DfDm.
 *
 * @param[in,out] c       Inversion context.
 * @param[in]     k       Frequency index.
 * @param[out]    misfit  Misfit of the frequency.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode evaluateFrequency(InversionContext *c, PetscInt k, PetscReal *misfit) {
  PetscFunctionBeginUser;
  const InversionProblem *problem = c->problem;
  PetscLogDouble          t0;
  Vec                     xLocal[IM_MAX_RHS_COLUMNS], nxLocal[IM_MAX_RHS_COLUMNS];

  PetscCall(PetscTime(&t0));
  PetscCall(formFrequencyOperator(c, k));
  PetscCall(addElapsed(t0, &c->tAssembly));

  PetscCall(solve(c, c->ksp, c->B[k], c->X));
  PetscCall(interpolateFields(c, k));
  for (PetscInt col = 0; col < c->numColumns; col++)
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++)
      if (c->adjSrc[col][fld]) PetscCall(VecZeroEntries(c->adjSrc[col][fld]));
  PetscCall(problem->data.misfit(problem->data.ctx, c, k, PETSC_TRUE, misfit));
  for (PetscInt col = 0; col < c->numColumns; col++) {
    PetscBool first = PETSC_TRUE;
    Vec       nB;

    PetscCall(MatDenseGetColumnVecWrite(c->NB, col, &nB));
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++) {
      if (!c->adjSrc[col][fld]) continue;
      if (first)
        PetscCall(MatMultTranspose(c->Q->mat[fld], c->adjSrc[col][fld], nB));
      else
        PetscCall(MatMultTransposeAdd(c->Q->mat[fld], c->adjSrc[col][fld], nB, nB));
      first = PETSC_FALSE;
    }
    PetscCall(MatDenseRestoreColumnVecWrite(c->NB, col, &nB));
  }
  PetscCall(solve(c, c->ksp, c->NB, c->NX));

  /* Constrained DOFs: 0 for x and nx, the provider's primary field for x + E_p,h */
  for (PetscInt col = 0; col < c->numColumns; col++) {
    Vec x, nx;

    PetscCall(DMGetLocalVector(c->dm, &xLocal[col]));
    PetscCall(DMGetLocalVector(c->dm, &nxLocal[col]));
    PetscCall(VecZeroEntries(xLocal[col]));
    PetscCall(VecZeroEntries(nxLocal[col]));
    PetscCall(MatDenseGetColumnVecRead(c->X, col, &x));
    PetscCall(MatDenseGetColumnVecRead(c->NX, col, &nx));
    PetscCall(DMGlobalToLocal(c->dm, x, INSERT_VALUES, xLocal[col]));
    PetscCall(DMGlobalToLocal(c->dm, nx, INSERT_VALUES, nxLocal[col]));
    PetscCall(MatDenseRestoreColumnVecRead(c->NX, col, &nx));
    PetscCall(MatDenseRestoreColumnVecRead(c->X, col, &x));
    if (problem->rhs.addPrimaryField) PetscCall(problem->rhs.addPrimaryField(problem->rhs.ctx, c, k, col, xLocal[col]));
  }
  PetscCall(accumulateGradient(c, xLocal, nxLocal, c->iwmu[k]));
  for (PetscInt col = 0; col < c->numColumns; col++) {
    PetscCall(DMRestoreLocalVector(c->dm, &xLocal[col]));
    PetscCall(DMRestoreLocalVector(c->dm, &nxLocal[col]));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Refills the operator data of the current conductivity.
 *
 * Ms and, when the provider has a refill, the right-hand side of every
 * frequency.
 *
 * @param[in,out] c  Inversion context.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode refillOperatorData(InversionContext *c) {
  PetscFunctionBeginUser;
  const InversionRhsProvider *rhs = &c->problem->rhs;

  PetscCall(refillMassMatrix(c->dm, &c->grid, c->conductivity, &c->quad3d, c->Me, c->Ke, c->Ms));
  if (rhs->refill) PetscCall(rhs->refill(rhs->ctx, c));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Data misfit of the current conductivity and its derivative, summed
 *        over frequencies.
 *
 * @param[in,out] c       Inversion context; DfDm is set here.
 * @param[out]    misfit  Data misfit.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode evaluateMisfit(InversionContext *c, PetscReal *misfit) {
  PetscFunctionBeginUser;
  PetscLogDouble t0;

  PetscCall(PetscTime(&t0));
  PetscCall(refillOperatorData(c));
  PetscCall(addElapsed(t0, &c->tAssembly));

  *misfit = 0.0;
  PetscCall(VecZeroEntries(c->DfDm));
  for (PetscInt k = 0; k < c->numFreqs; k++) {
    PetscReal m = 0.0;
    PetscCall(evaluateFrequency(c, k, &m));
    *misfit += m;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Chain rule d/dlog(rho) = -sigma d/dsigma on a per-cell local vector.
 *
 * Uses sigma_x (component 0) of c->conductivity.
 *
 * @param[in]     c  Inversion context.
 * @param[in,out] v  Derivative with respect to sigma on input, with respect
 *                   to log(rho) on output.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode applyLogRhoChainRule(const InversionContext *c, Vec v) {
  PetscFunctionBeginUser;
  PetscSection       sec;
  PetscScalar       *df;
  const PetscScalar *sigma;

  PetscCall(DMGetLocalSection(c->dmConductivity, &sec));
  PetscCall(VecGetArray(v, &df));
  PetscCall(VecGetArrayRead(c->conductivity, &sigma));
  for (PetscInt i = c->grid.cellStart; i < c->grid.cellEnd; i++) {
    PetscInt off;
    PetscCall(PetscSectionGetOffset(sec, i, &off));
    df[i - c->grid.cellStart] *= -sigma[off];
  }
  PetscCall(VecRestoreArrayRead(c->conductivity, &sigma));
  PetscCall(VecRestoreArray(v, &df));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Gradient of the objective with respect to log(rho).
 *
 * G = mask(scatter((S^2)^T mask(-sigma DfDm) / numData) + 2 lambda / N X).
 *
 * @param[in,out] c         Inversion context.
 * @param[in]     X         Model, log(rho) per cell.
 * @param[in]     numData   Number of data.
 * @param[in]     numCells  Global number of cells (N).
 * @param[out]    G         Gradient.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode assembleGradient(InversionContext *c, Vec X, PetscInt numData, PetscInt numCells, Vec G) {
  PetscFunctionBeginUser;
  PetscCall(applyLogRhoChainRule(c, c->DfDm));
  PetscCall(VecPointwiseMult(c->DfDm, c->DfDm, c->notFixedMaskLocal));
  PetscCall(applyGraphSmoothingTranspose(c->graph, c->DfDm));
  PetscCall(VecScale(c->DfDm, 1.0 / (PetscReal)numData));
  PetscCall(VecZeroEntries(G));
  PetscCall(DMLocalToGlobal(c->dmInversion, c->DfDm, ADD_VALUES, G));
  PetscCall(VecAXPY(G, 2.0 * c->imParams->lambda / (PetscReal)numCells, X));
  PetscCall(VecPointwiseMult(G, G, c->notFixedMaskGlobal));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Objective, gradient and data RMS at X (LbfgsProblem.objgrad).
 *
 * F = sum_f |W (dObs - d)|^2 / Ndata + lambda ||X||^2 / N, with
 * Ndata = 2 x the observed values that are not missing (real and imaginary parts).
 *
 * @param[in]  ctx   InversionContext.
 * @param[in]  X     Log-perturbation iterate.
 * @param[out] F     Objective.
 * @param[out] G     Gradient.
 * @param[out] rms   Data RMS.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode inversionObjGrad(void *ctx, Vec X, PetscReal *F, Vec G, PetscReal *rms) {
  PetscFunctionBeginUser;
  InversionContext *c       = (InversionContext *)ctx;
  const PetscInt    numData = c->numData;
  PetscReal         misfit, regTerm;
  PetscScalar       xDot;
  PetscInt          numCells;

  c->numEvals++;

  PetscCall(applyLogToSigma(c->dmInversion, c->dmConductivity, X, c->X0, c->conductivity, &c->grid, c->graph));
  PetscCall(evaluateMisfit(c, &misfit));

  PetscCall(VecDot(X, X, &xDot));
  PetscCall(VecGetSize(X, &numCells));
  regTerm = c->imParams->lambda * PetscRealPart(xDot) / (PetscReal)numCells;
  *F      = misfit / (PetscReal)numData + regTerm;
  *rms    = PetscSqrtReal(misfit / (PetscReal)numData);
  PetscCall(assembleGradient(c, X, numData, numCells, G));

  c->allRms[c->numEvals - 1] = *rms;
  c->lastRms                 = *rms;
  c->lastRegTerm             = regTerm;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief L-BFGS monitor: VTU snapshot on accepted steps and one table row.
 *
 * Columns: iteration, evaluations, RMS, the Tikhonov term, ||g||, ||g||/max(1,||X||),
 * the accepted step, the min-max KSP iterations and the wall time since the
 * previous row.
 *
 * @param[in] ctx        InversionContext.
 * @param[in] iter       Iteration (0 = initial model).
 * @param[in] gnorm      ||g||.
 * @param[in] gradRatio  ||g|| / max(1, ||X||).
 * @param[in] step       Accepted step length (unused on row 0).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode inversionMonitor(void *ctx, PetscInt iter, PetscReal gnorm, PetscReal gradRatio, PetscReal step) {
  PetscFunctionBeginUser;
  InversionContext *c        = (InversionContext *)ctx;
  MPI_Comm          comm     = PetscObjectComm((PetscObject)c->dm);
  const PetscInt    interval = c->imParams->snapshotInterval;
  PetscLogDouble    now;
  char              its[32], stp[16];

  if (iter == 0) {
    PetscCall(PetscPrintf(comm, "   %4s %5s %9s %12s %10s %10s %8s %9s %8s\n", "Iter", "Evals", "RMS", "λΦm", "|g|", "|g|/|x|", "Step",
                          "KSP its", "t (s)"));
  } else {
    c->acceptedIter++;
    if (interval > 0 && c->acceptedIter % interval == 0) {
      PetscLogDouble t0;
      PetscCall(PetscTime(&t0));
      PetscCall(writeInversionSnapshotVtu(c, c->acceptedIter));
      PetscCall(addElapsed(t0, &c->tOutput));
      c->numSnapshots++;
    }
  }

  if (c->kspItsMaxRow == 0 && c->kspItsMinRow == PETSC_INT_MAX) {
    PetscCall(PetscStrncpy(its, "-", sizeof(its)));
  } else if (c->kspItsMinRow == c->kspItsMaxRow) {
    PetscCall(PetscSNPrintf(its, sizeof(its), "%" PetscInt_FMT, c->kspItsMaxRow));
  } else {
    PetscCall(PetscSNPrintf(its, sizeof(its), "%" PetscInt_FMT "-%" PetscInt_FMT, c->kspItsMinRow, c->kspItsMaxRow));
  }
  if (iter == 0)
    PetscCall(PetscStrncpy(stp, "-", sizeof(stp)));
  else
    snprintf(stp, sizeof(stp), "%.3g", (double)step);

  c->gradNorms[iter] = gnorm;
  PetscCall(PetscTime(&now));
  PetscCall(PetscPrintf(comm, "   %4" PetscInt_FMT " %5" PetscInt_FMT " %9.4f %10.3e %10.3e %10.3e %8s %9s %8.1f\n", iter, c->numEvals,
                        (double)c->lastRms, (double)c->lastRegTerm, (double)gnorm, (double)gradRatio, stp, its, (double)(now - c->tRow)));
  c->kspItsMinRow = PETSC_INT_MAX;
  c->kspItsMaxRow = 0;
  c->tRow         = now;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Fitted components at the receivers for the current conductivity, one forward solve of every right-hand side per frequency.
 *
 * @param[in,out] c     Inversion context (conductivity holds the model).
 * @param[out]    dPre  Predicted data, component-major numComponents x numFreqs x numReceivers, on rank 0 (NULL elsewhere; caller frees).
 * @param[out]    rms   Data RMS of dPre against the observed data.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode predictData(InversionContext *c, PetscScalar **dPre, PetscReal *rms) {
  PetscFunctionBeginUser;
  const InversionDataFunctional *data          = &c->problem->data;
  const PetscInt                 numReceivers  = c->Q->numReceivers;
  const PetscInt                 numComponents = data->numComponents;
  PetscReal                      misfit        = 0.0;
  PetscMPIInt                    rank;
  VecScatter                     toZero;
  Vec                            preAll;
  KSPConvergedReason             reason;

  PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)c->dm), &rank));
  *dPre = NULL;
  if (rank == 0) PetscCall(PetscCalloc1(numComponents * c->numFreqs * numReceivers, dPre));
  PetscCall(refillOperatorData(c));
  PetscCall(VecScatterCreateToZero(c->dPre, &toZero, &preAll));
  for (PetscInt k = 0; k < c->numFreqs; k++) {
    PetscReal m;

    PetscCall(formFrequencyOperator(c, k));
    PetscCall(KSPMatSolve(c->ksp, c->B[k], c->X));
    PetscCall(KSPGetConvergedReason(c->ksp, &reason));
    if (reason < 0 && c->failReason == 0) c->failReason = reason;
    PetscCall(interpolateFields(c, k));
    PetscCall(data->misfit(data->ctx, c, k, PETSC_FALSE, &m));
    misfit += m;
    for (PetscInt i = 0; i < numComponents; i++) {
      PetscCall(data->predicted(data->ctx, c, k, i));
      PetscCall(VecScatterBegin(toZero, c->dPre, preAll, INSERT_VALUES, SCATTER_FORWARD));
      PetscCall(VecScatterEnd(toZero, c->dPre, preAll, INSERT_VALUES, SCATTER_FORWARD));
      if (rank == 0) {
        const PetscScalar *p;
        PetscCall(VecGetArrayRead(preAll, &p));
        PetscCall(PetscArraycpy(&(*dPre)[(i * c->numFreqs + k) * numReceivers], p, numReceivers));
        PetscCall(VecRestoreArrayRead(preAll, &p));
      }
    }
  }
  PetscCall(VecScatterDestroy(&toZero));
  PetscCall(VecDestroy(&preAll));
  *rms = PetscSqrtReal(misfit / (PetscReal)c->numData);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Perturbs the conductivity along a direction in log(rho).
 *
 * Multiplies the three conductivity components of every local cell of sigma0 by
 * exp(-eps dir), that is log(rho) += eps dir.
 *
 * @param[in,out] c         Inversion context; conductivity is set here.
 * @param[in]     sigma0    Unperturbed conductivity.
 * @param[in]     dirLocal  Direction, local Vec of the inversion DM.
 * @param[in]     eps       Step.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode perturbConductivity(InversionContext *c, Vec sigma0, Vec dirLocal, PetscReal eps) {
  PetscFunctionBeginUser;
  PetscSection       sec;
  const PetscScalar *s0, *dir;
  PetscScalar       *s;

  PetscCall(DMGetLocalSection(c->dmConductivity, &sec));
  PetscCall(VecGetArrayRead(sigma0, &s0));
  PetscCall(VecGetArrayRead(dirLocal, &dir));
  PetscCall(VecGetArray(c->conductivity, &s));
  for (PetscInt i = c->grid.cellStart; i < c->grid.cellEnd; i++) {
    const PetscReal factor = PetscExpReal(-eps * PetscRealPart(dir[i - c->grid.cellStart]));
    PetscInt        off;
    PetscCall(PetscSectionGetOffset(sec, i, &off));
    for (PetscInt j = 0; j < 3; j++) s[off + j] = s0[off + j] * factor;
  }
  PetscCall(VecRestoreArray(c->conductivity, &s));
  PetscCall(VecRestoreArrayRead(dirLocal, &dir));
  PetscCall(VecRestoreArrayRead(sigma0, &s0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints one row of a gradient check table.
 *
 * @param[in] comm  Communicator.
 * @param[in] eps   Step size.
 * @param[in] fd    Central difference.
 * @param[in] ref   Gradient along the direction.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode logGradientCheckRow(MPI_Comm comm, PetscReal eps, PetscReal fd, PetscReal ref) {
  PetscFunctionBeginUser;
  PetscCall(PetscPrintf(comm, "   %10.1e %16.8e %16.8e %12.3e\n", (double)eps, (double)fd, (double)ref,
                        (double)(PetscAbsReal(fd - ref) / PetscMax(PetscAbsReal(ref), PETSC_SMALL))));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Compares the adjoint derivative of the data misfit with central differences.
 *
 * The direction perturbs log(rho) of the cells that are not fixed by a smooth
 * function of the centroid. The model smoothing is not applied. A second
 * table compares the gradient that L-BFGS receives, with respect to X at
 * X = dir/2, with central differences of the objective along the same
 * direction; it includes the model smoother and the regularization.
 *
 * @param[in,out] c  Inversion context (conductivity holds the starting model, restored on exit).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode runGradientCheck(InversionContext *c) {
  PetscFunctionBeginUser;
  const PetscReal   *eps  = c->imParams->checkSteps;
  const PetscInt     n    = c->imParams->numCheckSteps;
  MPI_Comm           comm = PetscObjectComm((PetscObject)c->dm);
  PetscReal          fd[IM_MAX_GRADIENT_CHECK_STEPS], adj[IM_MAX_GRADIENT_CHECK_STEPS], m0, mPlus, mMinus;
  PetscReal          fdObj[IM_MAX_GRADIENT_CHECK_STEPS], gradObj[IM_MAX_GRADIENT_CHECK_STEPS], f0, fPlus, fMinus, rms;
  PetscScalar        dot, *dir;
  const PetscScalar *mask;
  Vec                sigma0, dirLocal, dirGlobal, gLocal, gGlobal, xBase, xTrial, gTrial;

  PetscCall(VecDuplicate(c->conductivity, &sigma0));
  PetscCall(VecCopy(c->conductivity, sigma0));
  PetscCall(DMCreateLocalVector(c->dmInversion, &dirLocal));
  PetscCall(DMCreateGlobalVector(c->dmInversion, &dirGlobal));
  PetscCall(VecDuplicate(dirLocal, &gLocal));
  PetscCall(VecDuplicate(dirGlobal, &gGlobal));

  /* dir = mask (1 + sin(x/L + 2y/L + 3z/L)) / 2, L the 1 km scale */
  PetscCall(VecGetArray(dirLocal, &dir));
  PetscCall(VecGetArrayRead(c->notFixedMaskLocal, &mask));
  for (PetscInt i = c->grid.cellStart; i < c->grid.cellEnd; i++) {
    const PetscInt   li = i - c->grid.cellStart;
    const PetscReal *x;
    Cell             cell;
    PetscCall(extractCellCoordinates(c->dm, i, &cell));
    PetscCall(computeCellCentroid(&cell));
    x       = cell.centroid;
    dir[li] = PetscRealPart(mask[li]) * 0.5 * (1.0 + PetscSinReal((x[0] + 2.0 * x[1] + 3.0 * x[2]) / 1000.0));
  }
  PetscCall(VecRestoreArrayRead(c->notFixedMaskLocal, &mask));
  PetscCall(VecRestoreArray(dirLocal, &dir));
  PetscCall(VecZeroEntries(dirGlobal));
  PetscCall(DMLocalToGlobal(c->dmInversion, dirLocal, INSERT_VALUES, dirGlobal));

  /* Adjoint: d misfit / d log(rho) = -sigma d misfit / d sigma */
  PetscCall(evaluateMisfit(c, &m0));
  PetscCall(VecCopy(c->DfDm, gLocal));
  PetscCall(applyLogRhoChainRule(c, gLocal));
  PetscCall(VecZeroEntries(gGlobal));
  PetscCall(DMLocalToGlobal(c->dmInversion, gLocal, ADD_VALUES, gGlobal));
  PetscCall(VecDot(gGlobal, dirGlobal, &dot));

  PetscCall(logSection(comm, "Gradient check"));
  PetscCall(logKvStr(comm, "Data misfit", formatReal(m0)));
  PetscCall(PetscPrintf(comm, "   %10s %16s %16s %12s\n", "eps", "central diff.", "adjoint", "rel. error"));
  for (PetscInt j = 0; j < n; j++) {
    PetscCall(perturbConductivity(c, sigma0, dirLocal, eps[j]));
    PetscCall(evaluateMisfit(c, &mPlus));
    PetscCall(perturbConductivity(c, sigma0, dirLocal, -eps[j]));
    PetscCall(evaluateMisfit(c, &mMinus));
    fd[j]  = (mPlus - mMinus) / (2.0 * eps[j]);
    adj[j] = PetscRealPart(dot);
    PetscCall(logGradientCheckRow(comm, eps[j], fd[j], adj[j]));
  }

  /* Objective with respect to X, at X = dir / 2 */
  PetscCall(VecDuplicate(dirGlobal, &xBase));
  PetscCall(VecDuplicate(dirGlobal, &xTrial));
  PetscCall(VecDuplicate(dirGlobal, &gTrial));
  PetscCall(VecCopy(dirGlobal, xBase));
  PetscCall(VecScale(xBase, 0.5));
  PetscCall(inversionObjGrad(c, xBase, &f0, gGlobal, &rms));
  PetscCall(VecDot(gGlobal, dirGlobal, &dot));
  PetscCall(logSection(comm, "Objective gradient check"));
  PetscCall(logKvStr(comm, "Objective at dir/2", formatReal(f0)));
  PetscCall(PetscPrintf(comm, "   %10s %16s %16s %12s\n", "eps", "central diff.", "gradient", "rel. error"));
  for (PetscInt j = 0; j < n; j++) {
    PetscCall(VecWAXPY(xTrial, eps[j], dirGlobal, xBase));
    PetscCall(inversionObjGrad(c, xTrial, &fPlus, gTrial, &rms));
    PetscCall(VecWAXPY(xTrial, -eps[j], dirGlobal, xBase));
    PetscCall(inversionObjGrad(c, xTrial, &fMinus, gTrial, &rms));
    fdObj[j]   = (fPlus - fMinus) / (2.0 * eps[j]);
    gradObj[j] = PetscRealPart(dot);
    PetscCall(logGradientCheckRow(comm, eps[j], fdObj[j], gradObj[j]));
  }
  PetscCall(VecCopy(sigma0, c->conductivity));
  PetscCall(writeGradientCheck(c->imParams, c->problem, comm, eps, fd, adj, fdObj, gradObj, n));

  PetscCall(VecDestroy(&sigma0));
  PetscCall(VecDestroy(&dirLocal));
  PetscCall(VecDestroy(&dirGlobal));
  PetscCall(VecDestroy(&gLocal));
  PetscCall(VecDestroy(&gGlobal));
  PetscCall(VecDestroy(&xBase));
  PetscCall(VecDestroy(&xTrial));
  PetscCall(VecDestroy(&gTrial));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Initial model X0 = log(1 / sigma_x) per cell.
 *
 * @param[in]  dmInversion     DM of the inversion model (one value per cell).
 * @param[in]  dmConductivity  DM carrying the conductivity field.
 * @param[in]  conductivity    Per-cell conductivity.
 * @param[in]  grid            Grid (local cell range).
 * @param[out] X0              Initial model.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode initialLogResistivity(DM dmInversion, DM dmConductivity, Vec conductivity, const Grid *grid, Vec X0) {
  PetscFunctionBeginUser;
  PetscSection       sec;
  const PetscScalar *sigma;
  PetscScalar       *x0;
  Vec                local;

  PetscCall(DMCreateLocalVector(dmInversion, &local));
  PetscCall(DMGetLocalSection(dmConductivity, &sec));
  PetscCall(VecGetArrayRead(conductivity, &sigma));
  PetscCall(VecGetArray(local, &x0));
  for (PetscInt i = grid->cellStart; i < grid->cellEnd; i++) {
    PetscInt off;
    PetscCall(PetscSectionGetOffset(sec, i, &off));
    x0[i - grid->cellStart] = PetscLogReal(1.0 / PetscRealPart(sigma[off]));
  }
  PetscCall(VecRestoreArray(local, &x0));
  PetscCall(VecRestoreArrayRead(conductivity, &sigma));
  PetscCall(DMLocalToGlobal(dmInversion, local, INSERT_VALUES, X0));
  PetscCall(VecDestroy(&local));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "Assembly" section of the run report and records the solver
 *        name.
 *
 * @param[in]     ctx    Inversion context.
 * @param[in,out] stats  Inversion statistics; solver is set here.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode logInversionAssembly(const InversionContext *ctx, InversionStats *stats) {
  PetscFunctionBeginUser;
  MPI_Comm comm = PetscObjectComm((PetscObject)ctx->dm);
  MatType  mtype;
  PetscCall(MatGetType(ctx->A, &mtype));
  PetscCall(getSolverName(ctx->ksp, stats->solver, sizeof(stats->solver)));
  PetscCall(logSection(comm, "Assembly"));
  PetscCall(logKvStr(comm, "Matrix type", mtype));
  PetscCall(logKvInt(comm, "Right-hand sides", ctx->numFreqs * ctx->numColumns));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Runs L-BFGS from X and writes the results.
 *
 * After the optimization, sets the model of the last accepted X, predicts its
 * data and writes the HDF5 results.
 *
 * @param[in,out] c      Inversion context.
 * @param[in,out] X      Initial model; the last accepted model on return.
 * @param[in]     t0     Start time of the inversion (PetscTime).
 * @param[in,out] stats  Inversion statistics.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode runLbfgs(InversionContext *c, Vec X, PetscLogDouble t0, InversionStats *stats) {
  PetscFunctionBeginUser;
  const ImParams *imParams = c->imParams;
  MPI_Comm        comm     = PetscObjectComm((PetscObject)c->dm);
  PetscLogDouble  t1, t2, t3;
  PetscReal       rmsPre = 0.0;
  PetscScalar    *dPre;
  LbfgsResult     result;

  {
    const LbfgsProblem problem = {inversionObjGrad, inversionMonitor, c};
    const LbfgsOptions opts    = {imParams->lbfgsMemory, imParams->maxIter,   imParams->gtol,
                                  imParams->rmsTol,      imParams->rmsRelTol, imParams->rmsStallWindow};
    PetscCall(logSection(comm, "L-BFGS optimization"));
    PetscCall(PetscTime(&t1));
    c->tRow = t1;
    PetscCall(lbfgsOptimize(&problem, &opts, X, &result));
    PetscCall(PetscTime(&t2));
  }
  const PetscLogDouble tOutputLoop = c->tOutput;

  /* Model of the last accepted X (a failed line search leaves the rejected trial in conductivity) */
  PetscCall(applyLogToSigma(c->dmInversion, c->dmConductivity, X, c->X0, c->conductivity, &c->grid, c->graph));
  if (imParams->snapshotInterval > 0 && (c->acceptedIter == 0 || c->acceptedIter % imParams->snapshotInterval != 0)) {
    PetscCall(writeInversionSnapshotVtu(c, c->acceptedIter));
    c->numSnapshots++;
  }
  PetscCall(predictData(c, &dPre, &rmsPre));
  PetscCall(logKvf(comm, "RMS of predicted data", "%.4f", (double)rmsPre));
  PetscCall(writeInversionResults(imParams, c->problem, c->dmConductivity, c->conductivity, X, c->allRms, result.numIters, result.numEvals,
                                  LbfgsReasons[result.reason], c->gradNorms, c->acceptedIter + 1, dPre, c->Q->numReceivers, rmsPre));
  PetscCall(PetscFree(dPre));
  PetscCall(PetscTime(&t3));

  stats->tSetup    = t1 - t0;
  stats->tAssembly = c->tAssembly;
  stats->tSolver   = c->tSolver;
  stats->tGradient = PetscMax(0.0, (t2 - t1) - c->tAssembly - c->tSolver - tOutputLoop);
  stats->tOutput   = tOutputLoop + (t3 - t2);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Inversion driver shared by the inverse kernels.
 *
 * Builds the smoothing graph, receiver operators, observed data, inversion
 * DM and workspace, runs L-BFGS from the starting model and writes the HDF5
 * results, or with -im_gradient_check runs the gradient check instead.
 */
PetscErrorCode runInversion(const ImParams *imParams, const InversionProblem *problem, const DM dm, const Grid *grid, Vec conductivity,
                            Vec materialsId, Vec receivers, InversionStats *stats) {
  PetscFunctionBeginUser;
  PetscLogDouble                t0, t1, t2;
  NeighborGraph                 graph;
  ReceiverInterpolationMatrices Q;
  DM                            dmConductivity, dmInversion;
  Vec                           X0, X, DfDm, maskGlobal, maskLocal;
  PetscReal                    *allRms, *gradNorms;

  PetscCall(PetscTime(&t0));
  PetscCall(buildNeighborSmoothingGraph(dm, grid, imParams, materialsId, problem->fixedCells, &graph));
  PetscCall(buildReceiverInterpolationMatrices(receivers, dm, grid, &Q));
  PetscCall(VecGetDM(conductivity, &dmConductivity));

  InversionContext ctx = {
      .imParams       = imParams,
      .problem        = problem,
      .dm             = dm,
      .dmConductivity = dmConductivity,
      .grid           = *grid,
      .conductivity   = conductivity,
      .receivers      = receivers,
      .Q              = &Q,
      .graph          = &graph,
      .lastRms        = PETSC_INFINITY,
      .kspItsMinRow   = PETSC_INT_MAX,
  };
  PetscCall(problem->data.setup(problem->data.ctx, &ctx, &ctx.numData));
  PetscCheck(ctx.numData > 0, PetscObjectComm((PetscObject)dm), PETSC_ERR_ARG_WRONG, "No observed data: every value is missing (NaN)");
  PetscCall(createCellScalarDm(dmConductivity, &dmInversion));

  PetscCall(DMCreateGlobalVector(dmInversion, &X0));
  PetscCall(DMCreateGlobalVector(dmInversion, &X));
  PetscCall(DMCreateLocalVector(dmInversion, &DfDm));
  PetscCall(initialLogResistivity(dmInversion, dmConductivity, conductivity, grid, X0));
  PetscCall(VecZeroEntries(X));
  PetscCall(buildNotFixedMask(&graph, dmInversion, grid, &maskGlobal, &maskLocal));
  /* One RMS per evaluation: the initial one plus at most LBFGS_MAX_LINE_SEARCH per iteration, or those of the gradient check */
  PetscCall(PetscCalloc1(PetscMax(imParams->maxIter * LBFGS_MAX_LINE_SEARCH, 2 * IM_MAX_GRADIENT_CHECK_STEPS) + 1, &allRms));
  PetscCall(PetscCalloc1(imParams->maxIter + 1, &gradNorms));
  ctx.dmInversion        = dmInversion;
  ctx.X0                 = X0;
  ctx.DfDm               = DfDm;
  ctx.notFixedMaskGlobal = maskGlobal;
  ctx.notFixedMaskLocal  = maskLocal;
  ctx.allRms             = allRms;
  ctx.gradNorms          = gradNorms;

  PetscCall(setupInversionWorkspace(&ctx));
  PetscCall(logInversionAssembly(&ctx, stats));
  if (problem->rhs.log) PetscCall(problem->rhs.log(problem->rhs.ctx, &ctx));

  if (imParams->gradientCheck) {
    PetscCall(PetscTime(&t1));
    PetscCall(runGradientCheck(&ctx));
    PetscCall(PetscTime(&t2));
    stats->tSetup    = t1 - t0;
    stats->tAssembly = ctx.tAssembly;
    stats->tSolver   = ctx.tSolver;
    stats->tGradient = PetscMax(0.0, (t2 - t1) - ctx.tAssembly - ctx.tSolver);
    stats->tOutput   = 0.0;
  } else {
    PetscCall(runLbfgs(&ctx, X, t0, stats));
  }
  stats->numSolves    = ctx.numSolves;
  stats->failReason   = ctx.failReason;
  stats->numSnapshots = ctx.numSnapshots;

  PetscCall(destroyInversionWorkspace(&ctx));
  PetscCall(VecDestroy(&X0));
  PetscCall(VecDestroy(&X));
  PetscCall(VecDestroy(&DfDm));
  PetscCall(VecDestroy(&maskGlobal));
  PetscCall(VecDestroy(&maskLocal));
  PetscCall(DMDestroy(&dmInversion));
  PetscCall(PetscFree(allRms));
  PetscCall(PetscFree(gradNorms));
  PetscCall(destroyNeighborGraph(&graph));
  PetscCall(destroyReceiverInterpolationMatrices(&Q));
  PetscFunctionReturn(PETSC_SUCCESS);
}
