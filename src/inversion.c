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
 * Inversion parameterization: log(rho) = X0 + S^2 X, S the neighbor smoother (zero self-weight);
 *            with -im_anisotropy vti, log(rho_h) and log(rho_v) per cell, each smoothed on its own
 * Objective: sum rho(|W(dObs - d)|) / Ndata + lambda*||X||^2/N [+ lambda_a*||X_h - X_v||^2/N],
 *            d the fitted data of the problem, rho(t) = t^2 or Huber's function (imMisfitTerm),
 *            N the number of model parameters
 * Gradient:  adjoint method (forward + adjoint solve of every right-hand side per frequency),
 *            mapped to X by (S^2)^T
 * L-BFGS H0: gamma I, or gamma (D + 2 lambda / N)^-p with D the probe estimate of the
 *            Gauss-Newton diagonal of the data term; IM_VTI: 2x2 cell blocks
 *            (B + 2 (lambda I + lambda_a A) / N)^-p (estimateHessianDiagonal)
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
#include "teams.h"
#include "inversion.h"
#include "inversion_internal.h"
#include "io.h"
#include "lbfgs.h"
#include "solver.h"
#include "trace.h"

static PetscErrorCode storePrediction(InversionContext *c, PetscInt k, VecScatter toZero, Vec preAll, PetscScalar *dPre);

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
 * @brief Evaluation order of the entries, grouped by frequency.
 *
 * Frequencies in order of first appearance; the entries of one frequency in
 * their order.
 *
 * @param[in]  freqs  Frequency of every entry.
 * @param[in]  n      Number of entries.
 * @param[out] order  Entry indices (caller frees).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode frequencyOrder(const PetscReal freqs[], PetscInt n, PetscInt **order) {
  PetscFunctionBeginUser;
  PetscBool *done;
  PetscInt   m = 0;

  PetscCall(PetscMalloc1(n, order));
  PetscCall(PetscCalloc1(n, &done));
  for (PetscInt k = 0; k < n; k++) {
    if (done[k]) continue;
    for (PetscInt j = k; j < n; j++)
      if (!done[j] && freqs[j] == freqs[k]) {
        (*order)[m++] = j;
        done[j]       = PETSC_TRUE;
      }
  }
  PetscCall(PetscFree(done));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Allocates the iterate-independent workspace of the inversion.
 *
 * Quadrature and elemental buffers, the solution blocks (one column per
 * right-hand side), the fields at the receivers needed by the data
 * functional, K and G (assembled once; K is the fused operator with
 * constFactor = 0), the Ms pattern, the right-hand sides of every frequency
 * (problem->rhs.setup), the operator and KSP shared by the frequencies, and
 * the tasks (one per frequency) with their LPT assignment to the teams.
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
  if (ctx->imParams->anisotropy == IM_VTI) PetscCall(createDenseRows(numDof, numDof, &ctx->Mv));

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

  PetscCall(VecScatterCreateToZero(ctx->dPre, &ctx->toZero, &ctx->preAll));
  {
    PetscMPIInt rank;

    PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)ctx->dm), &rank));
    if (rank == 0) {
      const PetscInt n = problem->data.numComponents * ctx->imParams->numFreqs * ctx->Q->numReceivers;

      PetscCall(PetscCalloc1(n, &ctx->dPreEval));
      PetscCall(PetscCalloc1(n, &ctx->dPreAccepted));
    }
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
  PetscCall(frequencyOrder(problem->frequencies, ctx->numFreqs, &ctx->order));
  PetscCall(petgemTasksByFrequency(problem->frequencies, ctx->order, ctx->numFreqs, ctx->numColumns, &ctx->numTasks, &ctx->tasks));
  PetscCall(petgemTasksAssignLpt(ctx->numTasks, ctx->tasks, petgemTeams()->numTeams));
  PetscCall(PetscCalloc1(ctx->numTasks, &ctx->taskTime));
  PetscCall(PetscMalloc1(ctx->numTasks, &ctx->taskOrder));
  ctx->counter.win = MPI_WIN_NULL;
  if (petgemTeams()->numTeams > 1 && petgemTeams()->schedule == PETGEM_SCHEDULE_DYNAMIC)
    PetscCall(petgemCounterCreate(petgemTeams(), &ctx->counter));
  ctx->operatorFreq = 0.0;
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
  if (ctx->Mv) PetscCall(destroyDenseRows(&ctx->Mv));
  PetscCall(MatDestroy(&ctx->X));
  PetscCall(MatDestroy(&ctx->NB));
  PetscCall(MatDestroy(&ctx->NX));
  PetscCall(VecDestroy(&ctx->dPre));
  PetscCall(VecScatterDestroy(&ctx->toZero));
  PetscCall(VecDestroy(&ctx->preAll));
  PetscCall(PetscFree(ctx->dPreEval));
  PetscCall(PetscFree(ctx->dPreAccepted));
  for (PetscInt col = 0; col < IM_MAX_RHS_COLUMNS; col++)
    for (PetscInt f = 0; f < NUM_RECEIVER_FIELDS; f++) {
      PetscCall(VecDestroy(&ctx->recv[col][f]));
      PetscCall(VecDestroy(&ctx->adjSrc[col][f]));
    }
  for (PetscInt k = 0; k < ctx->numFreqs; k++) PetscCall(MatDestroy(&ctx->B[k]));
  PetscCall(PetscFree(ctx->B));
  PetscCall(PetscFree(ctx->iwmu));
  PetscCall(PetscFree(ctx->order));
  PetscCall(PetscFree(ctx->tasks));
  PetscCall(PetscFree(ctx->taskTime));
  PetscCall(PetscFree(ctx->taskOrder));
  PetscCall(petgemTasksBalanceDestroy(&ctx->balance));
  PetscCall(petgemCounterDestroy(&ctx->counter));
  ctx->numTasks = 0;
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
 */
PetscErrorCode solveRhsBlock(InversionContext *c, KSP ksp, Mat rhs, Mat sol) {
  PetscFunctionBeginUser;
  PetscLogDouble     t0;
  PetscInt           its, numRhs;
  KSPConvergedReason reason;

  PetscCall(PetscTime(&t0));
  PetscCall(KSPMatSolve(ksp, rhs, sol));
  PetscCall(addElapsed(t0, &c->tSolver));
  PetscCall(KSPGetIterationNumber(ksp, &its));
  PetscCall(KSPGetConvergedReason(ksp, &reason));
  PetscCall(MatGetSize(rhs, NULL, &numRhs));
  traceEvent(TRACE_TYPE_KSP_ITS, (unsigned long long)its);
  traceEvent(TRACE_TYPE_NUM_RHS, (unsigned long long)numRhs);
  c->numSolves += numRhs;
  if (reason < 0 && c->failReason == 0) {
    char text[256];

    c->failReason = reason;
    PetscCall(describeKspReason(ksp, text, sizeof(text)));
    PetscCall(logWarning(PetscObjectComm((PetscObject)ksp), "Linear solve failed: %s", text));
  }
  c->kspItsMinRow = PetscMin(c->kspItsMinRow, its);
  c->kspItsMaxRow = PetscMax(c->kspItsMaxRow, its);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adds the adjoint gradient of one frequency to c->DfDm.
 *
 * Per cell: DfDm[e] += Re( sum_p sum_j (sum_k -2 iwmu Me[j][k] x_p,e[k]) nx_p,e[j] ),
 * with Me the unit-conductivity mass matrix and p the right-hand side. With
 * IM_VTI, two values per cell: Me of sigma = diag(1, 1, 0) (sigma_h) and of
 * diag(0, 0, 1) (sigma_v).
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
  const PetscInt  n   = c->grid.fem.numDofInCell;
  const PetscBool vti = (PetscBool)(c->Mv != NULL);
  PetscSection    section;

  PetscCall(DMGetLocalSection(c->dm, &section));
  for (PetscInt i = c->grid.cellStart; i < c->grid.cellEnd; i++) {
    Cell        cell;
    PetscScalar contrib = 0.0, contribV = 0.0, grad[2];

    PetscCall(extractCellCoordinates(c->dm, i, &cell));
    cell.conductivity[0] = cell.conductivity[1] = 1.0;
    cell.conductivity[2]                        = vti ? 0.0 : 1.0;
    PetscCall(computeElementalMatrices(&c->grid.fem, &cell, &c->quad3d, c->Me, c->Ke));
    if (vti) {
      cell.conductivity[0] = cell.conductivity[1] = 0.0;
      cell.conductivity[2]                        = 1.0;
      PetscCall(computeElementalMatrices(&c->grid.fem, &cell, &c->quad3d, c->Mv, c->Ke));
    }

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
      if (vti)
        for (PetscInt j = 0; j < n; j++) {
          PetscScalar iGj = 0.0;
          for (PetscInt k = 0; k < n; k++) iGj += (-2.0 * iwmu * c->Mv[j][k]) * x_e[k];
          contribV += iGj * nx_e[j];
        }
      PetscCall(DMPlexVecRestoreClosure(c->dm, section, xLocal[p], i, &closureSize, &x_e));
      PetscCall(DMPlexVecRestoreClosure(c->dm, section, nxLocal[p], i, &closureSize, &nx_e));
    }

    grad[0] = PetscRealPart(contrib);
    grad[1] = PetscRealPart(contribV);
    PetscCall(DMPlexVecSetClosure(c->dmInversion, NULL, c->DfDm, i, grad, ADD_VALUES));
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

  traceBeginOperation(TRACE_OP_INTERPOLATION);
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
  traceEndOperation();
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Forms A_f = K - i omega mu Ms of one frequency.
 *
 * A is kept when it already holds the frequency of entry k for the current
 * Ms, so the entries of one frequency share the preconditioner setup.
 *
 * @param[in,out] c  Inversion context; A is set here.
 * @param[in]     k  Frequency index.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode formFrequencyOperator(InversionContext *c, PetscInt k) {
  PetscFunctionBeginUser;
  if (c->operatorFreq == c->problem->frequencies[k]) PetscFunctionReturn(PETSC_SUCCESS);
  traceBeginOperation(TRACE_OP_FREQ_OPERATOR);
  PetscCall(MatCopy(c->K, c->A, SAME_NONZERO_PATTERN));
  PetscCall(MatAXPY(c->A, -c->iwmu[k], c->Ms, SAME_NONZERO_PATTERN));
  traceEndOperation();
  c->operatorFreq = c->problem->frequencies[k];
  c->numOperators++;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Forward solutions of one frequency and their fields at the receivers.
 */
PetscErrorCode forwardFrequency(InversionContext *c, PetscInt k) {
  PetscFunctionBeginUser;
  PetscLogDouble t0;

  traceEvent(TRACE_TYPE_FREQUENCY, (unsigned long long)(k + 1));
  PetscCall(PetscTime(&t0));
  PetscCall(formFrequencyOperator(c, k));
  PetscCall(addElapsed(t0, &c->tAssembly));
  PetscCall(PetscTime(&t0));
  traceBeginOperation(TRACE_OP_SOLVER_SETUP);
  PetscCall(KSPSetUp(c->ksp));
  traceEndOperation();
  PetscCall(addElapsed(t0, &c->tSolver));
  traceBeginOperation(TRACE_OP_FORWARD_SOLVE);
  PetscCall(solveRhsBlock(c, c->ksp, c->B[k], c->X));
  traceEndOperation();
  PetscCall(interpolateFields(c, k));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adjoint sources and misfit of one frequency at its forward solutions.
 *
 * Zeroes c->adjSrc and calls the data functional with adjoint sources; under
 * c->probe the sources are those of the probe.
 *
 * @param[in,out] c       Inversion context.
 * @param[in]     k       Frequency index.
 * @param[out]    misfit  Misfit of the frequency.
 * @param[out]    chi2    Sum of the squared weighted residuals of the frequency.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode adjointSources(InversionContext *c, PetscInt k, PetscReal *misfit, PetscReal *chi2) {
  PetscFunctionBeginUser;
  const InversionProblem *problem = c->problem;

  traceBeginOperation(TRACE_OP_MISFIT);
  for (PetscInt col = 0; col < c->numColumns; col++)
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++)
      if (c->adjSrc[col][fld]) PetscCall(VecZeroEntries(c->adjSrc[col][fld]));
  PetscCall(problem->data.misfit(problem->data.ctx, c, k, PETSC_TRUE, misfit, chi2));
  traceEndOperation();
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adjoint solutions of one frequency and their gradient contribution.
 *
 * Forms the adjoint right-hand sides Q^T adjSrc column by column, solves the
 * adjoint problems and adds the gradient contribution of the forward
 * solutions c->X (plus the provider's primary field) and the adjoint
 * solutions to c->DfDm.
 *
 * @param[in,out] c  Inversion context.
 * @param[in]     k  Frequency index.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode adjointFrequency(InversionContext *c, PetscInt k) {
  PetscFunctionBeginUser;
  const InversionProblem *problem = c->problem;
  Vec                     xLocal[IM_MAX_RHS_COLUMNS], nxLocal[IM_MAX_RHS_COLUMNS];

  traceBeginOperation(TRACE_OP_RHS);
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
  traceEndOperation();
  traceBeginOperation(TRACE_OP_ADJOINT_SOLVE);
  PetscCall(solveRhsBlock(c, c->ksp, c->NB, c->NX));
  traceEndOperation();

  /* Constrained dofs: 0 for x and nx, the provider's primary field for x + E_p,h */
  traceBeginOperation(TRACE_OP_GRADIENT);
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
  traceEndOperation();
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Misfit and gradient contribution of one frequency.
 *
 * Forward solves, adjoint sources of the data residuals, adjoint solves and
 * gradient contribution to c->DfDm.
 *
 * @param[in,out] c       Inversion context.
 * @param[in]     k       Frequency index.
 * @param[out]    misfit  Misfit of the frequency.
 * @param[out]    chi2    Sum of the squared weighted residuals of the frequency.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode evaluateFrequency(InversionContext *c, PetscInt k, PetscReal *misfit, PetscReal *chi2) {
  PetscFunctionBeginUser;
  PetscCall(forwardFrequency(c, k));
  PetscCall(adjointSources(c, k, misfit, chi2));
  PetscCall(adjointFrequency(c, k));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Refills the operator data of the current conductivity.
 */
PetscErrorCode refillOperatorData(InversionContext *c) {
  PetscFunctionBeginUser;
  const InversionRhsProvider *rhs = &c->problem->rhs;

  PetscCall(refillMassMatrix(c->dm, &c->grid, c->conductivity, &c->quad3d, c->Me, c->Ke, c->Ms));
  c->operatorFreq = 0.0;
  if (rhs->refill) PetscCall(rhs->refill(rhs->ctx, c));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Data misfit of the current conductivity and its derivative, summed
 *        over the tasks of this team in the order of c->order.
 *
 * With more than one team, the predicted data of the other teams' entries
 * are zero in c->dPreEval.
 *
 * @param[in,out] c       Inversion context; DfDm, dPreEval and taskTime are set here.
 * @param[out]    misfit  Data misfit of the team's entries.
 * @param[out]    chi2    Sum of the squared weighted residuals of the team's entries.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode evaluateMisfit(InversionContext *c, PetscReal *misfit, PetscReal *chi2) {
  PetscFunctionBeginUser;
  const PetgemTeams *teams = petgemTeams();
  PetscLogDouble     t0;

  PetscCall(PetscTime(&t0));
  PetscCall(refillOperatorData(c));
  PetscCall(addElapsed(t0, &c->tAssembly));

  *misfit = 0.0;
  *chi2   = 0.0;
  PetscCall(VecZeroEntries(c->DfDm));
  if (teams->numTeams > 1 && c->dPreEval)
    PetscCall(PetscArrayzero(c->dPreEval, c->problem->data.numComponents * c->numFreqs * c->Q->numReceivers));
  PetscCall(beginTaskRound(c));
  for (;;) {
    const PetgemTask *task;
    PetscLogDouble    t1;
    PetscInt          t;

    PetscCall(nextTask(c, &t));
    if (t < 0) break;
    task = &c->tasks[t];
    PetscCall(PetscTime(&t1));
    for (PetscInt j = task->first; j < task->first + task->count; j++) {
      PetscReal m = 0.0, x2 = 0.0;
      PetscCall(evaluateFrequency(c, c->order[j], &m, &x2));
      PetscCall(storePrediction(c, c->order[j], c->toZero, c->preAll, c->dPreEval));
      *misfit += m;
      *chi2 += x2;
    }
    PetscCall(addElapsed(t1, &c->taskTime[t]));
    c->tBusy += c->taskTime[t];
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Chain rule d/dlog(rho) = -sigma d/dsigma on a per-cell local vector.
 *
 * Uses sigma_x (component 0) of c->conductivity, and sigma_z (component 2)
 * for the second value of a cell with IM_VTI.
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
  const PetscInt     nc = imModelComponents(c->imParams);
  PetscSection       sec;
  PetscScalar       *df;
  const PetscScalar *sigma;

  PetscCall(DMGetLocalSection(c->dmConductivity, &sec));
  PetscCall(VecGetArray(v, &df));
  PetscCall(VecGetArrayRead(c->conductivity, &sigma));
  for (PetscInt i = c->grid.cellStart; i < c->grid.cellEnd; i++) {
    const PetscInt li = nc * (i - c->grid.cellStart);
    PetscInt       off;
    PetscCall(PetscSectionGetOffset(sec, i, &off));
    df[li] *= -sigma[off];
    if (nc == 2) df[li + 1] *= -sigma[off + 2];
  }
  PetscCall(VecRestoreArrayRead(c->conductivity, &sigma));
  PetscCall(VecRestoreArray(v, &df));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Anisotropy term lambda_a ||X_h - X_v||^2 / N and its gradient (IM_VTI).
 *
 * @param[in]     c          Inversion context.
 * @param[in]     X          Model, log(rho_h) and log(rho_v) per cell.
 * @param[in]     numParams  Number of model parameters (N).
 * @param[in,out] G          Gradient; the term's gradient is added.
 * @param[out]    term       The term.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode addAnisotropyTerm(const InversionContext *c, Vec X, PetscInt numParams, Vec G, PetscReal *term) {
  PetscFunctionBeginUser;
  const PetscReal    w   = c->imParams->lambdaAnisotropy / (PetscReal)numParams;
  PetscReal          sum = 0.0;
  const PetscScalar *x;
  PetscScalar       *g;
  PetscInt           n;

  PetscCall(VecGetLocalSize(X, &n));
  PetscCall(VecGetArrayRead(X, &x));
  PetscCall(VecGetArray(G, &g));
  for (PetscInt i = 0; i < n; i += 2) {
    const PetscReal d = PetscRealPart(x[i] - x[i + 1]);
    sum += d * d;
    g[i] += 2.0 * w * d;
    g[i + 1] -= 2.0 * w * d;
  }
  PetscCall(VecRestoreArray(G, &g));
  PetscCall(VecRestoreArrayRead(X, &x));
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPIU_REAL, MPI_SUM, PetscObjectComm((PetscObject)X)));
  *term = w * sum;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Data term of the gradient with respect to X: G = scatter((S^2)^T mask(-sigma DfDm) / numData).
 *
 * @param[in,out] c  Inversion context; DfDm is overwritten.
 * @param[out]    G  Data term of the gradient (global).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode dataGradient(InversionContext *c, Vec G) {
  PetscFunctionBeginUser;
  traceBeginOperation(TRACE_OP_GRADIENT);
  PetscCall(applyLogRhoChainRule(c, c->DfDm));
  PetscCall(VecPointwiseMult(c->DfDm, c->DfDm, c->notFixedMaskLocal));
  PetscCall(applyGraphSmoothingTranspose(c->graph, c->DfDm));
  PetscCall(VecScale(c->DfDm, 1.0 / (PetscReal)c->numData));
  PetscCall(VecZeroEntries(G));
  PetscCall(DMLocalToGlobal(c->dmInversion, c->DfDm, ADD_VALUES, G));
  traceEndOperation();
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adds the regularization gradient to the data term and returns the regularization term.
 *
 * G = mask(G + 2 lambda / N X [+ anisotropy term]),
 * regTerm = lambda ||X||^2 / N [+ lambda_a ||X_h - X_v||^2 / N].
 *
 * @param[in]     c          Inversion context.
 * @param[in]     X          Model.
 * @param[in]     numParams  Number of model parameters (N).
 * @param[in,out] G          Data term of the gradient (dataGradient) on input, gradient on output.
 * @param[out]    regTerm    Regularization term.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode assembleGradient(InversionContext *c, Vec X, PetscInt numParams, Vec G, PetscReal *regTerm) {
  PetscFunctionBeginUser;
  PetscScalar xDot;

  traceBeginOperation(TRACE_OP_REGULARIZATION);
  PetscCall(VecDot(X, X, &xDot));
  *regTerm = c->imParams->lambda * PetscRealPart(xDot) / (PetscReal)numParams;
  PetscCall(VecAXPY(G, 2.0 * c->imParams->lambda / (PetscReal)numParams, X));
  if (c->imParams->anisotropy == IM_VTI && c->imParams->lambdaAnisotropy > 0.0) {
    PetscReal term;
    PetscCall(addAnisotropyTerm(c, X, numParams, G, &term));
    *regTerm += term;
  }
  PetscCall(VecPointwiseMult(G, G, c->notFixedMaskGlobal));
  traceEndOperation();
  PetscFunctionReturn(PETSC_SUCCESS);
}

/** @brief Commands of team 0 to the other teams. */
typedef enum {
  TEAMS_STOP  = 0, /**< Leave serveTeamZero. */
  TEAMS_EVAL  = 1, /**< Data term of the objective and gradient (evaluateDataTerm). */
  TEAMS_PROBE = 2  /**< Probe estimate of the Gauss-Newton diagonal (probeDataHessian). */
} TeamsCommand;

/**
 * @brief Sends a command from team 0 to the other teams (collective on the world communicator).
 *
 * @param[in] command  Command.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode sendTeamsCommand(TeamsCommand command) {
  PetscFunctionBeginUser;
  int value = (int)command;
  PetscCallMPI(MPI_Bcast(&value, 1, MPI_INT, 0, petgemTeams()->world));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Copies the model X of team 0 to X of the other teams (c->cellSF).
 *
 * @param[in]     c  Inversion context.
 * @param[in,out] X  Model: input in team 0, output in the other teams.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode shareModel(InversionContext *c, Vec X) {
  PetscFunctionBeginUser;
  PetscScalar none = 0.0;

  traceBeginOperation(TRACE_OP_TEAM_EXCHANGE);
  if (petgemTeams()->teamId == 0) {
    const PetscScalar *x;
    PetscCall(VecGetArrayRead(X, &x));
    PetscCall(PetscSFBcastBegin(c->cellSF, MPIU_SCALAR, x, &none, MPI_REPLACE));
    PetscCall(PetscSFBcastEnd(c->cellSF, MPIU_SCALAR, x, &none, MPI_REPLACE));
    PetscCall(VecRestoreArrayRead(X, &x));
  } else {
    PetscScalar *x;
    PetscCall(VecGetArray(X, &x));
    PetscCall(PetscSFBcastBegin(c->cellSF, MPIU_SCALAR, &none, x, MPI_REPLACE));
    PetscCall(PetscSFBcastEnd(c->cellSF, MPIU_SCALAR, &none, x, MPI_REPLACE));
    PetscCall(VecRestoreArray(X, &x));
  }
  traceEndOperation();
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Starts a round over the tasks: every task is run once by one team.
 */
PetscErrorCode beginTaskRound(InversionContext *c) {
  PetscFunctionBeginUser;
  const PetgemTeams *teams = petgemTeams();

  for (PetscInt t = 0; t < c->numTasks; t++) c->taskTime[t] = 0.0;
  c->taskPos = 0;
  if (teams->numTeams == 1 || teams->schedule == PETGEM_SCHEDULE_STATIC) PetscFunctionReturn(PETSC_SUCCESS);
  {
    PetscLogDouble t0;

    PetscCall(PetscTime(&t0));
    traceBeginOperation(TRACE_OP_TEAM_EXCHANGE);
    if (teams->leaders != MPI_COMM_NULL) PetscCallMPI(MPI_Barrier(teams->leaders));
    traceEndOperation();
    PetscCall(addElapsed(t0, &c->tTeamWait));
  }
  for (PetscInt t = 0; t < c->numTasks; t++) {
    PetscInt j = t;
    while (j > 0 && c->tasks[c->taskOrder[j - 1]].cost < c->tasks[t].cost) {
      c->taskOrder[j] = c->taskOrder[j - 1];
      j--;
    }
    c->taskOrder[j] = t;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Next task of the round for this team, the same on every rank of the team.
 */
PetscErrorCode nextTask(InversionContext *c, PetscInt *t) {
  PetscFunctionBeginUser;
  const PetgemTeams *teams = petgemTeams();
  long long          value, i;

  if (teams->numTeams == 1 || teams->schedule == PETGEM_SCHEDULE_STATIC) {
    while (c->taskPos < c->numTasks && c->tasks[c->taskPos].owner != teams->teamId) c->taskPos++;
    *t = (c->taskPos < c->numTasks) ? c->taskPos++ : -1;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  traceBeginOperation(TRACE_OP_TEAM_EXCHANGE);
  PetscCall(petgemCounterNext(&c->counter, &value));
  traceEndOperation();
  i = value - c->roundBase;
  PetscCheck(i >= 0 && i < c->numTasks + teams->numTeams, PETSC_COMM_SELF, PETSC_ERR_PLIB,
             "Task counter %lld outside the round [%lld, %lld)", value, c->roundBase, c->roundBase + c->numTasks + teams->numTeams);
  if (i < c->numTasks) {
    *t = c->taskOrder[i];
  } else {
    *t = -1;
    c->roundBase += c->numTasks + teams->numTeams;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Sums real values over the teams (peers communicator); no-op with one team.
 */
PetscErrorCode sumOverTeams(PetscReal v[], PetscInt n) {
  PetscFunctionBeginUser;
  const PetgemTeams *teams = petgemTeams();
  PetscMPIInt        m;

  if (teams->numTeams == 1) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(PetscMPIIntCast(n, &m));
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, v, m, MPIU_REAL, MPI_SUM, teams->peers));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adds a global Vec of c->dmInversion of every other team to that of team 0 (c->cellSF); no-op with one team.
 *
 * @param[in]     c  Inversion context.
 * @param[in,out] v  Global Vec of c->dmInversion; the sum over the teams in team 0 on output.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode reduceToTeamZero(InversionContext *c, Vec v) {
  PetscFunctionBeginUser;
  PetscScalar none = 0.0;

  if (petgemTeams()->numTeams == 1) PetscFunctionReturn(PETSC_SUCCESS);
  if (petgemTeams()->teamId == 0) {
    PetscScalar *a;
    PetscCall(VecGetArray(v, &a));
    PetscCall(PetscSFReduceBegin(c->cellSF, MPIU_SCALAR, &none, a, MPIU_SUM));
    PetscCall(PetscSFReduceEnd(c->cellSF, MPIU_SCALAR, &none, a, MPIU_SUM));
    PetscCall(VecRestoreArray(v, &a));
  } else {
    const PetscScalar *a;
    PetscCall(VecGetArrayRead(v, &a));
    PetscCall(PetscSFReduceBegin(c->cellSF, MPIU_SCALAR, a, &none, MPIU_SUM));
    PetscCall(PetscSFReduceEnd(c->cellSF, MPIU_SCALAR, a, &none, MPIU_SUM));
    PetscCall(VecRestoreArrayRead(v, &a));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Sums the predicted data of every team into rank 0 of team 0 (leaders); no-op with one team.
 */
PetscErrorCode reducePrediction(const InversionContext *c, PetscScalar *dPre) {
  PetscFunctionBeginUser;
  const PetgemTeams *teams = petgemTeams();
  PetscMPIInt        n;

  if (teams->numTeams == 1 || !dPre) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(PetscMPIIntCast(c->problem->data.numComponents * c->numFreqs * c->Q->numReceivers, &n));
  PetscCallMPI(MPI_Reduce(teams->teamId == 0 ? MPI_IN_PLACE : dPre, dPre, n, MPIU_SCALAR, MPIU_SUM, 0, teams->leaders));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Combines the evaluation of every team and updates the task assignment.
 *
 * Team 0 receives the sum of the data gradients (c->cellSF) and of the
 * predicted data (leaders); every rank receives the summed misfit and chi2,
 * the KSP iteration range and the task times, which become the task costs;
 * PETGEM_SCHEDULE_STATIC reassigns the tasks (petgemTasksUpdate).
 *
 * @param[in,out] c       Inversion context.
 * @param[in,out] G       Data term of the gradient: the team's on input, the sum in team 0 on output.
 * @param[in,out] misfit  Misfit: the team's on input, the sum on output.
 * @param[in,out] chi2    Sum of the squared weighted residuals: the team's on input, the sum on output.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode combineTeams(InversionContext *c, Vec G, PetscReal *misfit, PetscReal *chi2) {
  PetscFunctionBeginUser;
  const PetgemTeams *teams   = petgemTeams();
  PetscReal          sums[2] = {*misfit, *chi2};
  PetscInt           its[2]  = {c->kspItsMinRow, -c->kspItsMaxRow};
  PetscLogDouble     t0;

  PetscCall(PetscTime(&t0));
  traceBeginOperation(TRACE_OP_TEAM_EXCHANGE);
  PetscCall(reduceToTeamZero(c, G));
  PetscCall(sumOverTeams(sums, 2));
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, its, 2, MPIU_INT, MPI_MIN, teams->peers));
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, c->taskTime, (PetscMPIInt)c->numTasks, MPIU_PETSCLOGDOUBLE, MPI_MAX, teams->world));
  PetscCall(reducePrediction(c, c->dPreEval));
  PetscCall(addElapsed(t0, &c->tTeamWait));
  *misfit         = sums[0];
  *chi2           = sums[1];
  c->kspItsMinRow = its[0];
  c->kspItsMaxRow = -its[1];

  for (PetscInt t = 0; t < c->numTasks; t++) c->tasks[t].cost = (PetscReal)c->taskTime[t];
  if (teams->schedule == PETGEM_SCHEDULE_STATIC) {
    PetscCall(petgemTasksUpdate(c->numTasks, c->tasks, teams->numTeams, &c->balance));
  }
  traceEndOperation();
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Data misfit and data term of the gradient at X, over every team.
 *
 * With more than one team: X of team 0 is copied to the other teams, each
 * team evaluates its tasks and combineTeams sums the results.
 *
 * @param[in,out] c       Inversion context; conductivity is set here.
 * @param[in,out] X       Model (output in the teams other than 0).
 * @param[out]    G       Data term of the gradient (the sum in team 0).
 * @param[out]    misfit  Data misfit.
 * @param[out]    chi2    Sum of the squared weighted residuals.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode evaluateDataTerm(InversionContext *c, Vec X, Vec G, PetscReal *misfit, PetscReal *chi2) {
  PetscFunctionBeginUser;
  const PetscBool multiTeam = (PetscBool)(petgemTeams()->numTeams > 1);
  const PetscInt  itsMin = c->kspItsMinRow, itsMax = c->kspItsMaxRow;

  if (multiTeam) {
    PetscCall(shareModel(c, X));
    c->kspItsMinRow = PETSC_INT_MAX;
    c->kspItsMaxRow = 0;
  }
  PetscCall(applyLogToSigma(c->dmInversion, c->dmConductivity, X, c->X0, c->conductivity, &c->grid, c->graph));
  PetscCall(evaluateMisfit(c, misfit, chi2));
  PetscCall(dataGradient(c, G));
  if (multiTeam) {
    PetscCall(combineTeams(c, G, misfit, chi2));
    c->kspItsMinRow = PetscMin(itsMin, c->kspItsMinRow);
    c->kspItsMaxRow = PetscMax(itsMax, c->kspItsMaxRow);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Probe sums of the Gauss-Newton diagonal of the data term at X, over every team.
 *
 * diag = sum_k sum_p y_kp^2 and, with IM_VTI, cross = sum_k sum_p y_kp,h y_kp,v
 * (value 0 of each cell), y_kp = (S^2)^T mask(-sigma DfDm) the gradient of
 * entry k under the adjoint sources of probe p (estimateHessianDiagonal). One
 * forward solve per entry and one adjoint solve per entry and probe, for the
 * tasks of this team; the sums of every team are added in team 0.
 *
 * @param[in,out] c      Inversion context; conductivity is set here.
 * @param[in,out] X      Model (output in the teams other than 0).
 * @param[out]    diag   Sum of the squares (global; the total in team 0).
 * @param[out]    cross  IM_VTI: sum of the cross products (global; the total in team 0); NULL otherwise.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode probeDataHessian(InversionContext *c, Vec X, Vec diag, Vec cross) {
  PetscFunctionBeginUser;
  const PetgemTeams *teams     = petgemTeams();
  const PetscInt     numProbes = c->imParams->precondProbes;
  const PetscInt     solves0   = c->numSolves;
  PetscLogDouble     t0, tWait;
  Vec                acc, sq, accCross = NULL;

  if (teams->numTeams > 1) PetscCall(shareModel(c, X));
  PetscCall(applyLogToSigma(c->dmInversion, c->dmConductivity, X, c->X0, c->conductivity, &c->grid, c->graph));
  PetscCall(PetscTime(&t0));
  PetscCall(refillOperatorData(c));
  PetscCall(addElapsed(t0, &c->tAssembly));

  PetscCall(DMGetLocalVector(c->dmInversion, &acc));
  PetscCall(DMGetLocalVector(c->dmInversion, &sq));
  PetscCall(VecZeroEntries(acc));
  if (cross) {
    PetscCall(DMGetLocalVector(c->dmInversion, &accCross));
    PetscCall(VecZeroEntries(accCross));
  }
  PetscCall(beginTaskRound(c));
  for (;;) {
    const PetgemTask *task;
    PetscLogDouble    t1;
    PetscInt          t;

    PetscCall(nextTask(c, &t));
    if (t < 0) break;
    task = &c->tasks[t];
    PetscCall(PetscTime(&t1));
    for (PetscInt j = task->first; j < task->first + task->count; j++) {
      const PetscInt k = c->order[j];

      PetscCall(forwardFrequency(c, k));
      for (PetscInt p = 0; p < numProbes; p++) {
        PetscReal misfit, chi2;

        c->probe = p + 1;
        PetscCall(adjointSources(c, k, &misfit, &chi2));
        c->probe = 0;
        PetscCall(VecZeroEntries(c->DfDm));
        PetscCall(adjointFrequency(c, k));
        traceBeginOperation(TRACE_OP_GRADIENT);
        PetscCall(applyLogRhoChainRule(c, c->DfDm));
        PetscCall(VecPointwiseMult(c->DfDm, c->DfDm, c->notFixedMaskLocal));
        PetscCall(applyGraphSmoothingTranspose(c->graph, c->DfDm));
        PetscCall(VecPointwiseMult(sq, c->DfDm, c->DfDm));
        PetscCall(VecAXPY(acc, 1.0, sq));
        if (cross) {
          const PetscScalar *y;
          PetscScalar       *a;
          PetscInt           n;

          PetscCall(VecGetLocalSize(c->DfDm, &n));
          PetscCall(VecGetArrayRead(c->DfDm, &y));
          PetscCall(VecGetArray(accCross, &a));
          for (PetscInt i = 0; i < n; i += 2) a[i] += PetscRealPart(y[i]) * PetscRealPart(y[i + 1]);
          PetscCall(VecRestoreArray(accCross, &a));
          PetscCall(VecRestoreArrayRead(c->DfDm, &y));
        }
        traceEndOperation();
      }
    }
    PetscCall(addElapsed(t1, &c->tBusy));
  }
  PetscCall(VecZeroEntries(diag));
  PetscCall(DMLocalToGlobal(c->dmInversion, acc, ADD_VALUES, diag));
  PetscCall(DMRestoreLocalVector(c->dmInversion, &sq));
  PetscCall(DMRestoreLocalVector(c->dmInversion, &acc));
  if (cross) {
    PetscCall(VecZeroEntries(cross));
    PetscCall(DMLocalToGlobal(c->dmInversion, accCross, ADD_VALUES, cross));
    PetscCall(DMRestoreLocalVector(c->dmInversion, &accCross));
  }
  PetscCall(PetscTime(&tWait));
  traceBeginOperation(TRACE_OP_TEAM_EXCHANGE);
  PetscCall(reduceToTeamZero(c, diag));
  if (cross) PetscCall(reduceToTeamZero(c, cross));
  traceEndOperation();
  PetscCall(addElapsed(tWait, &c->tTeamWait));
  c->numPrecondSolves += c->numSolves - solves0;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Command loop of the teams other than 0 until TEAMS_STOP.
 *
 * @param[in,out] c  Inversion context.
 * @param[in,out] X  Model of the team (global Vec of c->dmInversion).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode serveTeamZero(InversionContext *c, Vec X) {
  PetscFunctionBeginUser;
  Vec G;

  PetscCall(DMGetGlobalVector(c->dmInversion, &G));
  for (;;) {
    PetscReal misfit, chi2;
    int       command;

    traceBeginStep(TRACE_STEP_TEAM_SERVICE);
    traceBeginOperation(TRACE_OP_TEAM_EXCHANGE);
    PetscCallMPI(MPI_Bcast(&command, 1, MPI_INT, 0, petgemTeams()->world));
    traceEndOperation();
    traceEndStep();
    if (command == TEAMS_STOP) break;
    if (command == TEAMS_EVAL) {
      c->numEvals++;
      traceEvent(TRACE_TYPE_EVALUATION, (unsigned long long)c->numEvals);
      traceBeginStep(TRACE_STEP_OBJECTIVE);
      PetscCall(evaluateDataTerm(c, X, G, &misfit, &chi2));
      traceEndStep();
    } else {
      Vec cross = NULL;

      PetscCheck(command == TEAMS_PROBE && c->hessDiag, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Unknown team command %d", command);
      if (c->h0Cross) PetscCall(DMGetGlobalVector(c->dmInversion, &cross));
      traceBeginStep(TRACE_STEP_HESSIAN);
      PetscCall(probeDataHessian(c, X, c->hessDiag, cross));
      traceEndStep();
      if (cross) PetscCall(DMRestoreGlobalVector(c->dmInversion, &cross));
    }
  }
  PetscCall(DMRestoreGlobalVector(c->dmInversion, &G));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Sums the solve counters over the teams and prints the "Teams" load.
 *
 * @param[in,out] c  Inversion context; numSolves, numOperators, numPrecondSolves and failReason become the totals.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode reduceTeamStats(InversionContext *c) {
  PetscFunctionBeginUser;
  const PetgemTeams *teams     = petgemTeams();
  MPI_Comm           comm      = PetscObjectComm((PetscObject)c->dm);
  PetscInt           counts[3] = {c->numSolves, c->numOperators, c->numPrecondSolves};
  PetscLogDouble     busy[2]   = {c->tBusy, -c->tBusy};
  int                reason    = (int)c->failReason;

  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, counts, 3, MPIU_INT, MPI_SUM, teams->peers));
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, busy, 2, MPIU_PETSCLOGDOUBLE, MPI_MIN, teams->peers));
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &reason, 1, MPI_INT, MPI_MIN, teams->peers));
  c->numSolves        = counts[0];
  c->numOperators     = counts[1];
  c->numPrecondSolves = counts[2];
  c->failReason       = (KSPConvergedReason)reason;
  PetscCall(logSection(comm, "Teams"));
  PetscCall(logKvf(comm, "Teams", "%d x %d ranks", teams->numTeams, teams->teamSize));
  PetscCall(logKvInt(comm, "Tasks (frequencies)", c->numTasks));
  PetscCall(logKvStr(comm, "Schedule", PetgemScheduleNames[teams->schedule]));
  PetscCall(logKvf(comm, "Task time per team", "%.1f-%.1f s", (double)busy[0], (double)-busy[1]));
  if (teams->schedule == PETGEM_SCHEDULE_STATIC)
    PetscCall(
        logKvf(comm, "Task reassignments", "%" PetscInt_FMT " (%" PetscInt_FMT " undone)", c->balance.numReassign, c->balance.numReverted));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief M^-p of the symmetric positive definite 2x2 matrix M = [a c; c b].
 *
 * Spectral projectors of the eigenvalues t +- r; first-order expansion about
 * t I when r <= 1e-8 t.
 *
 * @param[in]  a    M_11.
 * @param[in]  b    M_22.
 * @param[in]  c    M_12.
 * @param[in]  p    Exponent.
 * @param[out] h11  (M^-p)_11.
 * @param[out] h22  (M^-p)_22.
 * @param[out] h12  (M^-p)_12.
 */
static void spdPower2(PetscReal a, PetscReal b, PetscReal c, PetscReal p, PetscReal *h11, PetscReal *h22, PetscReal *h12) {
  const PetscReal t = 0.5 * (a + b), r = PetscSqrtReal(0.25 * (a - b) * (a - b) + c * c);

  if (r <= 1e-8 * t) {
    const PetscReal ft = PetscPowReal(t, -p), dt = -p * ft / t;
    *h11 = ft + dt * (a - t);
    *h22 = ft + dt * (b - t);
    *h12 = dt * c;
  } else {
    const PetscReal m1 = t + r, m2 = t - r, f1 = PetscPowReal(m1, -p), f2 = PetscPowReal(m2, -p);
    *h11 = (f1 * (a - m2) + f2 * (m1 - a)) / (2.0 * r);
    *h22 = (f1 * (b - m2) + f2 * (m1 - b)) / (2.0 * r);
    *h12 = (f1 - f2) * c / (2.0 * r);
  }
}

/**
 * @brief Data h of the L-BFGS initial inverse Hessian at X (LbfgsProblem.precond).
 *
 * D = sum_k sum_p y_kp^2 / (2 K Ndata) estimates the Gauss-Newton diagonal of
 * the data term sum |W (dObs - d)|^2 / Ndata with respect to X, where y_kp =
 * (S^2)^T mask(-sigma DfDm) is the gradient of frequency k under the adjoint
 * sources of probe p (imAdjointFactor) and K the number of probes. The
 * estimate is exact when K is a power of two not smaller than
 * 2 x components x receivers. IM_ISOTROPIC: h = (D + 2 lambda / N)^-power.
 * IM_VTI: the 2x2 block of every cell, B = sum_k sum_p y_kp y_kp^T / (2 K Ndata)
 * over (h, v), gives H0 / gamma = (B + 2 (lambda I + lambda_a A) / N)^-power,
 * A = [1 -1; -1 1], the Hessian block of the regularization; h holds its
 * diagonal and c->h0Cross its off-diagonal. One forward solve per frequency and
 * one adjoint solve per frequency and probe. D is kept in c->hessDiag.
 *
 * @param[in]  ctx  InversionContext.
 * @param[in]  X    Model.
 * @param[out] h    Diagonal of the initial inverse Hessian.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode estimateHessianDiagonal(void *ctx, Vec X, Vec h) {
  PetscFunctionBeginUser;
  InversionContext *c         = (InversionContext *)ctx;
  const PetscInt    numProbes = c->imParams->precondProbes;
  const PetscBool   vti       = (PetscBool)(c->h0Cross != NULL);
  PetscInt          numParams;
  Vec               cross = NULL;

  if (vti) PetscCall(DMGetGlobalVector(c->dmInversion, &cross));
  if (petgemTeams()->numTeams > 1) PetscCall(sendTeamsCommand(TEAMS_PROBE));
  PetscCall(probeDataHessian(c, X, c->hessDiag, cross));
  PetscCall(VecPointwiseMult(c->hessDiag, c->hessDiag, c->notFixedMaskGlobal));
  PetscCall(VecScale(c->hessDiag, 1.0 / (2.0 * (PetscReal)numProbes * (PetscReal)c->numData)));

  PetscCall(VecGetSize(X, &numParams));
  if (vti) {
    const PetscReal    s = 2.0 * c->imParams->lambda / (PetscReal)numParams;
    const PetscReal    w = 2.0 * c->imParams->lambdaAnisotropy / (PetscReal)numParams;
    const PetscScalar *dg, *cr;
    PetscScalar       *hh, *hc;
    PetscInt           n;

    PetscCall(VecPointwiseMult(cross, cross, c->notFixedMaskGlobal));
    PetscCall(VecScale(cross, 1.0 / (2.0 * (PetscReal)numProbes * (PetscReal)c->numData)));
    PetscCall(VecGetLocalSize(h, &n));
    PetscCall(VecGetArrayRead(c->hessDiag, &dg));
    PetscCall(VecGetArrayRead(cross, &cr));
    PetscCall(VecGetArray(h, &hh));
    PetscCall(VecGetArray(c->h0Cross, &hc));
    for (PetscInt i = 0; i < n; i += 2) {
      PetscReal h11, h22, h12;

      spdPower2(PetscRealPart(dg[i]) + s + w, PetscRealPart(dg[i + 1]) + s + w, PetscRealPart(cr[i]) - w, c->imParams->precondPower, &h11,
                &h22, &h12);
      hh[i]     = h11;
      hh[i + 1] = h22;
      hc[i]     = h12;
      hc[i + 1] = 0.0;
    }
    PetscCall(VecRestoreArray(c->h0Cross, &hc));
    PetscCall(VecRestoreArray(h, &hh));
    PetscCall(VecRestoreArrayRead(cross, &cr));
    PetscCall(VecRestoreArrayRead(c->hessDiag, &dg));
    PetscCall(DMRestoreGlobalVector(c->dmInversion, &cross));
  } else {
    PetscCall(VecCopy(c->hessDiag, h));
    PetscCall(VecShift(h, 2.0 * c->imParams->lambda / (PetscReal)numParams));
    PetscCall(VecPow(h, -c->imParams->precondPower));
  }
  c->numPrecond++;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief out = (H0 / gamma) in with the 2x2 cell blocks of IM_VTI (LbfgsProblem.applyH0).
 *
 * @param[in]  ctx  InversionContext (h0Cross).
 * @param[in]  h    Diagonal of the blocks (estimateHessianDiagonal).
 * @param[in]  in   Input vector.
 * @param[out] out  Output vector.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode applyBlockH0(void *ctx, Vec h, Vec in, Vec out) {
  PetscFunctionBeginUser;
  InversionContext  *c = (InversionContext *)ctx;
  const PetscScalar *hh, *hc, *x;
  PetscScalar       *y;
  PetscInt           n;

  PetscCall(VecGetLocalSize(in, &n));
  PetscCall(VecGetArrayRead(h, &hh));
  PetscCall(VecGetArrayRead(c->h0Cross, &hc));
  PetscCall(VecGetArrayRead(in, &x));
  PetscCall(VecGetArray(out, &y));
  for (PetscInt i = 0; i < n; i += 2) {
    y[i]     = hh[i] * x[i] + hc[i] * x[i + 1];
    y[i + 1] = hc[i] * x[i] + hh[i + 1] * x[i + 1];
  }
  PetscCall(VecRestoreArray(out, &y));
  PetscCall(VecRestoreArrayRead(in, &x));
  PetscCall(VecRestoreArrayRead(c->h0Cross, &hc));
  PetscCall(VecRestoreArrayRead(h, &hh));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Objective, gradient and data RMS at X (LbfgsProblem.objgrad).
 *
 * F = sum_f phi_f / Ndata + the regularization term (assembleGradient), data RMS = sqrt(sum |W (dObs - d)|^2 / Ndata) and
 * misfit RMS = sqrt(sum_f phi_f / Ndata), with Ndata = 2 x the observed values that are not
 * missing (real and imaginary parts). The two RMS are equal for the L2 misfit.
 * Called by every team; G is the gradient in team 0.
 *
 * @param[in]  ctx   InversionContext.
 * @param[in]  X     Log-perturbation iterate.
 * @param[out] F     Objective.
 * @param[out] G     Gradient.
 * @param[out] rms   Data RMS and misfit RMS.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode inversionObjGrad(void *ctx, Vec X, PetscReal *F, Vec G, PetscReal rms[2]) {
  PetscFunctionBeginUser;
  InversionContext *c       = (InversionContext *)ctx;
  const PetscInt    numData = c->numData;
  PetscReal         misfit, chi2, regTerm = 0.0;
  PetscInt          numParams;

  c->numEvals++;
  traceEvent(TRACE_TYPE_EVALUATION, (unsigned long long)c->numEvals);

  PetscCall(evaluateDataTerm(c, X, G, &misfit, &chi2));

  PetscCall(VecGetSize(X, &numParams));
  PetscCall(assembleGradient(c, X, numParams, G, &regTerm));
  *F     = misfit / (PetscReal)numData + regTerm;
  rms[0] = PetscSqrtReal(chi2 / (PetscReal)numData);
  rms[1] = (c->imParams->huber > 0.0) ? PetscSqrtReal(misfit / (PetscReal)numData) : rms[0];

  c->allRms[c->numEvals - 1] = rms[0];
  c->lastRms                 = rms[0];
  c->lastRegTerm             = regTerm;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief inversionObjGrad of team 0 under L-BFGS, the other teams joining on TEAMS_EVAL (LbfgsProblem.objgrad).
 *
 * @param[in]  ctx  InversionContext.
 * @param[in]  X    Log-perturbation iterate.
 * @param[out] F    Objective.
 * @param[out] G    Gradient.
 * @param[out] rms  Data RMS and misfit RMS.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode lbfgsObjGrad(void *ctx, Vec X, PetscReal *F, Vec G, PetscReal rms[2]) {
  PetscFunctionBeginUser;
  if (petgemTeams()->numTeams > 1) PetscCall(sendTeamsCommand(TEAMS_EVAL));
  PetscCall(inversionObjGrad(ctx, X, F, G, rms));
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
 * @param[in] iter       Iteration (0 = starting model).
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

  if (c->dPreAccepted)
    PetscCall(PetscArraycpy(c->dPreAccepted, c->dPreEval, c->problem->data.numComponents * c->numFreqs * c->Q->numReceivers));
  c->rmsAccepted = c->lastRms;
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
 * @brief Predicted data of entry k at its interpolated fields into dPre (rank 0).
 *
 * @param[in,out] c       Inversion context.
 * @param[in]     k       Entry.
 * @param[in]     toZero  Scatter of c->dPre to preAll on rank 0.
 * @param[in,out] preAll  Work Vec of the scatter.
 * @param[in,out] dPre    Predicted data, numComponents x numFreqs x numReceivers (rank 0).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode storePrediction(InversionContext *c, PetscInt k, VecScatter toZero, Vec preAll, PetscScalar *dPre) {
  PetscFunctionBeginUser;
  const InversionDataFunctional *data         = &c->problem->data;
  const PetscInt                 numReceivers = c->Q->numReceivers;
  PetscMPIInt                    rank;

  PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)c->dm), &rank));
  for (PetscInt i = 0; i < data->numComponents; i++) {
    PetscCall(data->predicted(data->ctx, c, k, i));
    PetscCall(VecScatterBegin(toZero, c->dPre, preAll, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(toZero, c->dPre, preAll, INSERT_VALUES, SCATTER_FORWARD));
    if (rank == 0) {
      const PetscScalar *p;
      PetscCall(VecGetArrayRead(preAll, &p));
      PetscCall(PetscArraycpy(&dPre[(i * c->numFreqs + k) * numReceivers], p, numReceivers));
      PetscCall(VecRestoreArrayRead(preAll, &p));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Misfit and predicted data of entry k at its interpolated fields.
 */
PetscErrorCode collectPrediction(InversionContext *c, PetscInt k, VecScatter toZero, Vec preAll, PetscScalar *dPre, PetscReal *chi2) {
  PetscFunctionBeginUser;
  const InversionDataFunctional *data = &c->problem->data;
  PetscReal                      m, x2;

  traceBeginOperation(TRACE_OP_MISFIT);
  PetscCall(data->misfit(data->ctx, c, k, PETSC_FALSE, &m, &x2));
  traceEndOperation();
  *chi2 += x2;
  PetscCall(storePrediction(c, k, toZero, preAll, dPre));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Fitted components at the receivers for the current conductivity, one forward solve of every right-hand side per frequency.
 *
 * @param[in,out] c     Inversion context (conductivity holds the model).
 * Every team solves its tasks; the data of all teams are summed in team 0.
 *
 * @param[out]    dPre  Predicted data, component-major numComponents x numFreqs x numReceivers, on rank 0 (NULL elsewhere; caller frees);
 *                      complete in team 0.
 * @param[out]    rms   Data RMS of dPre against the observed data.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode predictData(InversionContext *c, PetscScalar **dPre, PetscReal *rms) {
  PetscFunctionBeginUser;
  const InversionDataFunctional *data = &c->problem->data;
  PetscReal                      chi2 = 0.0;
  PetscMPIInt                    rank;
  VecScatter                     toZero;
  Vec                            preAll;
  KSPConvergedReason             reason;
  PetscLogDouble                 tWait, t0;

  PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)c->dm), &rank));
  *dPre = NULL;
  if (rank == 0) PetscCall(PetscCalloc1(data->numComponents * c->numFreqs * c->Q->numReceivers, dPre));
  PetscCall(refillOperatorData(c));
  PetscCall(VecScatterCreateToZero(c->dPre, &toZero, &preAll));
  PetscCall(beginTaskRound(c));
  for (;;) {
    PetscInt t;

    PetscCall(nextTask(c, &t));
    if (t < 0) break;
    for (PetscInt j = c->tasks[t].first; j < c->tasks[t].first + c->tasks[t].count; j++) {
      const PetscInt k = c->order[j];
      PetscInt       its, numRhs;

      traceEvent(TRACE_TYPE_FREQUENCY, (unsigned long long)(k + 1));
      PetscCall(PetscTime(&t0));
      PetscCall(formFrequencyOperator(c, k));
      PetscCall(addElapsed(t0, &c->tAssembly));
      PetscCall(PetscTime(&t0));
      traceBeginOperation(TRACE_OP_SOLVER_SETUP);
      PetscCall(KSPSetUp(c->ksp));
      traceEndOperation();
      traceBeginOperation(TRACE_OP_FORWARD_SOLVE);
      PetscCall(KSPMatSolve(c->ksp, c->B[k], c->X));
      traceEndOperation();
      PetscCall(addElapsed(t0, &c->tSolver));
      PetscCall(KSPGetIterationNumber(c->ksp, &its));
      PetscCall(MatGetSize(c->B[k], NULL, &numRhs));
      traceEvent(TRACE_TYPE_KSP_ITS, (unsigned long long)its);
      traceEvent(TRACE_TYPE_NUM_RHS, (unsigned long long)numRhs);
      PetscCall(KSPGetConvergedReason(c->ksp, &reason));
      if (reason < 0 && c->failReason == 0) c->failReason = reason;
      PetscCall(interpolateFields(c, k));
      PetscCall(collectPrediction(c, k, toZero, preAll, *dPre, &chi2));
    }
  }
  PetscCall(VecScatterDestroy(&toZero));
  PetscCall(VecDestroy(&preAll));
  PetscCall(PetscTime(&tWait));
  traceBeginOperation(TRACE_OP_TEAM_EXCHANGE);
  PetscCall(sumOverTeams(&chi2, 1));
  PetscCall(reducePrediction(c, *dPre));
  traceEndOperation();
  PetscCall(addElapsed(tWait, &c->tTeamWait));
  *rms = PetscSqrtReal(chi2 / (PetscReal)c->numData);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Perturbs the conductivity along a direction in log(rho).
 *
 * Multiplies the three conductivity components of every local cell of sigma0 by
 * exp(-eps dir), that is log(rho) += eps dir. With IM_VTI, sigma_x and sigma_y
 * follow the first value of the cell and sigma_z the second.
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
  const PetscInt     nc = imModelComponents(c->imParams);
  PetscSection       sec;
  const PetscScalar *s0, *dir;
  PetscScalar       *s;

  PetscCall(DMGetLocalSection(c->dmConductivity, &sec));
  PetscCall(VecGetArrayRead(sigma0, &s0));
  PetscCall(VecGetArrayRead(dirLocal, &dir));
  PetscCall(VecGetArray(c->conductivity, &s));
  for (PetscInt i = c->grid.cellStart; i < c->grid.cellEnd; i++) {
    const PetscInt li = nc * (i - c->grid.cellStart);
    PetscInt       off;
    PetscCall(PetscSectionGetOffset(sec, i, &off));
    for (PetscInt j = 0; j < 3; j++) s[off + j] = s0[off + j] * PetscExpReal(-eps * PetscRealPart(dir[(j == 2) ? li + nc - 1 : li]));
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
 * @brief Direction of the derivative checks in log(rho).
 *
 * dir = mask (1 + sin(x/L + 2y/L + 3z/L)) / 2 and, for log(rho_v) with IM_VTI,
 * mask (1 + cos(3x/L - y/L + 2z/L)) / 2, at the cell centroid, L = 1 km and
 * mask 0 at the fixed cells.
 *
 * @param[in]  c          Inversion context.
 * @param[out] dirLocal   Direction, local Vec of the inversion DM.
 * @param[out] dirGlobal  Direction, global Vec of the inversion DM.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode checkDirection(InversionContext *c, Vec dirLocal, Vec dirGlobal) {
  PetscFunctionBeginUser;
  PetscScalar       *dir;
  const PetscScalar *mask;

  PetscCall(VecGetArray(dirLocal, &dir));
  PetscCall(VecGetArrayRead(c->notFixedMaskLocal, &mask));
  for (PetscInt i = c->grid.cellStart; i < c->grid.cellEnd; i++) {
    const PetscInt   nc = imModelComponents(c->imParams), li = nc * (i - c->grid.cellStart);
    const PetscReal *x;
    Cell             cell;
    PetscCall(extractCellCoordinates(c->dm, i, &cell));
    PetscCall(computeCellCentroid(&cell));
    x       = cell.centroid;
    dir[li] = PetscRealPart(mask[li]) * 0.5 * (1.0 + PetscSinReal((x[0] + 2.0 * x[1] + 3.0 * x[2]) / 1000.0));
    if (nc == 2) dir[li + 1] = PetscRealPart(mask[li + 1]) * 0.5 * (1.0 + PetscCosReal((3.0 * x[0] - x[1] + 2.0 * x[2]) / 1000.0));
  }
  PetscCall(VecRestoreArrayRead(c->notFixedMaskLocal, &mask));
  PetscCall(VecRestoreArray(dirLocal, &dir));
  PetscCall(VecZeroEntries(dirGlobal));
  PetscCall(DMLocalToGlobal(c->dmInversion, dirLocal, INSERT_VALUES, dirGlobal));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Compares the adjoint derivative of the data misfit with central differences.
 *
 * The direction perturbs log(rho) of the cells that are not fixed by a smooth
 * function of the centroid; with IM_VTI, log(rho_v) by a second one. The model
 * smoothing is not applied. A second
 * table compares the gradient that L-BFGS receives, with respect to X at
 * X = dir/2, with central differences of the objective along the same
 * direction; it includes the model smoother and the regularization. Every
 * team runs it on its tasks; team 0 writes the results.
 *
 * @param[in,out] c  Inversion context (conductivity holds the starting model, restored on exit).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode runGradientCheck(InversionContext *c) {
  PetscFunctionBeginUser;
  const PetscReal *eps  = c->imParams->checkSteps;
  const PetscInt   n    = c->imParams->numCheckSteps;
  MPI_Comm         comm = PetscObjectComm((PetscObject)c->dm);
  PetscReal        fd[IM_MAX_GRADIENT_CHECK_STEPS], adj[IM_MAX_GRADIENT_CHECK_STEPS], m0, mPlus, mMinus, chi2;
  PetscReal        fdObj[IM_MAX_GRADIENT_CHECK_STEPS], gradObj[IM_MAX_GRADIENT_CHECK_STEPS], f0, fPlus, fMinus, rms[2];
  PetscScalar      dot;
  Vec              sigma0, dirLocal, dirGlobal, gLocal, gGlobal, xBase, xTrial, gTrial;

  PetscCall(VecDuplicate(c->conductivity, &sigma0));
  PetscCall(VecCopy(c->conductivity, sigma0));
  PetscCall(DMCreateLocalVector(c->dmInversion, &dirLocal));
  PetscCall(DMCreateGlobalVector(c->dmInversion, &dirGlobal));
  PetscCall(VecDuplicate(dirLocal, &gLocal));
  PetscCall(VecDuplicate(dirGlobal, &gGlobal));

  PetscCall(checkDirection(c, dirLocal, dirGlobal));

  /* Adjoint: d misfit / d log(rho) = -sigma d misfit / d sigma */
  PetscCall(evaluateMisfit(c, &m0, &chi2));
  PetscCall(VecCopy(c->DfDm, gLocal));
  PetscCall(applyLogRhoChainRule(c, gLocal));
  PetscCall(VecZeroEntries(gGlobal));
  PetscCall(DMLocalToGlobal(c->dmInversion, gLocal, ADD_VALUES, gGlobal));
  PetscCall(VecDot(gGlobal, dirGlobal, &dot));
  {
    PetscReal v[2] = {m0, PetscRealPart(dot)};
    PetscCall(sumOverTeams(v, 2));
    m0  = v[0];
    dot = v[1];
  }

  PetscCall(logSection(comm, "Gradient check"));
  PetscCall(logKvStr(comm, "Data misfit", formatReal(m0)));
  PetscCall(PetscPrintf(comm, "   %10s %16s %16s %12s\n", "eps", "central diff.", "adjoint", "rel. error"));
  for (PetscInt j = 0; j < n; j++) {
    PetscCall(perturbConductivity(c, sigma0, dirLocal, eps[j]));
    PetscCall(evaluateMisfit(c, &mPlus, &chi2));
    PetscCall(sumOverTeams(&mPlus, 1));
    PetscCall(perturbConductivity(c, sigma0, dirLocal, -eps[j]));
    PetscCall(evaluateMisfit(c, &mMinus, &chi2));
    PetscCall(sumOverTeams(&mMinus, 1));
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
  PetscCall(inversionObjGrad(c, xBase, &f0, gGlobal, rms));
  PetscCall(VecDot(gGlobal, dirGlobal, &dot));
  PetscCall(logSection(comm, "Objective gradient check"));
  PetscCall(logKvStr(comm, "Objective at dir/2", formatReal(f0)));
  PetscCall(PetscPrintf(comm, "   %10s %16s %16s %12s\n", "eps", "central diff.", "gradient", "rel. error"));
  for (PetscInt j = 0; j < n; j++) {
    PetscCall(VecWAXPY(xTrial, eps[j], dirGlobal, xBase));
    PetscCall(inversionObjGrad(c, xTrial, &fPlus, gTrial, rms));
    PetscCall(VecWAXPY(xTrial, -eps[j], dirGlobal, xBase));
    PetscCall(inversionObjGrad(c, xTrial, &fMinus, gTrial, rms));
    fdObj[j]   = (fPlus - fMinus) / (2.0 * eps[j]);
    gradObj[j] = PetscRealPart(dot);
    PetscCall(logGradientCheckRow(comm, eps[j], fdObj[j], gradObj[j]));
  }
  PetscCall(VecCopy(sigma0, c->conductivity));
  if (petgemTeams()->teamId == 0) PetscCall(writeGradientCheck(c->imParams, c->problem, comm, eps, fd, adj, fdObj, gradObj, n));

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
 * @brief Checks the Jacobian against the adjoint gradient and central differences.
 *
 * Adjoint: the gradient in log(rho) of the misfit under the adjoint sources
 * W z of the first probe (imAdjointFactor), -2 Re(T z), from one forward and
 * one adjoint solve per right-hand side and frequency, against T z.
 * Differences: J dir against W (d(+eps) - d(-eps)) / (2 eps), with the
 * predicted data at log(rho) +- eps dir (checkDirection), for every step of
 * -im_gradient_check_eps. Every team runs it on its tasks; the errors
 * are those of team 0.
 *
 * @param[in,out] c             Inversion context (conductivity holds the model, restored on exit).
 * @param[in]     J             Jacobian at the model.
 * @param[out]    adjointError  ||-2 Re(T z) - g|| / ||g||.
 * @param[out]    fdError       ||J dir - fd|| / ||fd|| per step (rank 0).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode runJacobianCheck(InversionContext *c, const ImJacobian *J, PetscReal *adjointError, PetscReal fdError[]) {
  PetscFunctionBeginUser;
  const PetscReal *eps  = c->imParams->checkSteps;
  const PetscInt   n    = c->imParams->numCheckSteps;
  const PetscInt   nr   = c->Q->numReceivers;
  MPI_Comm         comm = PetscObjectComm((PetscObject)c->dm);
  PetscMPIInt      rank;
  PetscReal        norm, diff;
  PetscInt         start, end;
  PetscScalar     *a, *dPlus, *dMinus;
  Vec              z, gJ, gProbe, sigma0, dirLocal, dirGlobal, u0;
  VecScatter       toZero;

  PetscCallMPI(MPI_Comm_rank(comm, &rank));

  /* Adjoint gradient of the first probe */
  PetscCall(refillOperatorData(c));
  PetscCall(VecZeroEntries(c->DfDm));
  PetscCall(beginTaskRound(c));
  for (;;) {
    PetscInt t;

    PetscCall(nextTask(c, &t));
    if (t < 0) break;
    for (PetscInt j = c->tasks[t].first; j < c->tasks[t].first + c->tasks[t].count; j++) {
      const PetscInt k = c->order[j];
      PetscReal      misfit, chi2;

      PetscCall(forwardFrequency(c, k));
      c->probe = 1;
      PetscCall(adjointSources(c, k, &misfit, &chi2));
      c->probe = 0;
      PetscCall(adjointFrequency(c, k));
    }
  }
  PetscCall(applyLogRhoChainRule(c, c->DfDm));
  PetscCall(VecPointwiseMult(c->DfDm, c->DfDm, c->notFixedMaskLocal));
  PetscCall(DMCreateGlobalVector(c->dmInversion, &gProbe));
  PetscCall(VecZeroEntries(gProbe));
  PetscCall(DMLocalToGlobal(c->dmInversion, c->DfDm, ADD_VALUES, gProbe));
  PetscCall(reduceToTeamZero(c, gProbe));

  /* -2 Re(T z), z_j = s(2 j') + i s(2 j' + 1) with j' = i numReceivers + r the index of the datum in its frequency */
  PetscCall(MatCreateVecs(J->T, &z, &gJ));
  PetscCall(VecGetOwnershipRange(z, &start, &end));
  PetscCall(VecGetArray(z, &a));
  for (PetscInt j = start; j < end; j++) {
    const PetscInt i = j / (c->numFreqs * nr), k = (j / nr) % c->numFreqs, r = j % nr, jj = i * nr + r;
    a[j - start] = imProbeSign(0, k, 2 * jj) + PETSC_i * imProbeSign(0, k, 2 * jj + 1);
  }
  PetscCall(VecRestoreArray(z, &a));
  PetscCall(MatMult(J->T, z, gJ));
  PetscCall(VecRealPart(gJ));
  PetscCall(VecScale(gJ, -2.0));
  PetscCall(VecNorm(gProbe, NORM_2, &norm));
  PetscCall(VecAXPY(gJ, -1.0, gProbe));
  PetscCall(VecNorm(gJ, NORM_2, &diff));
  *adjointError = diff / PetscMax(norm, PETSC_SMALL);
  PetscCall(logSection(comm, "Jacobian check"));
  PetscCall(logKvf(comm, "Adjoint gradient", "%.3e relative error (probe sources)", (double)*adjointError));

  /* J dir against central differences of the weighted predicted data */
  PetscCall(VecDuplicate(c->conductivity, &sigma0));
  PetscCall(VecCopy(c->conductivity, sigma0));
  PetscCall(DMCreateLocalVector(c->dmInversion, &dirLocal));
  PetscCall(DMCreateGlobalVector(c->dmInversion, &dirGlobal));
  PetscCall(checkDirection(c, dirLocal, dirGlobal));
  PetscCall(MatMultTranspose(J->T, dirGlobal, z));
  PetscCall(VecScatterCreateToZero(z, &toZero, &u0));
  PetscCall(VecScatterBegin(toZero, z, u0, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(toZero, z, u0, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(PetscPrintf(comm, "   %10s %16s %12s\n", "eps", "|W dd|/(2 eps)", "rel. error"));
  for (PetscInt s = 0; s < n; s++) {
    PetscReal rms;

    PetscCall(perturbConductivity(c, sigma0, dirLocal, eps[s]));
    PetscCall(predictData(c, &dPlus, &rms));
    PetscCall(perturbConductivity(c, sigma0, dirLocal, -eps[s]));
    PetscCall(predictData(c, &dMinus, &rms));
    fdError[s] = 0.0;
    if (rank == 0) {
      const PetscScalar *jv;
      PetscReal          nfd = 0.0, nd = 0.0;

      PetscCall(VecGetArrayRead(u0, &jv));
      for (PetscInt j = 0; j < J->numData; j++) {
        const PetscScalar fd = J->W[j] * (dPlus[j] - dMinus[j]) / (2.0 * eps[s]);
        nfd += PetscRealPart(fd * PetscConj(fd));
        nd += PetscRealPart((jv[j] - fd) * PetscConj(jv[j] - fd));
      }
      PetscCall(VecRestoreArrayRead(u0, &jv));
      fdError[s] = PetscSqrtReal(nd / PetscMax(nfd, PETSC_SMALL));
      PetscCall(PetscPrintf(PETSC_COMM_SELF, "   %10.1e %16.8e %12.3e\n", (double)eps[s], (double)PetscSqrtReal(nfd), (double)fdError[s]));
    }
    PetscCall(PetscFree(dPlus));
    PetscCall(PetscFree(dMinus));
  }
  PetscCall(VecCopy(sigma0, c->conductivity));
  PetscCall(refillOperatorData(c));

  PetscCall(VecScatterDestroy(&toZero));
  PetscCall(VecDestroy(&u0));
  PetscCall(VecDestroy(&z));
  PetscCall(VecDestroy(&gJ));
  PetscCall(VecDestroy(&gProbe));
  PetscCall(VecDestroy(&sigma0));
  PetscCall(VecDestroy(&dirLocal));
  PetscCall(VecDestroy(&dirGlobal));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Jacobian of the data at X, its sensitivity and the check, written instead of the inversion.
 *
 * Writes the HDF5 products (writeJacobianResults) and
 * {output_dir}/{output_filename}_sensitivity.pvtu with rho (rho_v) and the
 * sensitivity (sensitivity_v) of every cell. Every team computes the
 * Jacobian of its tasks; team 0 computes the sensitivity and the posterior
 * and writes the results.
 *
 * @param[in,out] c      Inversion context.
 * @param[in]     X      Model (0 or the -im_restart model).
 * @param[in]     t0     Start time of the inversion (PetscTime).
 * @param[in,out] stats  Inversion statistics.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode runJacobian(InversionContext *c, Vec X, PetscLogDouble t0, InversionStats *stats) {
  PetscFunctionBeginUser;
  const ImParams *imParams = c->imParams;
  const PetscInt  nc       = imModelComponents(imParams);
  const PetscInt  numCells = c->grid.cellEnd - c->grid.cellStart;
  MPI_Comm        comm     = PetscObjectComm((PetscObject)c->dm);
  const PetscInt  numSteps = imParams->jacobianCheck ? imParams->numCheckSteps : 0;
  PetscReal       rmsPre, adjointError = -1.0, fdError[IM_MAX_GRADIENT_CHECK_STEPS];
  PetscLogDouble  t1, t2, t3;
  PetscScalar    *dPre;
  ImJacobian      J;
  ImPosterior     post;
  Vec             sens = NULL;

  PetscCall(PetscTime(&t1));
  traceBeginStep(TRACE_STEP_JACOBIAN);
  PetscCall(PetscMemzero(&post, sizeof(post)));
  {
    PetscInt  numData;
    PetscReal bytes;
    PetscCall(checkJacobianMemory(c, &numData, &bytes));
    if (imParams->posterior) PetscCall(checkPosteriorInputs(c, numData, bytes));
  }
  PetscCall(applyLogToSigma(c->dmInversion, c->dmConductivity, X, c->X0, c->conductivity, &c->grid, c->graph));
  PetscCall(computeJacobian(c, &J, &dPre, &rmsPre));
  PetscCall(logJacobian(c, &J));
  PetscCall(logKvf(comm, "RMS of predicted data", "%.4f", (double)rmsPre));
  if (imParams->jacobianCheck) PetscCall(runJacobianCheck(c, &J, &adjointError, fdError));
  traceEndStep();
  if (petgemTeams()->teamId != 0) {
    PetscCall(PetscTime(&t2));
  } else {
    traceBeginStep(TRACE_STEP_POSTERIOR);
    PetscCall(DMCreateGlobalVector(c->dmInversion, &sens));
    PetscCall(jacobianSensitivity(&J, sens));
    if (imParams->posterior) {
      PetscCall(computePosterior(c, &J, &post));
      PetscCall(logPosterior(c, &J, &post));
    }
    traceEndStep();
    PetscCall(PetscTime(&t2));

    traceBeginStep(TRACE_STEP_OUTPUT_FILE);

    PetscCall(writeJacobianResults(c, &J, X, sens, dPre, rmsPre, adjointError, imParams->checkSteps, fdError, numSteps,
                                   imParams->posterior ? &post : NULL));
    {
      typedef char FieldName[32];
      /* Fields of the VTU: rho, sensitivity [, prior_std, posterior_std, mode_i, psf_p], each with _v in VTI */
      const PetscInt     numModes  = imParams->posterior ? imParams->posteriorModes : 0;
      const PetscInt     numPsf    = imParams->posterior ? imParams->numPsfPoints : 0;
      const PetscInt     numVecs   = imParams->posterior ? 4 : 2;
      const PetscInt     numFields = nc * (numVecs + numModes + numPsf);
      const char        *base[4]   = {"rho", "sensitivity", "prior_std", "posterior_std"};
      Vec                vecs[4]   = {NULL, sens, NULL, NULL};
      FieldName         *nameBuf;
      const char       **names;
      PetscReal        **fields;
      PetscSection       sec;
      const PetscScalar *sigma;
      char               stem[PETSC_MAX_PATH_LEN];
      PetscInt           f = 0;

      if (imParams->posterior) {
        vecs[2] = post.priorStd;
        vecs[3] = post.posteriorStd;
      }
      PetscCall(PetscMalloc3(numFields, &nameBuf, numFields, &names, numFields, &fields));
      for (PetscInt i = 0; i < numFields; i++) {
        PetscCall(PetscMalloc1(numCells, &fields[i]));
        names[i] = nameBuf[i];
      }
      PetscCall(DMGetLocalSection(c->dmConductivity, &sec));
      PetscCall(VecGetArrayRead(c->conductivity, &sigma));
      for (PetscInt v = 0; v < nc; v++) {
        PetscCall(PetscSNPrintf(nameBuf[f], 32, "rho%s", v ? "_v" : ""));
        for (PetscInt i = c->grid.cellStart; i < c->grid.cellEnd; i++) {
          PetscInt off;
          PetscCall(PetscSectionGetOffset(sec, i, &off));
          fields[f][i - c->grid.cellStart] = 1.0 / PetscRealPart(sigma[off + 2 * v]);
        }
        f++;
      }
      PetscCall(VecRestoreArrayRead(c->conductivity, &sigma));
      for (PetscInt q = 1; q < numVecs; q++) {
        const PetscScalar *a;
        PetscCall(VecGetArrayRead(vecs[q], &a));
        for (PetscInt v = 0; v < nc; v++, f++) {
          PetscCall(PetscSNPrintf(nameBuf[f], 32, "%s%s", base[q], v ? "_v" : ""));
          for (PetscInt e = 0; e < numCells; e++) fields[f][e] = PetscRealPart(a[nc * e + v]);
        }
        PetscCall(VecRestoreArrayRead(vecs[q], &a));
      }
      for (PetscInt m = 0; m < numModes + numPsf; m++) {
        const PetscBool    isMode = (PetscBool)(m < numModes);
        Mat                A      = isMode ? post.modes : post.psf;
        const PetscScalar *a;
        PetscInt           lda;

        PetscCall(MatDenseGetLDA(A, &lda));
        PetscCall(MatDenseGetArrayRead(A, &a));
        for (PetscInt v = 0; v < nc; v++, f++) {
          /* Mode i: component v of column i; PSF of point p: response of component v to a spike in component v */
          const PetscInt col = isMode ? m : (m - numModes) * nc + v;
          PetscCall(PetscSNPrintf(nameBuf[f], 32, "%s_%" PetscInt_FMT "%s", isMode ? "mode" : "psf", (isMode ? m : m - numModes) + 1,
                                  v ? "_v" : ""));
          for (PetscInt e = 0; e < numCells; e++) fields[f][e] = PetscRealPart(a[(PetscCount)col * lda + nc * e + v]);
        }
        PetscCall(MatDenseRestoreArrayRead(A, &a));
      }
      PetscCall(PetscSNPrintf(stem, sizeof(stem), "%s_sensitivity", imParams->common.outputFilename));
      PetscCall(writeCellFieldsVtu(c, imParams->common.outputDirectory, stem, numFields, names, (const PetscReal *const *)fields));
      for (PetscInt i = 0; i < numFields; i++) PetscCall(PetscFree(fields[i]));
      PetscCall(PetscFree3(nameBuf, names, fields));
    }
    traceEndStep();
  }
  PetscCall(PetscTime(&t3));

  PetscCall(PetscFree(dPre));
  PetscCall(VecDestroy(&sens));
  if (imParams->posterior && petgemTeams()->teamId == 0) PetscCall(destroyPosterior(&post));
  PetscCall(destroyJacobian(&J));
  stats->tSetup    = t1 - t0;
  stats->tAssembly = c->tAssembly;
  stats->tSolver   = c->tSolver;
  stats->tGradient = PetscMax(0.0, (t2 - t1) - c->tAssembly - c->tSolver - c->tTeamWait);
  stats->tTeamWait = c->tTeamWait;
  stats->tOutput   = t3 - t2;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Starting model X0 = log(1 / sigma_x) per cell, and log(1 / sigma_z) with IM_VTI.
 *
 * The starting conductivity must have sigma_x = sigma_y = sigma_z in every
 * cell (IM_ISOTROPIC) or sigma_x = sigma_y (IM_VTI).
 *
 * @param[in]  imParams        Inversion parameters (anisotropy).
 * @param[in]  dmInversion     DM of the inversion model.
 * @param[in]  dmConductivity  DM carrying the conductivity field.
 * @param[in]  conductivity    Per-cell conductivity.
 * @param[in]  grid            Grid (local cell range).
 * @param[out] X0              Starting model.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode initialLogResistivity(const ImParams *imParams, DM dmInversion, DM dmConductivity, Vec conductivity, const Grid *grid,
                                            Vec X0) {
  PetscFunctionBeginUser;
  const PetscInt     nc   = imModelComponents(imParams);
  MPI_Comm           comm = PetscObjectComm((PetscObject)dmInversion);
  PetscSection       sec;
  const PetscScalar *sigma;
  PetscScalar       *x0;
  PetscInt           bad = 0;
  Vec                local;

  PetscCall(DMCreateLocalVector(dmInversion, &local));
  PetscCall(DMGetLocalSection(dmConductivity, &sec));
  PetscCall(VecGetArrayRead(conductivity, &sigma));
  PetscCall(VecGetArray(local, &x0));
  for (PetscInt i = grid->cellStart; i < grid->cellEnd; i++) {
    const PetscInt li = nc * (i - grid->cellStart);
    PetscReal      s[NUM_CONDUCTIVITY_COMPONENTS];
    PetscInt       off;
    PetscCall(PetscSectionGetOffset(sec, i, &off));
    for (PetscInt j = 0; j < NUM_CONDUCTIVITY_COMPONENTS; j++) s[j] = PetscRealPart(sigma[off + j]);
    if (PetscAbsReal(s[1] - s[0]) > IM_ISOTROPY_RTOL * s[0] || (nc == 1 && PetscAbsReal(s[2] - s[0]) > IM_ISOTROPY_RTOL * s[0])) bad++;
    x0[li] = PetscLogReal(1.0 / s[0]);
    if (nc == 2) x0[li + 1] = PetscLogReal(1.0 / s[2]);
  }
  PetscCall(VecRestoreArray(local, &x0));
  PetscCall(VecRestoreArrayRead(conductivity, &sigma));
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPIU_INT, MPI_SUM, comm));
  PetscCheck(bad == 0 || nc == 2, comm, PETSC_ERR_ARG_WRONG,
             "%" PetscInt_FMT " cells of the starting model have sigma_x, sigma_y, sigma_z not all equal; use -im_anisotropy vti", bad);
  PetscCheck(bad == 0, comm, PETSC_ERR_ARG_WRONG,
             "%" PetscInt_FMT " cells of the starting model have sigma_x != sigma_y; -im_anisotropy vti needs sigma_x = sigma_y", bad);
  PetscCall(DMLocalToGlobal(dmInversion, local, INSERT_VALUES, X0));
  PetscCall(VecDestroy(&local));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Records the solver name and the number of right-hand sides.
 *
 * @param[in]     ctx    Inversion context.
 * @param[in,out] stats  Inversion statistics; solver and numRhs are set here.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode recordSolveSetup(const InversionContext *ctx, InversionStats *stats) {
  PetscFunctionBeginUser;
  PetscCall(getSolverName(ctx->ksp, stats->solver, sizeof(stats->solver)));
  stats->numRhs = ctx->numFreqs * ctx->numColumns;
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
  LbfgsResult     result;

  {
    const LbfgsProblem problem = {.objgrad = lbfgsObjGrad,
                                  .monitor = inversionMonitor,
                                  .precond = (imParams->precondProbes > 0) ? estimateHessianDiagonal : NULL,
                                  .applyH0 = (c->h0Cross != NULL) ? applyBlockH0 : NULL,
                                  .ctx     = c};
    const LbfgsOptions opts    = {.memory         = imParams->lbfgsMemory,
                                  .maxIter        = imParams->maxIter,
                                  .gtol           = imParams->gtol,
                                  .rmsTol         = imParams->rmsTol,
                                  .rmsRelTol      = imParams->rmsRelTol,
                                  .rmsStallWindow = imParams->rmsStallWindow,
                                  .precondRefresh = imParams->precondRefresh};
    PetscCall(logSection(comm, "L-BFGS optimization"));
    PetscCall(PetscTime(&t1));
    c->tRow = t1;
    PetscCall(lbfgsOptimize(&problem, &opts, X, &result));
    if (petgemTeams()->numTeams > 1) PetscCall(sendTeamsCommand(TEAMS_STOP));
    PetscCall(PetscTime(&t2));
  }
  const PetscLogDouble tOutputLoop = c->tOutput;

  /* Model of the last accepted X (a failed line search leaves the rejected trial in conductivity) */
  traceBeginStep(TRACE_STEP_OUTPUT_FILE);
  PetscCall(applyLogToSigma(c->dmInversion, c->dmConductivity, X, c->X0, c->conductivity, &c->grid, c->graph));
  if (imParams->snapshotInterval > 0 && (c->acceptedIter == 0 || c->acceptedIter % imParams->snapshotInterval != 0)) {
    PetscCall(writeInversionSnapshotVtu(c, c->acceptedIter));
    c->numSnapshots++;
  }
  PetscCall(logKvf(comm, "RMS of predicted data", "%.4f", (double)c->rmsAccepted));
  PetscCall(writeInversionResults(imParams, c->problem, c->dmConductivity, c->conductivity, X, c->cellIndex, c->allRms, result.numIters,
                                  result.numEvals, LbfgsReasons[result.reason], c->gradNorms, c->acceptedIter + 1, c->dPreAccepted,
                                  c->Q->numReceivers, c->rmsAccepted, c->hessDiag));
  traceEndStep();
  PetscCall(PetscTime(&t3));

  stats->tSetup    = t1 - t0;
  stats->tAssembly = c->tAssembly;
  stats->tSolver   = c->tSolver;
  stats->tGradient = PetscMax(0.0, (t2 - t1) - c->tAssembly - c->tSolver - c->tTeamWait - tOutputLoop);
  stats->tTeamWait = c->tTeamWait;
  stats->tOutput   = tOutputLoop + (t3 - t2);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Inversion driver shared by the inverse kernels.
 *
 * Builds the smoothing graph, receiver operators, observed data, inversion
 * DM and workspace, runs L-BFGS from X = 0 (or the -im_restart model) and writes the HDF5
 * results, or with -im_gradient_check runs the gradient check instead. With
 * more than one team, team 0 runs L-BFGS and writes the results; the
 * other teams evaluate their tasks on its commands (serveTeamZero). Every
 * team runs the gradient check and the Jacobian on its tasks.
 */
PetscErrorCode runInversion(const ImParams *imParams, const InversionProblem *problem, const DM dm, const Grid *grid, Vec conductivity,
                            Vec materialsId, Vec receivers, InversionStats *stats) {
  PetscFunctionBeginUser;
  const PetgemTeams            *teams = petgemTeams();
  PetscLogDouble                t0, t1, t2;
  NeighborGraph                 graph;
  ReceiverInterpolationMatrices Q;
  DM                            dmConductivity, dmInversion;
  Vec                           X0, X, DfDm, maskGlobal, maskLocal;
  PetscReal                    *allRms, *gradNorms;

  PetscCall(PetscTime(&t0));
  traceBeginStep(TRACE_STEP_INV_SETUP);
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
  PetscCall(createCellDm(dmConductivity, imModelComponents(imParams), &dmInversion));

  PetscCall(DMCreateGlobalVector(dmInversion, &X0));
  PetscCall(DMCreateGlobalVector(dmInversion, &X));
  PetscCall(DMCreateLocalVector(dmInversion, &DfDm));
  PetscCall(initialLogResistivity(imParams, dmInversion, dmConductivity, conductivity, grid, X0));
  PetscCall(PetscObjectQuery((PetscObject)dm, PETGEM_CELL_INDEX, (PetscObject *)&ctx.cellIndex));
  PetscCheck(ctx.cellIndex, PetscObjectComm((PetscObject)dm), PETSC_ERR_ARG_WRONG, "The DM carries no bundle cell index (loadModelInputs)");
  PetscCall(VecZeroEntries(X));
  if (imParams->restartFile[0] != '\0' && teams->teamId == 0)
    PetscCall(loadRestartModel(imParams->restartFile, ctx.cellIndex, imModelComponents(imParams), X));
  if (teams->numTeams > 1) PetscCall(petgemTeamsCreateCellSf(teams, ctx.cellIndex, imModelComponents(imParams), &ctx.cellSF));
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

  if (imParams->precondProbes > 0 && !imParams->gradientCheck && !imParams->jacobian) {
    PetscCall(DMCreateGlobalVector(dmInversion, &ctx.hessDiag));
    if (imParams->anisotropy == IM_VTI) PetscCall(DMCreateGlobalVector(dmInversion, &ctx.h0Cross));
  }
  PetscCall(setupInversionWorkspace(&ctx));
  PetscCall(recordSolveSetup(&ctx, stats));
  if (problem->rhs.log) PetscCall(problem->rhs.log(problem->rhs.ctx, &ctx));
  traceEndStep();

  if (imParams->gradientCheck) {
    PetscCall(PetscTime(&t1));
    traceBeginStep(TRACE_STEP_GRADIENT_CHECK);
    PetscCall(runGradientCheck(&ctx));
    traceEndStep();
    PetscCall(PetscTime(&t2));
    stats->tSetup    = t1 - t0;
    stats->tAssembly = ctx.tAssembly;
    stats->tSolver   = ctx.tSolver;
    stats->tGradient = PetscMax(0.0, (t2 - t1) - ctx.tAssembly - ctx.tSolver - ctx.tTeamWait);
    stats->tTeamWait = ctx.tTeamWait;
    stats->tOutput   = 0.0;
  } else if (imParams->jacobian) {
    PetscCall(runJacobian(&ctx, X, t0, stats));
  } else if (teams->teamId != 0) {
    PetscCall(PetscTime(&t1));
    PetscCall(serveTeamZero(&ctx, X));
    PetscCall(PetscTime(&t2));
    stats->tSetup    = t1 - t0;
    stats->tAssembly = ctx.tAssembly;
    stats->tSolver   = ctx.tSolver;
    stats->tGradient = PetscMax(0.0, (t2 - t1) - ctx.tAssembly - ctx.tSolver - ctx.tTeamWait);
    stats->tTeamWait = ctx.tTeamWait;
    stats->tOutput   = 0.0;
  } else {
    PetscCall(runLbfgs(&ctx, X, t0, stats));
  }
  if (teams->numTeams > 1) PetscCall(reduceTeamStats(&ctx));
  stats->numSolves        = ctx.numSolves;
  stats->numOperators     = ctx.numOperators;
  stats->failReason       = ctx.failReason;
  stats->numSnapshots     = ctx.numSnapshots;
  stats->numPrecond       = ctx.numPrecond;
  stats->numPrecondSolves = ctx.numPrecondSolves;

  PetscCall(destroyInversionWorkspace(&ctx));
  PetscCall(PetscSFDestroy(&ctx.cellSF));
  PetscCall(VecDestroy(&ctx.hessDiag));
  PetscCall(VecDestroy(&ctx.h0Cross));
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
