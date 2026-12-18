/*
 * Filename: solver.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-02-03
 *
 * Description:
 * Linear solves of the Maxwell system: KSP setup, PCBDDC with the discrete
 * gradient, and the optional BDDC primal vertices.
 */

/* PETSc libraries */
#include <petscdmplex.h>
#include <petscksp.h>
#include <petscsys.h>
#include <petsctime.h>

/* PETGEM functions */
#include "assembly.h"
#include "common.h"
#include "io.h"
#include "solver.h"
#include "trace.h"

/**
 * @brief Cross-checks a primal index set against the operator.
 *
 * Compares |diag(A)| on the selected rows with |diag(A)| over all rows. The
 * conductivity enters the diagonal through the mass term, so the dofs of a
 * conductor have a larger diagonal. Prints a warning when the smallest selected
 * value is not above the general range.
 *
 * @param[in] A       Operator.
 * @param[in] primal  Primal index set, or NULL (no check).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode verifyPrimalIsAgainstOperator(Mat A, IS primal) {
  PetscFunctionBeginUser;
  if (!primal) PetscFunctionReturn(PETSC_SUCCESS);

  Vec                d;
  const PetscInt    *ix;
  const PetscScalar *da;
  PetscInt           n, lo, hi, nloc, nin = 0;
  PetscReal          selMin = PETSC_MAX_REAL, selMax = 0.0, allMin = PETSC_MAX_REAL, allMax = 0.0;

  PetscCall(MatCreateVecs(A, NULL, &d));
  PetscCall(MatGetDiagonal(A, d));
  PetscCall(VecGetOwnershipRange(d, &lo, &hi));
  PetscCall(VecGetLocalSize(d, &nloc));
  PetscCall(VecGetArrayRead(d, &da));

  for (PetscInt i = 0; i < nloc; ++i) {
    const PetscReal a = PetscAbsScalar(da[i]);
    allMin            = PetscMin(allMin, a);
    allMax            = PetscMax(allMax, a);
  }
  PetscCall(ISGetLocalSize(primal, &n));
  PetscCall(ISGetIndices(primal, &ix));
  for (PetscInt i = 0; i < n; ++i) {
    if (ix[i] < lo || ix[i] >= hi) continue; /* listed by its owner elsewhere */
    const PetscReal a = PetscAbsScalar(da[ix[i] - lo]);
    selMin            = PetscMin(selMin, a);
    selMax            = PetscMax(selMax, a);
    ++nin;
  }
  PetscCall(ISRestoreIndices(primal, &ix));
  PetscCall(VecRestoreArrayRead(d, &da));

  PetscReal rmin[2] = {selMin, allMin}, rmax[2] = {selMax, allMax};
  PetscInt  cnt[2] = {nin, n};
  PetscCall(MPIU_Allreduce(MPI_IN_PLACE, rmin, 2, MPIU_REAL, MPIU_MIN, PetscObjectComm((PetscObject)A)));
  PetscCall(MPIU_Allreduce(MPI_IN_PLACE, rmax, 2, MPIU_REAL, MPIU_MAX, PetscObjectComm((PetscObject)A)));
  PetscCall(MPIU_Allreduce(MPI_IN_PLACE, cnt, 2, MPIU_INT, MPI_SUM, PetscObjectComm((PetscObject)A)));

  PetscCall(PetscPrintf(PetscObjectComm((PetscObject)A),
                        "   BDDC primal check      = %" PetscInt_FMT " of %" PetscInt_FMT " indices fell in a local row range\n"
                        "                            |diag| selected  [%.3e, %.3e]\n"
                        "                            |diag| all rows  [%.3e, %.3e]\n",
                        cnt[0], cnt[1], (double)rmin[0], (double)rmax[0], (double)rmin[1], (double)rmax[1]));
  if (cnt[0] != cnt[1]) {
    /* Dofs outside this row range are checked by their owner. */
    PetscCall(PetscPrintf(PetscObjectComm((PetscObject)A),
                          "                            %" PetscInt_FMT " listed by a rank that does not own"
                          " the row (checked by its owner)\n",
                          cnt[1] - cnt[0]));
  }
  if (cnt[0] > 0 && rmin[0] <= rmax[1] / 1.0e3) {
    PetscCall(logWarning(PetscObjectComm((PetscObject)A),
                         "the smallest selected |diag| is not far above the general range; the selection is probably not the conductor"));
  }
  PetscCall(VecDestroy(&d));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Collects the local dofs supported on cells more conductive than a
 *        threshold, for use as PCBDDC primal vertices.
 *
 * Selects the interface dofs of the cells whose largest conductivity exceeds the
 * threshold. The indices follow the global section of @p dm, as required by
 * PCBDDCSetPrimalVerticesIS.
 *
 * @param[in]  dm            DMPlex mesh carrying the H(curl) section.
 * @param[in]  conductivity  Per-cell conductivity Vec (its DM comes from VecGetDM).
 * @param[in]  threshold     Cells whose largest sigma exceeds this are selected.
 * @param[out] primal        IS of global dof indices on the DM's communicator,
 *                           empty on ranks without qualifying cells, or NULL
 *                           when the threshold is not positive (caller destroys).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode buildHighSigmaPrimalIs(const DM dm, const Vec conductivity, const PetscReal threshold, IS *primal) {
  PetscFunctionBeginUser;
  PetscAssertPointer(primal, 4);
  *primal = NULL;
  if (threshold <= 0.0) PetscFunctionReturn(PETSC_SUCCESS);

  DM           dmConductivity;
  PetscSection section, gsection;
  Cell         cell;
  PetscInt     cStart, cEnd, nsel = 0, cap = 0;
  PetscInt    *sel = NULL;
  /* Interface dofs of high-sigma cells not owned by this rank */
  PetscInt nforeign = 0;

  PetscCall(VecGetDM(conductivity, &dmConductivity));
  PetscCall(DMGetLocalSection(dm, &section));
  PetscCall(DMGetGlobalSection(dm, &gsection));
  PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));

  /* share[i] = number of ranks that hold local dof i */
  Vec                gshare, lshare;
  const PetscScalar *share;
  PetscCall(DMCreateGlobalVector(dm, &gshare));
  PetscCall(DMCreateLocalVector(dm, &lshare));
  PetscCall(VecSet(lshare, 1.0));
  PetscCall(VecZeroEntries(gshare));
  PetscCall(DMLocalToGlobal(dm, lshare, ADD_VALUES, gshare));
  PetscCall(DMGlobalToLocal(dm, gshare, INSERT_VALUES, lshare));
  PetscCall(VecGetArrayRead(lshare, &share));

  for (PetscInt c = cStart; c < cEnd; ++c) {
    PetscCall(extractCellConductivity(dmConductivity, conductivity, c, &cell));
    PetscReal smax = cell.conductivity[0];
    for (PetscInt d = 1; d < NUM_DIMENSIONS; ++d) {
      if (cell.conductivity[d] > smax) smax = cell.conductivity[d];
    }
    if (smax <= threshold) continue;

    /* Global (gsection) and local (section) closure indices, in the same order */
    PetscInt  ndof, ndofl;
    PetscInt *idx, *lidx;
    PetscCall(DMPlexGetClosureIndices(dm, section, gsection, c, PETSC_TRUE, &ndof, &idx, NULL, NULL));
    PetscCall(DMPlexGetClosureIndices(dm, section, section, c, PETSC_TRUE, &ndofl, &lidx, NULL, NULL));
    if (nsel + ndof > cap) {
      cap = PetscMax(2 * cap, nsel + ndof);
      PetscCall(PetscRealloc(cap * sizeof(PetscInt), &sel));
    }
    for (PetscInt j = 0; j < ndof && j < ndofl; ++j) {
      /* Negative global index: dof not owned by this rank */
      const PetscInt  l      = lidx[j] < 0 ? -(lidx[j] + 1) : lidx[j];
      const PetscBool shared = (PetscBool)(PetscRealPart(share[l]) > 1.5);
      if (idx[j] < 0) {
        if (shared) ++nforeign;
        continue;
      }
      if (shared) sel[nsel++] = idx[j];
    }
    PetscCall(DMPlexRestoreClosureIndices(dm, section, section, c, PETSC_TRUE, &ndofl, &lidx, NULL, NULL));
    PetscCall(DMPlexRestoreClosureIndices(dm, section, gsection, c, PETSC_TRUE, &ndof, &idx, NULL, NULL));
  }

  PetscCall(VecRestoreArrayRead(lshare, &share));
  PetscCall(VecDestroy(&gshare));
  PetscCall(VecDestroy(&lshare));

  /* Collective: called on every rank, with an empty IS on ranks without selected dofs */
  PetscCall(PetscSortRemoveDupsInt(&nsel, sel));
  PetscCall(ISCreateGeneral(PetscObjectComm((PetscObject)dm), nsel, sel, PETSC_COPY_VALUES, primal));

  {
    /* Number of distinct dofs: a shared dof can be listed by several ranks */
    Vec         mark;
    PetscInt    tot[2] = {nsel, nforeign};
    PetscScalar ndistinct;

    PetscCall(DMCreateGlobalVector(dm, &mark));
    PetscCall(VecZeroEntries(mark));
    for (PetscInt i = 0; i < nsel; ++i) {
      const PetscScalar one = 1.0;
      PetscCall(VecSetValues(mark, 1, &sel[i], &one, INSERT_VALUES));
    }
    PetscCall(VecAssemblyBegin(mark));
    PetscCall(VecAssemblyEnd(mark));
    PetscCall(VecSum(mark, &ndistinct));
    PetscCall(VecDestroy(&mark));

    PetscCall(MPIU_Allreduce(MPI_IN_PLACE, tot, 2, MPIU_INT, MPI_SUM, PetscObjectComm((PetscObject)dm)));
    PetscCall(logKvf(
        PetscObjectComm((PetscObject)dm), "BDDC primal selection",
        "%" PetscInt_FMT " distinct dofs (%" PetscInt_FMT " listed, %.2fx duplicated across ranks; %" PetscInt_FMT " not owned)",
        (PetscInt)PetscRealPart(ndistinct), tot[0], tot[0] > 0 ? (double)tot[0] / PetscMax(PetscRealPart(ndistinct), 1.0) : 1.0, tot[1]));
  }
  PetscCall(PetscFree(sel));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Configures PCBDDC for H(curl) systems using PETGEM's discrete gradient.
 *
 * Shared helper used by both the forward and inverse solvers. When the operator
 * matrix @p A is of type MATIS and a discrete-gradient matrix @p G is provided,
 * the routine:
 *
 *   1. Forces the preconditioner type to PCBDDC.
 *   2. Explicitly registers a single local field with
 *      PCBDDCSetDofsSplittingLocal().
 *   3. Registers the high-order discrete gradient through
 *      PCBDDCSetDiscreteGradient().
 *
 * The local field spans all local dofs of the MATIS local matrix, which
 * disables the field decomposition PCBDDC takes from the DM.
 *
 * The matrix @p G is PETGEM's exact high-order discrete gradient
 *
 *    G : H1(P_order) -> H(curl)(Nedelec_order)
 *
 * assembled in assembleMaxwellOperator(), with H(curl) dofs as rows and nodal
 * H1 dofs as columns.
 *
 * The routine is a no-op when either:
 *
 *   - @p A is not of type MATIS, or
 *   - @p G is NULL.
 *
 * In those cases the caller's preconditioner configuration is left unchanged.
 */
PetscErrorCode setupBddcFromPetgemGradient(KSP ksp, Mat A, Mat G, PetscInt order, IS primalVertices) {
  PetscFunctionBeginUser;
  PetscBool ismatis = PETSC_FALSE;
  PetscCall(PetscObjectTypeCompare((PetscObject)A, MATIS, &ismatis));
  if (ismatis && G) {
    PC       pc;
    Mat      lA;
    IS       allDofs;
    PetscInt nloc;
    PetscCall(KSPGetPC(ksp, &pc));
    PetscCall(PCSetType(pc, PCBDDC));
    PetscCall(MatISGetLocalMat(A, &lA));
    PetscCall(MatGetSize(lA, &nloc, NULL));
    PetscCall(ISCreateStride(PetscObjectComm((PetscObject)A), nloc, 0, 1, &allDofs));
    PetscCall(PCBDDCSetDofsSplittingLocal(pc, 1, &allDofs));
    PetscCall(ISDestroy(&allDofs));
    PetscCall(PCBDDCSetDiscreteGradient(pc, G, order, 0, PETSC_TRUE, PETSC_TRUE));
    /* Primal vertices: interface dofs from buildHighSigmaPrimalIs */
    if (primalVertices) {
      /* Global numbering; ISGetSize counts a dof once per rank that lists it */
      PetscInt np, N;
      PetscCall(ISGetSize(primalVertices, &np));
      PetscCall(MatGetSize(A, &N, NULL));
      PetscCall(logKvf(PetscObjectComm((PetscObject)A), "BDDC primal vertices",
                       "%" PetscInt_FMT " listed (with cross-rank duplicates) of %" PetscInt_FMT " global dofs", np, N));
      PetscCall(PCBDDCSetPrimalVerticesIS(pc, primalVertices));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Solves the linear system A·X = B with PETSc KSP, all right-hand sides
 *        at once.
 *
 * The preconditioner is set up by setupBddcFromPetgemGradient. The KSP type,
 * tolerances and PC settings follow the options database (KSPSetFromOptions).
 *
 * @note @p B must have a size and ordering consistent with @p A, and @p G (when
 *       used) must match the dof ordering of @p A.
 */
PetscErrorCode solveMaxwellSystem(const DM dm, const Mat A, const Mat B, const Mat G, const PetscInt order, IS primalVertices, Mat *X,
                                  SolveInfo *info) {

  PetscFunctionBeginUser;

  /* Variables declaration */
  KSP            ksp;
  PetscInt       M, N, m, n;
  VecType        vtype;
  PetscLogDouble t0, t1, t2;

  /* Create KSP object */
  MPI_Comm comm = PetscObjectComm((PetscObject)dm);

  /* Setup solver and run it */
  PetscCall(KSPCreate(comm, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));

  /* G is the high-order discrete gradient (assembleMaxwellOperator) */
  PetscCall(setupBddcFromPetgemGradient(ksp, A, G, order, primalVertices));
  PetscCall(KSPSetFromOptions(ksp));

  PetscCall(MatGetSize(B, &M, &N));
  PetscCall(MatGetLocalSize(B, &m, &n));
  PetscCall(MatGetVecType(A, &vtype));
  PetscCall(MatCreateDenseFromVecType(comm, vtype, m, n, M, N, m, NULL, X));
  PetscCall(PetscTime(&t0));
  traceBeginOperation(TRACE_OP_SOLVER_SETUP);
  PetscCall(KSPSetUp(ksp));
  traceEndOperation();
  PetscCall(PetscTime(&t1));
  traceBeginOperation(TRACE_OP_FORWARD_SOLVE);
  PetscCall(KSPMatSolve(ksp, B, *X));
  traceEndOperation();
  PetscCall(PetscTime(&t2));
  info->numRhs = N;
  info->tSetup = t1 - t0;
  info->tSolve = t2 - t1;

  PetscCall(KSPGetIterationNumber(ksp, &info->its));
  PetscCall(KSPGetConvergedReason(ksp, &info->reason));
  traceEvent(TRACE_TYPE_KSP_ITS, (unsigned long long)info->its);
  traceEvent(TRACE_TYPE_NUM_RHS, (unsigned long long)N);
  PetscCall(getSolverName(ksp, info->solver, sizeof(info->solver)));
  if (info->reason < 0) {
    char text[256];

    PetscCall(describeKspReason(ksp, text, sizeof(text)));
    PetscCall(logWarning(comm, "Linear solve failed: %s", text));
  }
  PetscCall(KSPDestroy(&ksp));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Returns the solver name of a configured KSP: "<ksp> + <pc>", with
 *        the factorization package in parentheses for LU/Cholesky
 *        (e.g. "preonly + lu (mumps)", "gmres + bddc").
 */
PetscErrorCode getSolverName(KSP ksp, char name[], size_t len) {
  PetscFunctionBeginUser;

  PC            pc;
  KSPType       ktype;
  PCType        ptype;
  MatSolverType pkg = NULL;
  PetscBool     isfactor;

  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCGetType(pc, &ptype));
  PetscCall(PetscObjectTypeCompareAny((PetscObject)pc, &isfactor, PCLU, PCCHOLESKY, ""));
  if (isfactor) PetscCall(PCFactorGetMatSolverType(pc, &pkg));
  PetscCall(KSPGetType(ksp, &ktype));
  if (pkg)
    PetscCall(PetscSNPrintf(name, len, "%s + %s (%s)", ktype ? ktype : "none", ptype ? ptype : "none", pkg));
  else
    PetscCall(PetscSNPrintf(name, len, "%s + %s", ktype ? ktype : "none", ptype ? ptype : "none"));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Converged reason of a KSP; for KSP_DIVERGED_PC_FAILED also the PC
 *        failure and, with a MUMPS factorization, INFOG(1) and INFOG(2).
 */
PetscErrorCode describeKspReason(KSP ksp, char text[], size_t len) {
  PetscFunctionBeginUser;

  KSPConvergedReason reason;
  PCFailedReason     failed;
  PC                 pc;
  MatSolverType      pkg = NULL;
  PetscBool          isfactor;
  size_t             n;

  PetscCall(KSPGetConvergedReason(ksp, &reason));
  PetscCall(PetscSNPrintf(text, len, "%s", KSPConvergedReasons[reason]));
  if (reason != KSP_DIVERGED_PC_FAILED) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCGetFailedReason(pc, &failed));
  PetscCall(PetscStrlen(text, &n));
  PetscCall(PetscSNPrintf(text + n, len - n, ", %s", PCFailedReasons[failed]));
  PetscCall(PetscObjectTypeCompareAny((PetscObject)pc, &isfactor, PCLU, PCCHOLESKY, ""));
  if (isfactor) PetscCall(PCFactorGetMatSolverType(pc, &pkg));
#if defined(PETSC_HAVE_MUMPS)
  {
    PetscBool ismumps = PETSC_FALSE;
    Mat       F;
    PetscInt  infog[2];

    if (pkg) PetscCall(PetscStrcmp(pkg, MATSOLVERMUMPS, &ismumps));
    if (ismumps) {
      PetscCall(PCFactorGetMatrix(pc, &F));
      PetscCall(MatMumpsGetInfog(F, 1, &infog[0]));
      PetscCall(MatMumpsGetInfog(F, 2, &infog[1]));
      PetscCall(PetscStrlen(text, &n));
      PetscCall(PetscSNPrintf(text + n, len - n, ", MUMPS INFOG(1) = %" PetscInt_FMT ", INFOG(2) = %" PetscInt_FMT, infog[0], infog[1]));
    }
  }
#endif

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Builds the optional PCBDDC primal vertices from the options database.
 *
 * Off unless -petgem_bddc_primal_sigma <S/m> is given, in which case the dofs
 * of the cells above that conductivity are selected with
 * buildHighSigmaPrimalIs. -petgem_bddc_primal_check verifies the selection
 * against the diagonal of @p A.
 */
PetscErrorCode setupPrimalVerticesFromOptions(const DM dm, const Mat A, const Vec conductivity, IS *primal) {
  PetscFunctionBeginUser;

  PetscReal primalSigma = 0.0;
  PetscBool checkPrimal = PETSC_FALSE;
  PetscInt  nlocal = 0, ntotal = 0;

  *primal = NULL;
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-petgem_bddc_primal_sigma", &primalSigma, NULL));
  if (primalSigma <= 0.0) PetscFunctionReturn(PETSC_SUCCESS);

  PetscCall(buildHighSigmaPrimalIs(dm, conductivity, primalSigma, primal));
  if (*primal) PetscCall(ISGetLocalSize(*primal, &nlocal));
  PetscCallMPI(MPI_Reduce(&nlocal, &ntotal, 1, MPIU_INT, MPI_SUM, 0, PETSC_COMM_WORLD));
  PetscCall(logKvf(PETSC_COMM_WORLD, "BDDC primal candidates", "%s listed dofs on cells above %g S/m (see distinct count above)",
                   formatGroupedInt(ntotal), (double)primalSigma));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-petgem_bddc_primal_check", &checkPrimal, NULL));
  if (checkPrimal) PetscCall(verifyPrimalIsAgainstOperator(A, *primal));

  PetscFunctionReturn(PETSC_SUCCESS);
}
