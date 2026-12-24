/*
 * Filename: inversion_posterior.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-12-09
 *
 * Description:
 * Linearized posterior of the regularized inversion from the Jacobian of the
 * data (-im_posterior).
 */

/*
 * Notes:
 * Model:      m = log(rho) = X0 + L X per component, L = S^2 M (createSmoothingMatrix, M the fixed-cell mask)
 * Prior:      exp(-N_d F / 2), F the objective: C_X^-1 = (N_d / N)(lambda I + lambda_a A) per cell,
 *             A = [1 -1; -1 1] with IM_VTI; C_m = L C_X L^T
 * Data:       J the real Jacobian of the weighted data (unit variance), rows Re and Im of every column of T:
 *             J z = T^T z, J^T u = Re(T conj(u_re + i u_im))
 * Posterior:  K = J C_m J^T = U diag(theta) U^T (randomized, data space, replicated on every rank);
 *             g_i = J^T u_i, w_i = C_m g_i; C_post = C_m - sum w_i w_i^T / (1 + theta_i);
 *             resolution R = C_m J^T (I + K)^-1 J = sum w_i g_i^T / (1 + theta_i), not symmetric;
 *             PSF of cell c, value a: column (c, a) of R
 * Values:     standard deviations and modes in log10(rho); PSF dimensionless
 * Replicated: rank 0 orthonormalizes, decomposes and broadcasts; sums use allreduceIdentical
 */

/* PETSc libraries */
#include <petsc.h>
#include <petscblaslapack.h>

/* PETGEM functions */
#include "common.h"
#include "constants.h"
#include "grid.h"
#include "inversion.h"
#include "inversion_internal.h"

/* Real symmetric eigensolver (PetscScalar is complex) */
BLAS_EXTERN void PETSCBLASREAL(syev, SYEV)(const char *, const char *, const PetscBLASInt *, PetscReal *, const PetscBLASInt *, PetscReal *,
                                           PetscReal *, const PetscBLASInt *, PetscBLASInt *);

/** @brief Products with K, J and C_m on blocks of at most IM_POSTERIOR_BLOCK columns. */
typedef struct {
  MPI_Comm           comm;
  PetscMPIInt        rank;
  PetscInt           nc;          /**< Values per cell. */
  PetscInt           numCells;    /**< Local cells. */
  PetscInt           nPar;        /**< Local parameters (nc numCells). */
  PetscInt           numData;     /**< Complex data (columns of T). */
  PetscInt           n;           /**< Real data rows (2 numData). */
  PetscBLASInt       lda;         /**< Leading dimension of the local rows of T. */
  const PetscScalar *T;           /**< Local rows of T. */
  Mat                L;           /**< S^2 M, cells x cells. */
  PetscReal          P[4];        /**< C_X of one cell (nc x nc, row-major). */
  Vec                za[2];       /**< Work, one value per cell. */
  Vec                ya[2];       /**< Work, one value per cell. */
  Vec                ta[2];       /**< Work, one value per cell. */
  PetscScalar       *omega;       /**< numData x IM_POSTERIOR_BLOCK. */
  PetscScalar       *D;           /**< numData x IM_POSTERIOR_BLOCK. */
  PetscScalar       *g;           /**< nPar x IM_POSTERIOR_BLOCK. */
  PetscScalar       *w;           /**< nPar x IM_POSTERIOR_BLOCK. */
  PetscInt           numProducts; /**< Products with K. */
} PosteriorOperator;

/**
 * @brief z <- C_m z on b local columns of nPar values (real values).
 *
 * @param[in,out] op  Operator.
 * @param[in,out] z   Columns (column-major, leading dimension nPar).
 * @param[in]     b   Number of columns.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode applyPrior(PosteriorOperator *op, PetscScalar *z, PetscInt b) {
  PetscFunctionBeginUser;
  const PetscInt nc = op->nc;

  for (PetscInt col = 0; col < b; col++) {
    PetscScalar *zc = &z[(PetscCount)col * op->nPar];

    for (PetscInt v = 0; v < nc; v++) {
      PetscScalar *a;
      PetscCall(VecGetArrayWrite(op->za[v], &a));
      for (PetscInt e = 0; e < op->numCells; e++) a[e] = zc[nc * e + v];
      PetscCall(VecRestoreArrayWrite(op->za[v], &a));
      PetscCall(MatMultTranspose(op->L, op->za[v], op->ya[v]));
    }
    for (PetscInt v = 0; v < nc; v++) {
      const PetscScalar *a;
      PetscCall(VecZeroEntries(op->ta[v]));
      for (PetscInt u = 0; u < nc; u++) PetscCall(VecAXPY(op->ta[v], op->P[v * nc + u], op->ya[u]));
      PetscCall(MatMult(op->L, op->ta[v], op->za[v]));
      PetscCall(VecGetArrayRead(op->za[v], &a));
      for (PetscInt e = 0; e < op->numCells; e++) zc[nc * e + v] = PetscRealPart(a[e]);
      PetscCall(VecRestoreArrayRead(op->za[v], &a));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief g = J^T U = Re(T conj(U_re + i U_im)) on b columns of data space.
 *
 * @param[in,out] op  Operator.
 * @param[in]     U   Columns of n real values (column-major, leading dimension n).
 * @param[in]     b   Number of columns, at most IM_POSTERIOR_BLOCK.
 * @param[out]    g   Local parameters (column-major, leading dimension nPar).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode jacobianTransposeBlock(PosteriorOperator *op, const PetscReal *U, PetscInt b, PetscScalar *g) {
  PetscFunctionBeginUser;
  const PetscScalar one = 1.0, zero = 0.0;
  PetscBLASInt      m, nb, k;

  for (PetscInt col = 0; col < b; col++)
    for (PetscInt j = 0; j < op->numData; j++) {
      const PetscReal *u                           = &U[(PetscCount)col * op->n + 2 * j];
      op->omega[(PetscCount)col * op->numData + j] = PetscCMPLX(u[0], -u[1]);
    }
  if (op->nPar == 0) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(PetscBLASIntCast(op->nPar, &m));
  PetscCall(PetscBLASIntCast(b, &nb));
  PetscCall(PetscBLASIntCast(op->numData, &k));
  BLASgemm_("N", "N", &m, &nb, &k, &one, op->T, &op->lda, op->omega, &k, &zero, g, &m);
  for (PetscCount i = 0; i < (PetscCount)op->nPar * b; i++) g[i] = PetscRealPart(g[i]);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Y = J w = (Re, Im) of T^T w on b columns, the same on every rank.
 *
 * @param[in,out] op  Operator.
 * @param[in]     w   Local parameters (column-major, leading dimension nPar; real values).
 * @param[in]     b   Number of columns, at most IM_POSTERIOR_BLOCK.
 * @param[out]    Y   Columns of n real values (column-major, leading dimension n).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode jacobianBlock(PosteriorOperator *op, const PetscScalar *w, PetscInt b, PetscReal *Y) {
  PetscFunctionBeginUser;
  const PetscScalar one = 1.0, zero = 0.0;
  PetscBLASInt      m, nb, k;

  if (op->nPar > 0) {
    PetscCall(PetscBLASIntCast(op->nPar, &m));
    PetscCall(PetscBLASIntCast(b, &nb));
    PetscCall(PetscBLASIntCast(op->numData, &k));
    BLASgemm_("T", "N", &k, &nb, &m, &one, op->T, &op->lda, w, &m, &zero, op->D, &k);
  } else {
    PetscCall(PetscArrayzero(op->D, (PetscCount)op->numData * b));
  }
  PetscCall(allreduceIdentical(op->D, op->numData * b, MPIU_SCALAR, op->comm));
  for (PetscInt col = 0; col < b; col++)
    for (PetscInt j = 0; j < op->numData; j++) {
      const PetscScalar d                    = op->D[(PetscCount)col * op->numData + j];
      Y[(PetscCount)col * op->n + 2 * j]     = PetscRealPart(d);
      Y[(PetscCount)col * op->n + 2 * j + 1] = PetscImaginaryPart(d);
    }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Y = K U = J C_m J^T U on b columns, the same on every rank.
 *
 * @param[in,out] op  Operator.
 * @param[in]     U   Columns of n real values (column-major, leading dimension n).
 * @param[in]     b   Number of columns.
 * @param[out]    Y   Columns of n real values (column-major, leading dimension n).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode applyK(PosteriorOperator *op, const PetscReal *U, PetscInt b, PetscReal *Y) {
  PetscFunctionBeginUser;
  for (PetscInt c0 = 0; c0 < b; c0 += IM_POSTERIOR_BLOCK) {
    const PetscInt nb = PetscMin(IM_POSTERIOR_BLOCK, b - c0);
    PetscCall(jacobianTransposeBlock(op, &U[(PetscCount)c0 * op->n], nb, op->g));
    PetscCall(applyPrior(op, op->g, nb));
    PetscCall(jacobianBlock(op, op->g, nb, &Y[(PetscCount)c0 * op->n]));
  }
  op->numProducts += b;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Orthonormalizes b columns against the r columns of Q and against each other (rank 0).
 *
 * Modified Gram-Schmidt with reorthogonalization; a column whose norm falls
 * below IM_POSTERIOR_DROP_RTOL times its norm before orthogonalization is
 * dropped. The kept columns are moved to the front of Y.
 *
 * @param[in]     n     Rows.
 * @param[in]     r     Columns of Q.
 * @param[in]     Q     Orthonormal columns (leading dimension n).
 * @param[in]     b     Columns of Y.
 * @param[in,out] Y     Columns (leading dimension n).
 * @param[out]    kept  Columns kept.
 * @param[in]     h     Work, r values.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode orthonormalizeBlock(PetscInt n, PetscInt r, const PetscReal *Q, PetscInt b, PetscReal *Y, PetscInt *kept,
                                          PetscReal *h) {
  PetscFunctionBeginUser;
  const PetscReal one = 1.0, minusOne = -1.0, zero = 0.0;
  PetscBLASInt    bn, br, b1                       = 1;

  PetscCall(PetscBLASIntCast(n, &bn));
  PetscCall(PetscBLASIntCast(r, &br));
  *kept = 0;
  for (PetscInt k = 0; k < b; k++) {
    PetscReal *v     = &Y[(PetscCount)k * n];
    PetscReal  norm0 = 0.0, norm = 0.0;

    for (PetscInt i = 0; i < n; i++) norm0 += v[i] * v[i];
    if (norm0 == 0.0) continue;
    for (PetscInt pass = 0; pass < 2; pass++) {
      if (r > 0) {
        BLASREALgemm_("T", "N", &br, &b1, &bn, &one, Q, &bn, v, &bn, &zero, h, &br);
        BLASREALgemm_("N", "N", &bn, &b1, &br, &minusOne, Q, &bn, h, &br, &one, v, &bn);
      }
      for (PetscInt q = 0; q < *kept; q++) {
        const PetscReal *y   = &Y[(PetscCount)q * n];
        PetscReal        dot = 0.0;
        for (PetscInt i = 0; i < n; i++) dot += y[i] * v[i];
        for (PetscInt i = 0; i < n; i++) v[i] -= dot * y[i];
      }
    }
    for (PetscInt i = 0; i < n; i++) norm += v[i] * v[i];
    if (norm <= IM_POSTERIOR_DROP_RTOL * IM_POSTERIOR_DROP_RTOL * norm0) continue;
    norm = PetscSqrtReal(norm);
    for (PetscInt i = 0; i < n; i++) Y[(PetscCount)(*kept) * n + i] = v[i] / norm;
    (*kept)++;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Eigenvalues (ascending) and, with jobz "V", eigenvectors of a real symmetric matrix (LAPACK syev).
 *
 * @param[in]     jobz   "N" or "V".
 * @param[in]     r      Order.
 * @param[in,out] A      Matrix (upper triangle read; eigenvectors with "V").
 * @param[in]     lda    Leading dimension of A.
 * @param[out]    theta  Eigenvalues, ascending.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode symmetricEigen(const char *jobz, PetscInt r, PetscReal *A, PetscInt lda, PetscReal *theta) {
  PetscFunctionBeginUser;
  PetscBLASInt br, blda, lwork = -1, info;
  PetscReal    query, *work;

  PetscCall(PetscBLASIntCast(r, &br));
  PetscCall(PetscBLASIntCast(lda, &blda));
  PETSCBLASREAL(syev, SYEV)(jobz, "U", &br, A, &blda, theta, &query, &lwork, &info);
  PetscCheck(info == 0, PETSC_COMM_SELF, PETSC_ERR_LIB, "LAPACK syev workspace query failed (info %d)", (int)info);
  PetscCall(PetscBLASIntCast((PetscInt)query, &lwork));
  PetscCall(PetscMalloc1(lwork, &work));
  PETSCBLASREAL(syev, SYEV)(jobz, "U", &br, A, &blda, theta, work, &lwork, &info);
  PetscCall(PetscFree(work));
  PetscCheck(info == 0, PETSC_COMM_SELF, PETSC_ERR_LIB, "LAPACK syev failed (info %d)", (int)info);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Variance reduction, modes and point-spread functions of numPairs eigenpairs.
 *
 * reduction += sum w_i^2 / (1 + theta_i), modes[:, i] = w_i / (sqrt(theta_i) ln 10),
 * psf[:, p nc + a] += sum w_i g_i(c_p, a) / (1 + theta_i).
 *
 * @param[in,out] op        Operator.
 * @param[in]     Q         Basis (n x r), or NULL for the identity (r = n).
 * @param[in]     r         Columns of Q.
 * @param[in]     Z         Eigenvectors in the basis (r x numPairs, leading dimension r), descending.
 * @param[in]     theta     Eigenvalues, descending.
 * @param[in]     numPairs  Eigenpairs.
 * @param[in,out] reduction Local values.
 * @param[out]    modes     Local rows of the modes (leading dimension ldm), or NULL.
 * @param[in]     ldm       Leading dimension of modes.
 * @param[in]     numModes  Modes.
 * @param[in]     numPsf    PSF points.
 * @param[in]     psfLocal  Local cell of every point, -1 on the other ranks.
 * @param[in,out] psf       Local rows of the PSFs (leading dimension ldp), or NULL.
 * @param[in]     ldp       Leading dimension of psf.
 * @param[in]     U         Work, n x IM_POSTERIOR_BLOCK.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode accumulatePosterior(PosteriorOperator *op, const PetscReal *Q, PetscInt r, const PetscReal *Z, const PetscReal *theta,
                                          PetscInt numPairs, PetscReal *reduction, PetscScalar *modes, PetscInt ldm, PetscInt numModes,
                                          PetscInt numPsf, const PetscInt *psfLocal, PetscScalar *psf, PetscInt ldp, PetscReal *U) {
  PetscFunctionBeginUser;
  const PetscInt  nc = op->nc, numPsfCols = numPsf * nc;
  const PetscReal ln10 = PetscLogReal(10.0), one = 1.0, zero = 0.0;
  PetscReal      *vals = NULL;

  if (numPsf > 0) PetscCall(PetscMalloc1(numPsfCols * IM_POSTERIOR_BLOCK, &vals));
  for (PetscInt i0 = 0; i0 < numPairs; i0 += IM_POSTERIOR_BLOCK) {
    const PetscInt nb = PetscMin(IM_POSTERIOR_BLOCK, numPairs - i0);
    PetscMPIInt    nMpi;

    if (op->rank == 0) {
      if (Q) {
        PetscBLASInt bn, bb, br;
        PetscCall(PetscBLASIntCast(op->n, &bn));
        PetscCall(PetscBLASIntCast(nb, &bb));
        PetscCall(PetscBLASIntCast(r, &br));
        BLASREALgemm_("N", "N", &bn, &bb, &br, &one, Q, &bn, &Z[(PetscCount)i0 * r], &br, &zero, U, &bn);
      } else {
        PetscCall(PetscArraycpy(U, &Z[(PetscCount)i0 * r], (PetscCount)op->n * nb));
      }
    }
    PetscCall(PetscMPIIntCast(op->n * nb, &nMpi));
    PetscCallMPI(MPI_Bcast(U, nMpi, MPIU_REAL, 0, op->comm));
    PetscCall(jacobianTransposeBlock(op, U, nb, op->g));
    PetscCall(PetscArraycpy(op->w, op->g, (PetscCount)op->nPar * nb));
    PetscCall(applyPrior(op, op->w, nb));

    if (numPsf > 0) {
      PetscCall(PetscArrayzero(vals, numPsfCols * IM_POSTERIOR_BLOCK));
      for (PetscInt p = 0; p < numPsf; p++)
        if (psfLocal[p] >= 0)
          for (PetscInt a = 0; a < nc; a++)
            for (PetscInt i = 0; i < nb; i++)
              vals[(p * nc + a) * IM_POSTERIOR_BLOCK + i] = PetscRealPart(op->g[(PetscCount)i * op->nPar + nc * psfLocal[p] + a]);
      PetscCall(allreduceIdentical(vals, numPsfCols * IM_POSTERIOR_BLOCK, MPIU_REAL, op->comm));
    }

    for (PetscInt i = 0; i < nb; i++) {
      const PetscReal    f  = 1.0 / (1.0 + theta[i0 + i]);
      const PetscScalar *wi = &op->w[(PetscCount)i * op->nPar];

      for (PetscInt k = 0; k < op->nPar; k++) reduction[k] += PetscRealPart(wi[k] * PetscConj(wi[k])) * f;
      if (modes && i0 + i < numModes)
        for (PetscInt k = 0; k < op->nPar; k++)
          modes[(PetscCount)(i0 + i) * ldm + k] = PetscRealPart(wi[k]) / (PetscSqrtReal(theta[i0 + i]) * ln10);
      for (PetscInt col = 0; col < numPsfCols; col++) {
        const PetscReal coef = vals[col * IM_POSTERIOR_BLOCK + i] * f;
        if (coef == 0.0) continue;
        for (PetscInt k = 0; k < op->nPar; k++) psf[(PetscCount)col * ldp + k] += PetscRealPart(wi[k]) * coef;
      }
    }
  }
  PetscCall(PetscFree(vals));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Eigenvalues sorted descending, with the eigenvector columns, dropping those <= IM_POSTERIOR_DROP_RTOL times the largest.
 *
 * @param[in]     r      Order.
 * @param[in,out] Z      Eigenvectors (r x r, leading dimension r), ascending on input.
 * @param[in,out] theta  Eigenvalues, ascending on input.
 * @param[out]    kept   Eigenpairs kept, at the front.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode sortDescending(PetscInt r, PetscReal *Z, PetscReal *theta, PetscInt *kept) {
  PetscFunctionBeginUser;
  PetscReal *col;

  PetscCall(PetscMalloc1(r, &col));
  for (PetscInt i = 0; i < r / 2; i++) {
    const PetscInt j = r - 1 - i;
    PetscReal      t = theta[i];
    theta[i]         = theta[j];
    theta[j]         = t;
    PetscCall(PetscArraycpy(col, &Z[(PetscCount)i * r], r));
    PetscCall(PetscArraycpy(&Z[(PetscCount)i * r], &Z[(PetscCount)j * r], r));
    PetscCall(PetscArraycpy(&Z[(PetscCount)j * r], col, r));
  }
  PetscCall(PetscFree(col));
  *kept = 0;
  while (*kept < r && theta[*kept] > IM_POSTERIOR_DROP_RTOL * PetscMax(theta[0], 0.0)) (*kept)++;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Randomized subspace iteration on K: basis Q (n x r) and B = Q^T K Q (rank 0).
 *
 * Blocks of IM_POSTERIOR_BLOCK Gaussian columns, IM_POSTERIOR_POWER power
 * iterations, orthonormalization against Q; stops when
 * IM_POSTERIOR_OVERSAMPLE Ritz values fall below tol, when rMax columns are
 * reached or when a block adds no column (range of K exhausted).
 *
 * @param[in,out] op         Operator.
 * @param[in]     rMax       Most columns.
 * @param[in]     tol        Eigenvalue tolerance.
 * @param[out]    Q          Basis (n x rMax, every rank).
 * @param[out]    B          Q^T K Q (rMax x rMax, leading dimension rMax; rank 0).
 * @param[out]    r          Columns of the basis.
 * @param[out]    converged  Stopped by the tolerance or by the range of K.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode randomizedBasis(PosteriorOperator *op, PetscInt rMax, PetscReal tol, PetscReal *Q, PetscReal *B, PetscInt *r,
                                      PetscBool *converged) {
  PetscFunctionBeginUser;
  const PetscInt n = op->n;
  PetscReal     *Y, *KY, *h = NULL, *Bt = NULL, *theta = NULL;
  PetscRandom    rnd = NULL;
  PetscMPIInt    nMpi;

  PetscCall(PetscMalloc2((PetscCount)n * IM_POSTERIOR_BLOCK, &Y, (PetscCount)n * IM_POSTERIOR_BLOCK, &KY));
  if (op->rank == 0) {
    PetscCall(PetscMalloc3(rMax, &h, (PetscCount)rMax * rMax, &Bt, rMax, &theta));
    PetscCall(PetscRandomCreate(PETSC_COMM_SELF, &rnd));
    PetscCall(PetscRandomSetType(rnd, PETSCRAND48));
    PetscCall(PetscRandomSetSeed(rnd, IM_POSTERIOR_SEED));
    PetscCall(PetscRandomSeed(rnd));
  }
  *r         = 0;
  *converged = PETSC_FALSE;
  while (*r < rMax && !*converged) {
    PetscInt nb = PetscMin(IM_POSTERIOR_BLOCK, rMax - *r), kept = 0;

    if (op->rank == 0)
      for (PetscCount i = 0; i < (PetscCount)n * nb; i += 2) {
        PetscReal u1, u2, rad;
        PetscCall(PetscRandomGetValueReal(rnd, &u1));
        PetscCall(PetscRandomGetValueReal(rnd, &u2));
        rad  = PetscSqrtReal(-2.0 * PetscLogReal(1.0 - u1));
        Y[i] = rad * PetscCosReal(2.0 * PETSC_PI * u2);
        if (i + 1 < (PetscCount)n * nb) Y[i + 1] = rad * PetscSinReal(2.0 * PETSC_PI * u2);
      }
    PetscCall(PetscMPIIntCast(n * nb, &nMpi));
    PetscCallMPI(MPI_Bcast(Y, nMpi, MPIU_REAL, 0, op->comm));
    PetscCall(applyK(op, Y, nb, KY));
    for (PetscInt q = 0; q <= IM_POSTERIOR_POWER; q++) {
      if (op->rank == 0) PetscCall(orthonormalizeBlock(n, *r, Q, nb, KY, &kept, h));
      PetscCallMPI(MPI_Bcast(&kept, 1, MPIU_INT, 0, op->comm));
      nb = kept;
      if (nb == 0) break;
      PetscCall(PetscMPIIntCast(n * nb, &nMpi));
      PetscCallMPI(MPI_Bcast(KY, nMpi, MPIU_REAL, 0, op->comm));
      if (q < IM_POSTERIOR_POWER) {
        PetscCall(PetscArraycpy(Y, KY, (PetscCount)n * nb));
        PetscCall(applyK(op, Y, nb, KY));
      }
    }
    if (nb == 0) {
      *converged = PETSC_TRUE;
      break;
    }

    /* New columns of Q and of B = Q^T K Q */
    if (op->rank == 0) PetscCall(PetscArraycpy(&Q[(PetscCount)(*r) * n], KY, (PetscCount)n * nb));
    PetscCall(PetscArraycpy(Y, KY, (PetscCount)n * nb));
    PetscCall(applyK(op, Y, nb, KY));
    if (op->rank == 0) {
      const PetscReal one = 1.0, zero = 0.0;
      const PetscInt  rNew = *r + nb;
      PetscBLASInt    bn, brNew, bnb, bld;
      PetscInt        below = 0;

      PetscCall(PetscBLASIntCast(n, &bn));
      PetscCall(PetscBLASIntCast(rNew, &brNew));
      PetscCall(PetscBLASIntCast(nb, &bnb));
      PetscCall(PetscBLASIntCast(rMax, &bld));
      BLASREALgemm_("T", "N", &brNew, &bnb, &bn, &one, Q, &bn, KY, &bn, &zero, &B[(PetscCount)(*r) * rMax], &bld);
      for (PetscInt j = *r; j < rNew; j++)
        for (PetscInt i = 0; i < j; i++) {
          const PetscReal v = (i >= *r) ? 0.5 * (B[(PetscCount)j * rMax + i] + B[(PetscCount)i * rMax + j]) : B[(PetscCount)j * rMax + i];
          B[(PetscCount)j * rMax + i] = B[(PetscCount)i * rMax + j] = v;
        }
      for (PetscInt j = 0; j < rNew; j++) PetscCall(PetscArraycpy(&Bt[(PetscCount)j * rNew], &B[(PetscCount)j * rMax], rNew));
      PetscCall(symmetricEigen("N", rNew, Bt, rNew, theta));
      for (PetscInt i = 0; i < rNew; i++) below += (theta[i] < tol) ? 1 : 0;
      *converged = (PetscBool)(below >= IM_POSTERIOR_OVERSAMPLE);
    }
    *r += nb;
    {
      PetscInt flag = *converged ? 1 : 0;
      PetscCallMPI(MPI_Bcast(&flag, 1, MPIU_INT, 0, op->comm));
      *converged = (PetscBool)(flag != 0);
    }
  }
  if (*r == n) *converged = PETSC_TRUE;
  if (op->rank == 0) {
    PetscCall(PetscFree3(h, Bt, theta));
    PetscCall(PetscRandomDestroy(&rnd));
  }
  PetscCall(PetscFree2(Y, KY));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Local cell of every -im_posterior_psf point (-1 on the other ranks) and its bundle cell index.
 *
 * @param[in]  c         Inversion context.
 * @param[out] psfLocal  Local cell, -1 when another rank owns the point.
 * @param[out] psfCells  Bundle cell index (every rank).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode locatePsfPoints(const InversionContext *c, PetscInt *psfLocal, PetscInt *psfCells) {
  PetscFunctionBeginUser;
  const ImParams *imParams = c->imParams;
  MPI_Comm        comm     = PetscObjectComm((PetscObject)c->dm);
  const PetscInt *idx;

  PetscCall(ISGetIndices(c->cellIndex, &idx));
  for (PetscInt p = 0; p < imParams->numPsfPoints; p++) {
    const PetscReal *x = &imParams->psfPoints[3 * p];
    PetscInt         cell, fixed = 0, bundle = -1;

    PetscCall(locatePoint(c->dm, x, &cell));
    psfLocal[p] = (cell >= 0) ? cell - c->grid.cellStart : -1;
    if (psfLocal[p] >= 0) {
      fixed  = c->graph->isFixed[psfLocal[p]] ? 1 : 0;
      bundle = idx[psfLocal[p]];
    }
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &fixed, 1, MPIU_INT, MPI_MAX, comm));
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &bundle, 1, MPIU_INT, MPI_MAX, comm));
    PetscCheck(!fixed, comm, PETSC_ERR_USER_INPUT, "-im_posterior_psf point %" PetscInt_FMT " (%g, %g, %g) lies in a fixed cell", p + 1,
               (double)x[0], (double)x[1], (double)x[2]);
    psfCells[p] = bundle;
  }
  PetscCall(ISRestoreIndices(c->cellIndex, &idx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Factor L = S^2 M of the posterior prior C_m = L C_X L^T, one value per cell.
 *
 * S^2 is createSmoothingMatrix and M zeroes the columns of the fixed cells.
 *
 * @param[in]  c  Inversion context.
 * @param[out] L  MPIAIJ matrix, cells x cells in the order of the inversion DM (caller destroys).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode createPriorFactor(InversionContext *c, Mat *L) {
  PetscFunctionBeginUser;
  const PetscInt numCells = c->grid.cellEnd - c->grid.cellStart;
  Vec            mask;
  PetscScalar   *m;

  PetscCall(createSmoothingMatrix(PetscObjectComm((PetscObject)c->dm), c->graph, L));
  PetscCall(MatCreateVecs(*L, &mask, NULL));
  PetscCall(VecGetArrayWrite(mask, &m));
  for (PetscInt e = 0; e < numCells; e++) m[e] = c->graph->isFixed[e] ? 0.0 : 1.0;
  PetscCall(VecRestoreArrayWrite(mask, &m));
  PetscCall(MatDiagonalScale(*L, NULL, mask));
  PetscCall(VecDestroy(&mask));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Sizes, prior, PSF cells, L = S^2 M and its row sums of squares, and the memory check of the posterior.
 *
 * @param[in]  c               Inversion context.
 * @param[in]  numData         Complex data of the Jacobian.
 * @param[in]  jacobianMemory  Memory of the Jacobian on the largest rank.
 * @param[out] op              Operator: sizes, prior and L (the caller destroys L).
 * @param[out] P               Posterior: sizes, precision, PSF cells and memory.
 * @param[out] psfLocal        Local cell of each PSF point, -1 if not owned.
 * @param[out] rowSq           Row sums of squares of L per local cell (caller frees).
 * @param[out] rMax            Largest rank of the basis.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode setupPosterior(InversionContext *c, PetscInt numData, PetscReal jacobianMemory, PosteriorOperator *op, ImPosterior *P,
                                     PetscInt *psfLocal, PetscReal **rowSq, PetscInt *rMax) {
  PetscFunctionBeginUser;
  const ImParams *imParams = c->imParams;
  const PetscInt  nc       = imModelComponents(imParams);
  const PetscInt  numModes = imParams->posteriorModes, numPsf = imParams->numPsfPoints;
  const PetscReal lambda = imParams->lambda, lambdaA = (nc == 2) ? imParams->lambdaAnisotropy : 0.0;
  MPI_Comm        comm = PetscObjectComm((PetscObject)c->dm);
  PetscInt        numParams;

  PetscCall(PetscMemzero(P, sizeof(*P)));
  PetscCall(PetscMemzero(op, sizeof(*op)));
  P->checkEigen = P->checkStd = P->checkPsf = -1.0;
  op->comm                                  = comm;
  PetscCallMPI(MPI_Comm_rank(comm, &op->rank));
  op->nc       = nc;
  op->numCells = c->grid.cellEnd - c->grid.cellStart;
  op->nPar     = nc * op->numCells;
  op->numData  = numData;
  op->n        = 2 * numData;
  P->numData   = op->n;
  PetscCall(VecGetSize(c->X0, &numParams));
  P->precision = (PetscReal)c->numData / (PetscReal)numParams;
  if (nc == 1) {
    op->P[0] = 1.0 / (P->precision * lambda);
  } else {
    const PetscReal s = 1.0 / (P->precision * lambda * (lambda + 2.0 * lambdaA));
    op->P[0] = op->P[3] = (lambda + lambdaA) * s;
    op->P[1] = op->P[2] = lambdaA * s;
  }
  if (numPsf > 0) PetscCall(locatePsfPoints(c, psfLocal, P->psfCells));

  /* L = S^2 M and the row sums of squares of L */
  PetscCall(createPriorFactor(c, &op->L));
  PetscCall(PetscCalloc1(op->numCells, rowSq));
  {
    PetscInt rStart;
    PetscCall(MatGetOwnershipRange(op->L, &rStart, NULL));
    for (PetscInt e = 0; e < op->numCells; e++) {
      const PetscScalar *vals;
      PetscInt           ncols;
      PetscCall(MatGetRow(op->L, rStart + e, &ncols, NULL, &vals));
      for (PetscInt j = 0; j < ncols; j++) (*rowSq)[e] += PetscRealPart(vals[j] * PetscConj(vals[j]));
      PetscCall(MatRestoreRow(op->L, rStart + e, &ncols, NULL, &vals));
    }
  }

  /* Memory of the largest rank, with the Jacobian: rank 0 holds Q (n x rMax), B, its copy and Z (rMax x rMax), and the dense K
   * of the check. With -im_posterior_rank 0, rMax is the largest basis that fits the limit on rank 0. */
  {
    const PetscReal z = (PetscReal)sizeof(PetscScalar), d = (PetscReal)sizeof(PetscReal), n = (PetscReal)op->n;
    MatInfo         info;
    PetscReal       bytes, total;

    PetscCall(MatGetInfo(op->L, MAT_LOCAL, &info));
    bytes = (PetscReal)info.memory + 3.0 * d * n * IM_POSTERIOR_BLOCK;
    bytes += 2.0 * z * (PetscReal)op->numData * IM_POSTERIOR_BLOCK + 2.0 * z * (PetscReal)op->nPar * IM_POSTERIOR_BLOCK;
    bytes += z * (PetscReal)op->nPar * (PetscReal)(3 + numModes + numPsf * nc) + 2.0 * d * (PetscReal)op->nPar;
    if (imParams->posteriorCheck) {
      bytes += d * n * (PetscReal)(IM_POSTERIOR_BLOCK + 1) + 2.0 * d * (PetscReal)op->nPar;
      if (op->rank == 0) bytes += d * n * n;
    }
    if (imParams->posteriorRank > 0) {
      *rMax = PetscMin(imParams->posteriorRank, op->n);
    } else {
      PetscInt r = 0;
      if (op->rank == 0) {
        const PetscReal avail = imParams->jacobianMemory * IM_GIB - jacobianMemory - bytes;
        if (avail > 0.0) r = (PetscInt)((-d * n + PetscSqrtReal(d * d * n * n + 12.0 * d * avail)) / (6.0 * d));
        r = PetscMin(r, op->n);
      }
      PetscCallMPI(MPI_Bcast(&r, 1, MPIU_INT, 0, comm));
      PetscCheck(r >= PetscMin(IM_POSTERIOR_BLOCK, op->n), comm, PETSC_ERR_USER_INPUT,
                 "-im_posterior: -im_jacobian_memory %s GiB leaves room for %" PetscInt_FMT
                 " eigenpairs on rank 0, fewer than %d: raise the limit, use more ranks or set -im_posterior_rank",
                 formatCompactReal(imParams->jacobianMemory), r, IM_POSTERIOR_BLOCK);
      *rMax = r;
    }
    P->rankLimit = *rMax;
    if (op->rank == 0) bytes += d * n * (PetscReal)(*rMax) + 3.0 * d * (PetscReal)(*rMax) * (PetscReal)(*rMax);
    PetscCallMPI(MPI_Allreduce(&bytes, &P->memory, 1, MPIU_REAL, MPIU_MAX, comm));
    total = jacobianMemory + P->memory;
    PetscCheck(total <= imParams->jacobianMemory * IM_GIB, comm, PETSC_ERR_USER_INPUT,
               "-im_posterior needs %.2f GiB on one rank with the Jacobian, above -im_jacobian_memory %s GiB: lower -im_posterior_rank, "
               "use more ranks or raise the limit",
               (double)(total / IM_GIB), formatCompactReal(imParams->jacobianMemory));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Checks the posterior inputs before the Jacobian.
 */
PetscErrorCode checkPosteriorInputs(InversionContext *c, PetscInt numData, PetscReal jacobianMemory) {
  PetscFunctionBeginUser;
  PosteriorOperator op;
  ImPosterior       P;
  PetscInt          psfLocal[IM_MAX_PSF_POINTS], rMax;
  PetscReal        *rowSq = NULL;

  PetscCall(setupPosterior(c, numData, jacobianMemory, &op, &P, psfLocal, &rowSq, &rMax));
  PetscCall(PetscFree(rowSq));
  PetscCall(MatDestroy(&op.L));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Linearized posterior of the regularized problem at the model of the Jacobian.
 */
PetscErrorCode computePosterior(InversionContext *c, const ImJacobian *J, ImPosterior *P) {
  PetscFunctionBeginUser;
  const ImParams   *imParams = c->imParams;
  const PetscInt    nc       = imModelComponents(imParams);
  const PetscInt    numModes = imParams->posteriorModes, numPsf = imParams->numPsfPoints;
  const PetscReal   ln10 = PetscLogReal(10.0);
  MPI_Comm          comm = PetscObjectComm((PetscObject)c->dm);
  PosteriorOperator op;
  PetscInt          rMax, r = 0, numPairs = 0, lda, psfLocal[IM_MAX_PSF_POINTS];
  PetscReal        *Q = NULL, *B = NULL, *Z = NULL, *theta, *U, *reduction, *rowSq;
  PetscScalar      *modesArr = NULL, *psfArr = NULL, *prior, *post;
  PetscInt          ldm = 0, ldp = 0;
  PetscLogDouble    t0, t1, t2;

  PetscCall(PetscTime(&t0));
  PetscCall(setupPosterior(c, J->numData, J->memory, &op, P, psfLocal, &rowSq, &rMax));
  /* Operator work */
  PetscCall(MatDenseGetLDA(J->T, &lda));
  PetscCall(PetscBLASIntCast(PetscMax(lda, 1), &op.lda));
  PetscCall(MatDenseGetArrayRead(J->T, &op.T));
  for (PetscInt v = 0; v < nc; v++) {
    PetscCall(MatCreateVecs(op.L, &op.za[v], &op.ya[v]));
    PetscCall(VecDuplicate(op.za[v], &op.ta[v]));
  }
  PetscCall(PetscMalloc4((PetscCount)op.numData * IM_POSTERIOR_BLOCK, &op.omega, (PetscCount)op.numData * IM_POSTERIOR_BLOCK, &op.D,
                         (PetscCount)op.nPar * IM_POSTERIOR_BLOCK, &op.g, (PetscCount)op.nPar * IM_POSTERIOR_BLOCK, &op.w));

  /* Eigendecomposition of K */
  if (op.rank == 0) PetscCall(PetscMalloc1((PetscCount)op.n * rMax, &Q));
  if (op.rank == 0) PetscCall(PetscCalloc1((PetscCount)rMax * rMax, &B));
  PetscCall(randomizedBasis(&op, rMax, imParams->posteriorTol, Q, B, &r, &P->converged));
  P->numProducts = op.numProducts;
  PetscCall(PetscMalloc1(PetscMax(r, 1), &theta));
  if (op.rank == 0) {
    PetscCall(PetscMalloc1((PetscCount)r * r, &Z));
    for (PetscInt j = 0; j < r; j++) PetscCall(PetscArraycpy(&Z[(PetscCount)j * r], &B[(PetscCount)j * rMax], r));
    if (r > 0) PetscCall(symmetricEigen("V", r, Z, r, theta));
    PetscCall(sortDescending(r, Z, theta, &numPairs));
  }
  PetscCall(PetscFree(B));
  {
    PetscMPIInt nt;
    PetscCall(PetscMPIIntCast(r, &nt));
    PetscCallMPI(MPI_Bcast(theta, nt, MPIU_REAL, 0, comm));
    PetscCallMPI(MPI_Bcast(&numPairs, 1, MPIU_INT, 0, comm));
  }
  P->rank = numPairs;
  PetscCall(PetscMalloc1(PetscMax(numPairs, 1), &P->eigenvalues));
  PetscCall(PetscArraycpy(P->eigenvalues, theta, numPairs));
  for (PetscInt i = 0; i < numPairs; i++) P->numInformed += (theta[i] > 1.0) ? 1 : 0;
  PetscCall(PetscTime(&t1));
  P->tEigen = t1 - t0;

  /* Posterior products */
  PetscCall(PetscMalloc1((PetscCount)op.n * IM_POSTERIOR_BLOCK, &U));
  PetscCall(PetscCalloc1(op.nPar, &reduction));
  if (numModes > 0) {
    PetscCall(MatCreateDense(comm, op.nPar, PETSC_DECIDE, PETSC_DETERMINE, numModes, NULL, &P->modes));
    PetscCall(MatZeroEntries(P->modes));
    PetscCall(MatDenseGetLDA(P->modes, &ldm));
    PetscCall(MatDenseGetArray(P->modes, &modesArr));
  }
  if (numPsf > 0) {
    PetscCall(MatCreateDense(comm, op.nPar, PETSC_DECIDE, PETSC_DETERMINE, numPsf * nc, NULL, &P->psf));
    PetscCall(MatZeroEntries(P->psf));
    PetscCall(MatDenseGetLDA(P->psf, &ldp));
    PetscCall(MatDenseGetArray(P->psf, &psfArr));
  }
  PetscCall(accumulatePosterior(&op, Q, r, Z, theta, numPairs, reduction, modesArr, ldm, numModes, numPsf, psfLocal, psfArr, ldp, U));
  if (P->modes) PetscCall(MatDenseRestoreArray(P->modes, &modesArr));

  PetscCall(DMCreateGlobalVector(c->dmInversion, &P->priorStd));
  PetscCall(VecDuplicate(P->priorStd, &P->posteriorStd));
  PetscCall(VecGetArrayWrite(P->priorStd, &prior));
  PetscCall(VecGetArrayWrite(P->posteriorStd, &post));
  for (PetscInt e = 0; e < op.numCells; e++)
    for (PetscInt v = 0; v < nc; v++) {
      const PetscInt  k  = nc * e + v;
      const PetscReal pv = rowSq[e] * op.P[v * nc + v];
      prior[k]           = PetscSqrtReal(pv) / ln10;
      post[k]            = PetscSqrtReal(PetscMax(pv - reduction[k], 0.0)) / ln10;
    }
  PetscCall(PetscTime(&t2));
  P->tProducts = t2 - t1;

  /* Dense check: every eigenpair of K */
  if (imParams->posteriorCheck) {
    const PetscInt n  = op.n;
    PetscReal     *Kd = NULL, *KE, *thetaE, *redE, err[4] = {0.0, 0.0, 0.0, 0.0}, maxPrior = 0.0;
    PetscScalar   *psfE = NULL;
    PetscInt       numE = 0;
    PetscMPIInt    nt;

    PetscCall(PetscMalloc2((PetscCount)n * IM_POSTERIOR_BLOCK, &KE, n, &thetaE));
    if (op.rank == 0) PetscCall(PetscMalloc1((PetscCount)n * n, &Kd));
    for (PetscInt j0 = 0; j0 < n; j0 += IM_POSTERIOR_BLOCK) {
      const PetscInt nb = PetscMin(IM_POSTERIOR_BLOCK, n - j0);
      PetscCall(PetscArrayzero(U, (PetscCount)n * nb));
      for (PetscInt j = 0; j < nb; j++) U[(PetscCount)j * n + j0 + j] = 1.0;
      PetscCall(applyK(&op, U, nb, KE));
      if (op.rank == 0) PetscCall(PetscArraycpy(&Kd[(PetscCount)j0 * n], KE, (PetscCount)n * nb));
    }
    if (op.rank == 0) {
      PetscCall(symmetricEigen("V", n, Kd, n, thetaE));
      PetscCall(sortDescending(n, Kd, thetaE, &numE));
    }
    PetscCall(PetscMPIIntCast(n, &nt));
    PetscCallMPI(MPI_Bcast(thetaE, nt, MPIU_REAL, 0, comm));
    PetscCallMPI(MPI_Bcast(&numE, 1, MPIU_INT, 0, comm));
    PetscCall(PetscCalloc1(op.nPar, &redE));
    if (numPsf > 0) PetscCall(PetscCalloc1((PetscCount)ldp * numPsf * nc, &psfE));
    PetscCall(accumulatePosterior(&op, NULL, n, Kd, thetaE, numE, redE, NULL, 0, 0, numPsf, psfLocal, psfE, ldp, U));
    for (PetscInt i = 0; i < PetscMin(numPairs, numE); i++) err[0] = PetscMax(err[0], PetscAbsReal(theta[i] - thetaE[i]));
    if (numE > 0) err[0] /= thetaE[0];
    for (PetscInt e = 0; e < op.numCells; e++)
      for (PetscInt v = 0; v < nc; v++) {
        const PetscInt  k  = nc * e + v;
        const PetscReal pv = rowSq[e] * op.P[v * nc + v];
        const PetscReal se = PetscSqrtReal(PetscMax(pv - redE[k], 0.0)) / ln10;
        err[1]             = PetscMax(err[1], PetscAbsReal(PetscRealPart(post[k]) - se));
        maxPrior           = PetscMax(maxPrior, PetscRealPart(prior[k]));
      }
    for (PetscInt col = 0; col < numPsf * nc; col++)
      for (PetscInt k = 0; k < op.nPar; k++) {
        err[2] = PetscMax(err[2], PetscAbsScalar(psfArr[(PetscCount)col * ldp + k] - psfE[(PetscCount)col * ldp + k]));
        err[3] = PetscMax(err[3], PetscAbsScalar(psfE[(PetscCount)col * ldp + k]));
      }
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, err, 4, MPIU_REAL, MPIU_MAX, comm));
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &maxPrior, 1, MPIU_REAL, MPIU_MAX, comm));
    P->checkEigen = err[0];
    P->checkStd   = (maxPrior > 0.0) ? err[1] / maxPrior : err[1];
    if (numPsf > 0) P->checkPsf = (err[3] > 0.0) ? err[2] / err[3] : err[2];
    PetscCall(PetscFree(redE));
    PetscCall(PetscFree(psfE));
    PetscCall(PetscFree(Kd));
    PetscCall(PetscFree2(KE, thetaE));
    PetscCall(PetscTime(&t1));
    P->tCheck = t1 - t2;
  }
  PetscCall(VecRestoreArrayWrite(P->posteriorStd, &post));
  PetscCall(VecRestoreArrayWrite(P->priorStd, &prior));
  if (P->psf) PetscCall(MatDenseRestoreArray(P->psf, &psfArr));

  PetscCall(PetscFree(reduction));
  PetscCall(PetscFree(U));
  PetscCall(PetscFree(Z));
  PetscCall(PetscFree(theta));
  PetscCall(PetscFree(Q));
  PetscCall(PetscFree(rowSq));
  PetscCall(PetscFree4(op.omega, op.D, op.g, op.w));
  for (PetscInt v = 0; v < nc; v++) {
    PetscCall(VecDestroy(&op.za[v]));
    PetscCall(VecDestroy(&op.ya[v]));
    PetscCall(VecDestroy(&op.ta[v]));
  }
  PetscCall(MatDenseRestoreArrayRead(J->T, &op.T));
  PetscCall(MatDestroy(&op.L));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "Posterior" section of the run report.
 */
PetscErrorCode logPosterior(const InversionContext *c, const ImJacobian *J, const ImPosterior *P) {
  PetscFunctionBeginUser;
  const ImParams *imParams = c->imParams;
  MPI_Comm        comm     = PetscObjectComm((PetscObject)c->dm);

  PetscCall(logSection(comm, "Posterior"));
  if (imParams->anisotropy == IM_VTI)
    PetscCall(logKvf(comm, "Prior C_X^-1", "%.4g (lambda I + lambda_a A) = N_d / N (lambda I + lambda_a A)", (double)P->precision));
  else
    PetscCall(logKvf(comm, "Prior C_X^-1", "%.4g lambda I = N_d / N lambda I", (double)P->precision));
  if (P->rank > 0)
    PetscCall(logKvf(comm, "Eigenpairs", "%" PetscInt_FMT ", eigenvalues %.3e to %.3e", P->rank, (double)P->eigenvalues[0],
                     (double)P->eigenvalues[P->rank - 1]));
  else
    PetscCall(logKvStr(comm, "Eigenpairs", "0"));
  PetscCall(logKvf(comm, "Rank limit", "%" PetscInt_FMT " (%s)", P->rankLimit,
                   imParams->posteriorRank > 0 ? "-im_posterior_rank" : "memory of rank 0"));
  PetscCall(logKvf(comm, "Stop", "%s", P->converged ? "tolerance" : "rank limit reached"));
  PetscCall(logKvf(comm, "Eigenvalues above 1", "%" PetscInt_FMT, P->numInformed));
  PetscCall(logKvf(comm, "Products with K", "%s", formatGroupedInt(P->numProducts)));
  PetscCall(logKvf(comm, "Memory per rank", "%.3g GiB (with the Jacobian %.3g GiB, limit %s GiB)", (double)(P->memory / IM_GIB),
                   (double)((J->memory + P->memory) / IM_GIB), formatCompactReal(imParams->jacobianMemory)));
  PetscCall(logKvf(comm, "Eigendecomposition", "%.1f s", (double)P->tEigen));
  PetscCall(logKvf(comm, "Posterior products", "%.1f s", (double)P->tProducts));
  if (imParams->posteriorCheck) {
    PetscCall(logSection(comm, "Posterior check"));
    PetscCall(logKvf(comm, "Eigenvalues", "max |error| %.3e of the largest", (double)P->checkEigen));
    PetscCall(logKvf(comm, "Posterior std", "max |error| %.3e of the largest prior std", (double)P->checkStd));
    if (P->checkPsf >= 0.0) PetscCall(logKvf(comm, "PSF", "max |error| %.3e of the largest value", (double)P->checkPsf));
    PetscCall(logKvf(comm, "Dense eigendecomposition", "%.1f s", (double)P->tCheck));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Frees the posterior.
 */
PetscErrorCode destroyPosterior(ImPosterior *P) {
  PetscFunctionBeginUser;
  PetscCall(PetscFree(P->eigenvalues));
  PetscCall(VecDestroy(&P->priorStd));
  PetscCall(VecDestroy(&P->posteriorStd));
  PetscCall(MatDestroy(&P->modes));
  PetscCall(MatDestroy(&P->psf));
  PetscFunctionReturn(PETSC_SUCCESS);
}
