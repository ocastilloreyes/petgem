/*
 * Filename: inversion_jacobian.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-12-08
 *
 * Description:
 * Jacobian of the inversion data with respect to the cell parameters by
 * reciprocity: per frequency and receiver, one adjoint solve per vector of an
 * orthonormal basis of the adjoint sources of the receiver's data, shared by
 * every right-hand side of that frequency.
 */

/*
 * Notes:
 * A x_col = b_col, A = K - i omega mu Ms complex symmetric, d_j = f_j(Q x) with
 * the H rows of Q divided by i omega mu. The adjoint source of datum j in
 * column col is s_j,col = sum_fld (d f_j / d recv[col][fld]) Q_fld^T e_r, a
 * vector of the span of the receiver rows Q_fld^T e_r; with g_b an orthonormal
 * basis of the sources of receiver r in C^NUM_RECEIVER_FIELDS and
 * c_jb = g_b^H s_j,col,
 *   d d_j / d sigma_e = i omega mu sum_col sum_b c_jb lambda_b^T M_e x_col,
 *   lambda_b = A^-1 sum_fld g_b,fld Q_fld^T e_r.
 * MT impedances need 2 basis vectors per receiver, with the tipper 3.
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
#include "receiver_interp.h"
#include "trace.h"

/** @brief Columns of T per reduction to team 0 (reduceJacobian). */
#define JACOBIAN_REDUCE_COLUMNS 64

/**
 * @brief Work data of the entries of one frequency.
 *
 * Index helpers: member g of the group, component i, global receiver r,
 * column col, field or basis vector b, local cell e, model value v, cell dof j.
 */
typedef struct {
  PetscInt     size;  /**< Entries of the frequency. */
  PetscInt    *entry; /**< Entry k of every member. */
  PetscScalar *y;     /**< M_e x_col: ((((g numColumns + col) numCells + e) nc + v) numDof + j). */
  PetscScalar *s; /**< Adjoint sources in C^NUM_RECEIVER_FIELDS: (((g numComponents + i) numReceivers + r) numColumns + col) NRF + fld. */
  PetscScalar *coef;     /**< Coefficients of s in the basis, same layout with b for fld. */
  PetscReal   *w;        /**< Weights: (g numComponents + i) numReceivers + r. */
  PetscInt    *numBasis; /**< Basis vectors per receiver. */
  PetscScalar *basis;    /**< Orthonormal basis per receiver: (r NRF + b) NRF + fld. */
} JacobianGroup;

/**
 * @brief First positions in c->order of the runs of entries with the same frequency.
 *
 * @param[in]  c          Inversion context.
 * @param[out] numTeams  Number of frequencies.
 * @param[out] start      numTeams + 1 positions, the last c->numFreqs (caller frees).
 * @param[out] maxSize    Most entries of one frequency.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode frequencyGroups(const InversionContext *c, PetscInt *numTeams, PetscInt **start, PetscInt *maxSize) {
  PetscFunctionBeginUser;
  const PetscReal *freqs = c->problem->frequencies;
  PetscInt         n     = 0;

  PetscCall(PetscMalloc1(c->numFreqs + 1, start));
  for (PetscInt j = 0; j < c->numFreqs; j++)
    if (j == 0 || freqs[c->order[j]] != freqs[c->order[j - 1]]) (*start)[n++] = j;
  (*start)[n] = c->numFreqs;
  *numTeams   = n;
  *maxSize    = 0;
  for (PetscInt g = 0; g < n; g++) *maxSize = PetscMax(*maxSize, (*start)[g + 1] - (*start)[g]);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief y = M_e x_col of every local cell and column of the forward solutions c->X of one member.
 *
 * x_col is the local solution with 0 at the constrained dofs plus the
 * provider's primary field. With IM_VTI, M_e of sigma = diag(1, 1, 0) and of
 * diag(0, 0, 1).
 *
 * @param[in,out] c    Inversion context (elemental buffers).
 * @param[in]     k    Entry.
 * @param[out]    y    numColumns x numCells x nc x numDof values of the member.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode massTimesSolution(InversionContext *c, PetscInt k, PetscScalar *y) {
  PetscFunctionBeginUser;
  const InversionProblem *problem  = c->problem;
  const PetscInt          n        = c->grid.fem.numDofInCell;
  const PetscInt          nc       = imModelComponents(c->imParams);
  const PetscInt          numCells = c->grid.cellEnd - c->grid.cellStart;
  Vec                     xLocal[IM_MAX_RHS_COLUMNS];
  PetscSection            section;

  PetscCall(DMGetLocalSection(c->dm, &section));
  for (PetscInt col = 0; col < c->numColumns; col++) {
    Vec x;
    PetscCall(DMGetLocalVector(c->dm, &xLocal[col]));
    PetscCall(VecZeroEntries(xLocal[col]));
    PetscCall(MatDenseGetColumnVecRead(c->X, col, &x));
    PetscCall(DMGlobalToLocal(c->dm, x, INSERT_VALUES, xLocal[col]));
    PetscCall(MatDenseRestoreColumnVecRead(c->X, col, &x));
    if (problem->rhs.addPrimaryField) PetscCall(problem->rhs.addPrimaryField(problem->rhs.ctx, c, k, col, xLocal[col]));
  }
  for (PetscInt i = c->grid.cellStart; i < c->grid.cellEnd; i++) {
    const PetscInt e = i - c->grid.cellStart;
    Cell           cell;

    PetscCall(extractCellCoordinates(c->dm, i, &cell));
    cell.conductivity[0] = cell.conductivity[1] = 1.0;
    cell.conductivity[2]                        = (nc == 2) ? 0.0 : 1.0;
    PetscCall(computeElementalMatrices(&c->grid.fem, &cell, &c->quad3d, c->Me, c->Ke));
    if (nc == 2) {
      cell.conductivity[0] = cell.conductivity[1] = 0.0;
      cell.conductivity[2]                        = 1.0;
      PetscCall(computeElementalMatrices(&c->grid.fem, &cell, &c->quad3d, c->Mv, c->Ke));
    }
    for (PetscInt col = 0; col < c->numColumns; col++) {
      PetscInt     closureSize = n;
      PetscScalar *x_e         = NULL;

      PetscCall(DMPlexVecGetClosure(c->dm, section, xLocal[col], i, &closureSize, &x_e));
      for (PetscInt v = 0; v < nc; v++) {
        PetscReal  **M  = (v == 0) ? c->Me : c->Mv;
        PetscScalar *ye = &y[((col * numCells + e) * nc + v) * n];
        for (PetscInt j = 0; j < n; j++) {
          ye[j] = 0.0;
          for (PetscInt l = 0; l < n; l++) ye[j] += M[j][l] * x_e[l];
        }
      }
      PetscCall(DMPlexVecRestoreClosure(c->dm, section, xLocal[col], i, &closureSize, &x_e));
    }
  }
  for (PetscInt col = 0; col < c->numColumns; col++) PetscCall(DMRestoreLocalVector(c->dm, &xLocal[col]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief In-place sum over the ranks with the same result on every rank.
 */
PetscErrorCode allreduceIdentical(void *buf, PetscInt count, MPI_Datatype type, MPI_Comm comm) {
  PetscFunctionBeginUser;
  PetscMPIInt rank, n;

  PetscCall(PetscMPIIntCast(count, &n));
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  if (rank == 0)
    PetscCallMPI(MPI_Reduce(MPI_IN_PLACE, buf, n, type, MPIU_SUM, 0, comm));
  else
    PetscCallMPI(MPI_Reduce(buf, NULL, n, type, MPIU_SUM, 0, comm));
  PetscCallMPI(MPI_Bcast(buf, n, type, 0, comm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Orthonormal basis of the adjoint sources of every receiver and their coefficients.
 *
 * Modified Gram-Schmidt with reorthogonalization over the sources of the data
 * with W > 0; a source adds a vector when its residual exceeds
 * IM_JACOBIAN_BASIS_RTOL times its norm. Every rank computes the same basis.
 *
 * @param[in]     c   Inversion context.
 * @param[in,out] gr  Group; numBasis, basis and coef are set here.
 */
static void receiverBasis(const InversionContext *c, JacobianGroup *gr) {
  const PetscInt nr = c->Q->numReceivers, nComp = c->problem->data.numComponents, nCol = c->numColumns;
  const PetscInt NRF = NUM_RECEIVER_FIELDS;

  for (PetscInt r = 0; r < nr; r++) {
    PetscScalar *G  = &gr->basis[r * NRF * NRF];
    PetscInt     nb = 0;

    for (PetscInt g = 0; g < gr->size; g++)
      for (PetscInt i = 0; i < nComp; i++) {
        if (gr->w[(g * nComp + i) * nr + r] <= 0.0) continue;
        for (PetscInt col = 0; col < nCol; col++) {
          const PetscScalar *s = &gr->s[(((g * nComp + i) * nr + r) * nCol + col) * NRF];
          PetscScalar        v[NUM_RECEIVER_FIELDS];
          PetscReal          norm0 = 0.0, norm = 0.0;

          for (PetscInt f = 0; f < NRF; f++) {
            v[f] = s[f];
            norm0 += PetscRealPart(s[f] * PetscConj(s[f]));
          }
          if (norm0 == 0.0 || nb == NRF) continue;
          for (PetscInt pass = 0; pass < 2; pass++)
            for (PetscInt b = 0; b < nb; b++) {
              PetscScalar h = 0.0;
              for (PetscInt f = 0; f < NRF; f++) h += PetscConj(G[b * NRF + f]) * v[f];
              for (PetscInt f = 0; f < NRF; f++) v[f] -= h * G[b * NRF + f];
            }
          for (PetscInt f = 0; f < NRF; f++) norm += PetscRealPart(v[f] * PetscConj(v[f]));
          if (norm <= IM_JACOBIAN_BASIS_RTOL * IM_JACOBIAN_BASIS_RTOL * norm0) continue;
          norm = PetscSqrtReal(norm);
          for (PetscInt f = 0; f < NRF; f++) G[nb * NRF + f] = v[f] / norm;
          nb++;
        }
      }
    gr->numBasis[r] = nb;

    for (PetscInt g = 0; g < gr->size; g++)
      for (PetscInt i = 0; i < nComp; i++)
        for (PetscInt col = 0; col < nCol; col++) {
          const PetscInt     off = (((g * nComp + i) * nr + r) * nCol + col) * NRF;
          const PetscScalar *s   = &gr->s[off];
          for (PetscInt b = 0; b < nb; b++) {
            PetscScalar h = 0.0;
            for (PetscInt f = 0; f < NRF; f++) h += PetscConj(G[b * NRF + f]) * s[f];
            gr->coef[off + b] = h;
          }
        }
  }
}

/**
 * @brief Adjoint sources, weights and M_e x of every entry of one frequency.
 *
 * @param[in,out] c    Inversion context.
 * @param[in]     k0   Position in c->order of the first entry.
 * @param[in,out] gr   Group (size set); entry, y, s and w are set here.
 * @param[out]    wAll Weights of every datum, layout of the Jacobian columns (set for the entries of the group).
 * @param[in]     dLoc Work array of the derivative callback.
 * @param[in]     wLoc Work array of the derivative callback.
 * @param[in]     toZero Scatter of c->dPre to preAll on rank 0.
 * @param[in,out] preAll Work Vec of the scatter.
 * @param[in,out] dPre   Predicted data (rank 0).
 * @param[in,out] chi2   Sum of the squared weighted residuals, increased by the entries of the frequency.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode groupSources(InversionContext *c, PetscInt k0, JacobianGroup *gr, PetscReal *wAll, PetscScalar *dLoc, PetscReal *wLoc,
                                   VecScatter toZero, Vec preAll, PetscScalar *dPre, PetscReal *chi2) {
  PetscFunctionBeginUser;
  const InversionDataFunctional *data = &c->problem->data;
  const PetscInt                 nr = c->Q->numReceivers, nComp = data->numComponents, nCol = c->numColumns;
  const PetscInt                 NRF      = NUM_RECEIVER_FIELDS;
  const PetscInt                 nc       = imModelComponents(c->imParams);
  const PetscInt                 numCells = c->grid.cellEnd - c->grid.cellStart;
  const PetscInt                 nYMember = nCol * numCells * nc * c->grid.fem.numDofInCell;
  const PetscInt                 nSources = gr->size * nComp * nr * nCol * NRF;
  MPI_Comm                       comm     = PetscObjectComm((PetscObject)c->dm);
  PetscInt                       start, end;

  PetscCall(VecGetOwnershipRange(c->dPre, &start, &end));
  PetscCall(PetscArrayzero(gr->s, nSources));
  PetscCall(PetscArrayzero(gr->w, gr->size * nComp * nr));
  for (PetscInt g = 0; g < gr->size; g++) {
    const PetscInt    k    = c->order[k0 + g];
    const PetscScalar iwmu = c->iwmu[k];
    const PetscInt    nLoc = end - start;

    gr->entry[g] = k;
    PetscCall(forwardFrequency(c, k));
    PetscCall(collectPrediction(c, k, toZero, preAll, dPre, chi2));
    PetscCall(data->derivative(data->ctx, c, k, dLoc, wLoc));
    for (PetscInt i = 0; i < nComp; i++)
      for (PetscInt rl = 0; rl < nLoc; rl++) {
        const PetscInt r                = start + rl;
        gr->w[(g * nComp + i) * nr + r] = wLoc[i * nLoc + rl];
        for (PetscInt col = 0; col < nCol; col++)
          for (PetscInt f = 0; f < NRF; f++) {
            const PetscScalar d                                        = dLoc[((i * nLoc + rl) * nCol + col) * NRF + f];
            gr->s[(((g * nComp + i) * nr + r) * nCol + col) * NRF + f] = (f >= RECV_HX) ? d / iwmu : d;
          }
      }
    PetscCall(massTimesSolution(c, k, &gr->y[g * nYMember]));
  }
  PetscCall(allreduceIdentical(gr->s, nSources, MPIU_SCALAR, comm));
  PetscCall(allreduceIdentical(gr->w, gr->size * nComp * nr, MPIU_REAL, comm));
  for (PetscInt g = 0; g < gr->size; g++)
    for (PetscInt i = 0; i < nComp; i++)
      for (PetscInt r = 0; r < nr; r++) wAll[(i * c->numFreqs + gr->entry[g]) * nr + r] = gr->w[(g * nComp + i) * nr + r];
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adds the sensitivities of one block of adjoint solutions to T.
 *
 * @param[in,out] c     Inversion context.
 * @param[in]     gr    Group.
 * @param[in]     pairs Receiver and basis vector of every column of NX (2 per column).
 * @param[in]     NX    Adjoint solutions.
 * @param[in]     nq    Columns of NX.
 * @param[in,out] Tarr  Local rows of T (column-major).
 * @param[in]     lda   Leading dimension of Tarr.
 * @param[in]     S        Work array of numColumns x group size x nc values.
 * @param[in]     closure  Local closure indices of every cell (numDofInCell each; < 0 for constrained dofs).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode addBlockSensitivity(InversionContext *c, const JacobianGroup *gr, const PetscInt *pairs, Mat NX, PetscInt nq,
                                          PetscScalar *Tarr, PetscInt lda, PetscScalar *S, const PetscInt *closure) {
  PetscFunctionBeginUser;
  const PetscInt n = c->grid.fem.numDofInCell, nc = imModelComponents(c->imParams);
  const PetscInt nr = c->Q->numReceivers, nComp = c->problem->data.numComponents, nCol = c->numColumns;
  const PetscInt NRF      = NUM_RECEIVER_FIELDS;
  const PetscInt numCells = c->grid.cellEnd - c->grid.cellStart;
  const PetscInt nYMember = nCol * numCells * nc * n;
  PetscScalar    lam_e[FEM_MAX_ND_DOF];
  Vec            lamLocal;

  PetscCall(DMGetLocalVector(c->dm, &lamLocal));
  for (PetscInt q = 0; q < nq; q++) {
    const PetscInt     r = pairs[2 * q], b = pairs[2 * q + 1];
    const PetscScalar *la;
    Vec                lam;

    PetscCall(VecZeroEntries(lamLocal));
    PetscCall(MatDenseGetColumnVecRead(NX, q, &lam));
    PetscCall(DMGlobalToLocal(c->dm, lam, INSERT_VALUES, lamLocal));
    PetscCall(MatDenseRestoreColumnVecRead(NX, q, &lam));
    PetscCall(VecGetArrayRead(lamLocal, &la));
    for (PetscInt e = 0; e < numCells; e++) {
      for (PetscInt j = 0; j < n; j++) {
        const PetscInt idx = closure[e * n + j];
        lam_e[j]           = (idx >= 0) ? la[idx] : 0.0;
      }
      for (PetscInt g = 0; g < gr->size; g++) {
        const PetscScalar iwmu = c->iwmu[gr->entry[g]];
        for (PetscInt col = 0; col < nCol; col++)
          for (PetscInt v = 0; v < nc; v++) {
            const PetscScalar *ye  = &gr->y[g * nYMember + ((col * numCells + e) * nc + v) * n];
            PetscScalar        sum = 0.0;
            for (PetscInt j = 0; j < n; j++) sum += lam_e[j] * ye[j];
            S[(g * nCol + col) * nc + v] = iwmu * sum;
          }
      }
      for (PetscInt g = 0; g < gr->size; g++)
        for (PetscInt comp = 0; comp < nComp; comp++) {
          const PetscInt jd = (comp * c->numFreqs + gr->entry[g]) * nr + r;
          for (PetscInt v = 0; v < nc; v++) {
            PetscScalar sum = 0.0;
            for (PetscInt col = 0; col < nCol; col++)
              sum += gr->coef[(((g * nComp + comp) * nr + r) * nCol + col) * NRF + b] * S[(g * nCol + col) * nc + v];
            Tarr[(PetscCount)jd * lda + nc * e + v] += sum;
          }
        }
    }
    PetscCall(VecRestoreArrayRead(lamLocal, &la));
  }
  PetscCall(DMRestoreLocalVector(c->dm, &lamLocal));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adjoint right-hand sides sum_fld g_b,fld Q_fld^T e_r of a block of (receiver, basis vector) pairs.
 *
 * @param[in]  c      Inversion context.
 * @param[in]  gr     Group.
 * @param[in]  pairs  Receiver and basis vector of every column (2 per column).
 * @param[in]  nq     Columns.
 * @param[in]  e      Work Vec with the layout of c->dPre.
 * @param[out] NB     Right-hand sides.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode blockRhs(const InversionContext *c, const JacobianGroup *gr, const PetscInt *pairs, PetscInt nq, Vec e, Mat NB) {
  PetscFunctionBeginUser;
  const PetscInt NRF = NUM_RECEIVER_FIELDS;
  PetscInt       start, end;

  PetscCall(VecGetOwnershipRange(e, &start, &end));
  for (PetscInt q = 0; q < nq; q++) {
    const PetscInt     r = pairs[2 * q], b = pairs[2 * q + 1];
    const PetscScalar *g = &gr->basis[(r * NRF + b) * NRF];
    Vec                col;

    PetscCall(MatDenseGetColumnVecWrite(NB, q, &col));
    PetscCall(VecZeroEntries(col));
    for (PetscInt f = 0; f < NRF; f++) {
      if (!c->problem->data.fields[f]) continue;
      PetscCall(VecZeroEntries(e));
      if (r >= start && r < end) {
        PetscScalar *a;
        PetscCall(VecGetArray(e, &a));
        a[r - start] = g[f];
        PetscCall(VecRestoreArray(e, &a));
      }
      PetscCall(MatMultTransposeAdd(c->Q->mat[f], e, col, col));
    }
    PetscCall(MatDenseRestoreColumnVecWrite(NB, q, &col));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Scales T to W d d / d log(rho): rows by -sigma and the fixed-cell mask, columns by W.
 *
 * @param[in]     c     Inversion context.
 * @param[in]     wAll  Weight of every column.
 * @param[in,out] J     Jacobian.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode scaleJacobian(const InversionContext *c, const PetscReal *wAll, ImJacobian *J) {
  PetscFunctionBeginUser;
  const PetscInt     nc = imModelComponents(c->imParams), numCells = c->grid.cellEnd - c->grid.cellStart;
  PetscSection       sec;
  const PetscScalar *sigma, *mask;
  PetscScalar       *Tarr, *l;
  PetscInt           lda;

  PetscCall(PetscMalloc1(nc * numCells, &l));
  PetscCall(DMGetLocalSection(c->dmConductivity, &sec));
  PetscCall(VecGetArrayRead(c->conductivity, &sigma));
  PetscCall(VecGetArrayRead(c->notFixedMaskLocal, &mask));
  for (PetscInt i = c->grid.cellStart; i < c->grid.cellEnd; i++) {
    const PetscInt e = i - c->grid.cellStart;
    PetscInt       off;
    PetscCall(PetscSectionGetOffset(sec, i, &off));
    for (PetscInt v = 0; v < nc; v++) l[nc * e + v] = -PetscRealPart(sigma[off + 2 * v]) * PetscRealPart(mask[nc * e + v]);
  }
  PetscCall(VecRestoreArrayRead(c->notFixedMaskLocal, &mask));
  PetscCall(VecRestoreArrayRead(c->conductivity, &sigma));
  PetscCall(MatDenseGetLDA(J->T, &lda));
  PetscCall(MatDenseGetArray(J->T, &Tarr));
  for (PetscInt j = 0; j < J->numData; j++)
    for (PetscInt m = 0; m < nc * numCells; m++) Tarr[(PetscCount)j * lda + m] *= l[m] * wAll[j];
  PetscCall(MatDenseRestoreArray(J->T, &Tarr));
  PetscCall(PetscFree(l));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adds T of every other team to T of team 0, JACOBIAN_REDUCE_COLUMNS columns at a time.
 *
 * @param[in]     c  Inversion context.
 * @param[in,out] J  Jacobian: the columns of this team's entries on input, every column in team 0 on output.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode reduceJacobian(const InversionContext *c, ImJacobian *J) {
  PetscFunctionBeginUser;
  const PetgemTeams *teams = petgemTeams();
  const PetscInt     nc    = imModelComponents(c->imParams);
  const PetscInt     nb    = PetscMin(J->numData, JACOBIAN_REDUCE_COLUMNS);
  PetscInt           nRows, lda;
  PetscScalar       *Tarr, *buf, none = 0.0;
  PetscSF            sf;

  PetscCall(MatGetLocalSize(J->T, &nRows, NULL));
  PetscCall(MatDenseGetLDA(J->T, &lda));
  PetscCall(petgemTeamsCreateCellSf(teams, c->cellIndex, nc * nb, &sf));
  PetscCall(PetscMalloc1(nRows * nb + 1, &buf));
  PetscCall(MatDenseGetArray(J->T, &Tarr));
  for (PetscInt j0 = 0; j0 < J->numData; j0 += nb) {
    const PetscInt nq = PetscMin(nb, J->numData - j0);

    for (PetscInt m = 0; m < nRows; m++)
      for (PetscInt q = 0; q < nb; q++) buf[m * nb + q] = (q < nq) ? Tarr[(PetscCount)(j0 + q) * lda + m] : 0.0;
    if (teams->teamId == 0) {
      PetscCall(PetscSFReduceBegin(sf, MPIU_SCALAR, &none, buf, MPIU_SUM));
      PetscCall(PetscSFReduceEnd(sf, MPIU_SCALAR, &none, buf, MPIU_SUM));
      for (PetscInt m = 0; m < nRows; m++)
        for (PetscInt q = 0; q < nq; q++) Tarr[(PetscCount)(j0 + q) * lda + m] = buf[m * nb + q];
    } else {
      PetscCall(PetscSFReduceBegin(sf, MPIU_SCALAR, buf, &none, MPIU_SUM));
      PetscCall(PetscSFReduceEnd(sf, MPIU_SCALAR, buf, &none, MPIU_SUM));
    }
  }
  PetscCall(MatDenseRestoreArray(J->T, &Tarr));
  PetscCall(PetscFree(buf));
  PetscCall(PetscSFDestroy(&sf));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Memory of computeJacobian on the largest rank, checked against -im_jacobian_memory.
 */
PetscErrorCode checkJacobianMemory(InversionContext *c, PetscInt *numData, PetscReal *bytes) {
  PetscFunctionBeginUser;
  const InversionDataFunctional *data = &c->problem->data;
  const PetscInt                 nr = c->Q->numReceivers, nComp = data->numComponents, nCol = c->numColumns;
  const PetscInt                 NRF      = NUM_RECEIVER_FIELDS;
  const PetscInt                 nc       = imModelComponents(c->imParams);
  const PetscInt                 numCells = c->grid.cellEnd - c->grid.cellStart;
  const PetscInt                 numDof   = c->grid.fem.numDofInCell;
  const PetscInt                 batch    = c->imParams->jacobianBatch;
  const PetscReal                z        = (PetscReal)sizeof(PetscScalar);
  MPI_Comm                       comm     = PetscObjectComm((PetscObject)c->dm);
  PetscInt                       numTeams, maxSize, *groupStart, nParLocal, nDofLocal;
  PetscReal                      local;
  Vec                            bTemplate;

  *numData = nComp * c->numFreqs * nr;
  PetscCall(VecGetLocalSize(c->X0, &nParLocal));
  PetscCall(frequencyGroups(c, &numTeams, &groupStart, &maxSize));
  PetscCall(PetscFree(groupStart));
  PetscCall(createRhsVector(c->dm, &bTemplate));
  PetscCall(VecGetLocalSize(bTemplate, &nDofLocal));
  PetscCall(VecDestroy(&bTemplate));

  /* T, M_e x, closure indices, sources and coefficients (replicated), two blocks of solutions, two copies of T to write it, and
     with teams one block of columns of T to reduce */
  local = z * (PetscReal)nParLocal * (PetscReal)(*numData);
  local +=
      z * (PetscReal)maxSize * (PetscReal)(nCol * numCells * nc * numDof) + (PetscReal)sizeof(PetscInt) * (PetscReal)(numCells * numDof);
  local += 2.0 * z * (PetscReal)maxSize * (PetscReal)(nComp * nr * nCol * NRF) + z * (PetscReal)(nr * NRF * NRF);
  local += 2.0 * z * (PetscReal)nDofLocal * (PetscReal)batch;
  if (c->imParams->jacobianWrite) local += 2.0 * z * (PetscReal)nParLocal * (PetscReal)(*numData);
  if (petgemTeams()->numTeams > 1) local += z * (PetscReal)nParLocal * (PetscReal)PetscMin(*numData, JACOBIAN_REDUCE_COLUMNS);
  PetscCallMPI(MPI_Allreduce(&local, bytes, 1, MPIU_REAL, MPIU_MAX, comm));
  PetscCheck(*bytes <= c->imParams->jacobianMemory * IM_GIB, comm, PETSC_ERR_USER_INPUT,
             "-im_jacobian needs %.2f GiB on one rank, above -im_jacobian_memory %s GiB: use more ranks or raise the limit",
             (double)(*bytes / IM_GIB), formatCompactReal(c->imParams->jacobianMemory));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Jacobian of the data at the conductivity of the context.
 */
PetscErrorCode computeJacobian(InversionContext *c, ImJacobian *J, PetscScalar **dPre, PetscReal *rms) {
  PetscFunctionBeginUser;
  const InversionDataFunctional *data = &c->problem->data;
  const PetscInt                 nr = c->Q->numReceivers, nComp = data->numComponents, nCol = c->numColumns;
  const PetscInt                 NRF      = NUM_RECEIVER_FIELDS;
  const PetscInt                 nc       = imModelComponents(c->imParams);
  const PetscInt                 numCells = c->grid.cellEnd - c->grid.cellStart;
  const PetscInt                 numDof   = c->grid.fem.numDofInCell;
  const PetscInt                 batch    = c->imParams->jacobianBatch;
  MPI_Comm                       comm     = PetscObjectComm((PetscObject)c->dm);
  PetscInt                       numTeams = 0, maxSize = 0, *groupStart, *pairs, *closure, nLoc, nParLocal, nDofLocal, lda;
  PetscReal                     *wAll, *wLoc;
  PetscScalar                   *dLoc, *S, *Tarr;
  JacobianGroup                  gr;
  PetscLogDouble                 t0, t1, tWait, tNow;
  Vec                            bTemplate, e, preAll;
  Mat                            NB = NULL, NX = NULL;
  VecScatter                     toZero;
  PetscReal                      chi2 = 0.0;
  PetscMPIInt                    rank;

  PetscCheck(data->derivative, comm, PETSC_ERR_SUP, "-im_jacobian: the data functional of %s has no derivative",
             c->problem->simulationType);
  PetscCall(PetscMemzero(J, sizeof(*J)));
  PetscCall(checkJacobianMemory(c, &J->numData, &J->memory));
  PetscCall(VecGetLocalSize(c->X0, &nParLocal));
  PetscCheck(nParLocal == nc * numCells, PETSC_COMM_SELF, PETSC_ERR_PLIB, "%" PetscInt_FMT " model values for %" PetscInt_FMT " cells",
             nParLocal, numCells);
  PetscCall(VecGetLocalSize(c->dPre, &nLoc));
  PetscCall(frequencyGroups(c, &numTeams, &groupStart, &maxSize));
  PetscCheck(numTeams == c->numTasks, PETSC_COMM_SELF, PETSC_ERR_PLIB, "%" PetscInt_FMT " frequencies for %" PetscInt_FMT " tasks",
             numTeams, c->numTasks);
  PetscCall(createRhsVector(c->dm, &bTemplate));
  PetscCall(VecGetLocalSize(bTemplate, &nDofLocal));

  PetscCall(MatCreateDense(comm, nParLocal, PETSC_DECIDE, PETSC_DETERMINE, J->numData, NULL, &J->T));
  PetscCall(MatZeroEntries(J->T));
  PetscCall(MatDenseGetLDA(J->T, &lda));
  PetscCall(PetscMalloc2(nComp * nLoc * nCol * NRF, &dLoc, nComp * nLoc, &wLoc));
  PetscCall(PetscCalloc1(J->numData, &J->W));
  wAll = J->W;
  PetscCall(PetscMalloc1(maxSize * nCol * nc, &S));
  PetscCall(PetscMalloc4(maxSize, &gr.entry, maxSize * nCol * numCells * nc * numDof, &gr.y, maxSize * nComp * nr * nCol * NRF, &gr.s,
                         maxSize * nComp * nr * nCol * NRF, &gr.coef));
  PetscCall(PetscMalloc3(maxSize * nComp * nr, &gr.w, nr, &gr.numBasis, nr * NRF * NRF, &gr.basis));
  PetscCall(PetscMalloc1(2 * nr * NRF, &pairs));
  PetscCall(VecDuplicate(c->dPre, &e));
  PetscCall(PetscMalloc1(numCells * numDof, &closure));
  {
    PetscSection section;
    PetscCall(DMGetLocalSection(c->dm, &section));
    for (PetscInt i = c->grid.cellStart; i < c->grid.cellEnd; i++) {
      PetscInt numIdx, *idx;
      PetscCall(DMPlexGetClosureIndices(c->dm, section, section, i, PETSC_TRUE, &numIdx, &idx, NULL, NULL));
      PetscCheck(numIdx == numDof, PETSC_COMM_SELF, PETSC_ERR_PLIB,
                 "Cell %" PetscInt_FMT ": %" PetscInt_FMT " closure dofs, %" PetscInt_FMT " expected", i, numIdx, numDof);
      for (PetscInt j = 0; j < numDof; j++) closure[(i - c->grid.cellStart) * numDof + j] = (idx[j] >= 0) ? idx[j] : -1;
      PetscCall(DMPlexRestoreClosureIndices(c->dm, section, section, i, PETSC_TRUE, &numIdx, &idx, NULL, NULL));
    }
  }

  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  *dPre = NULL;
  if (rank == 0) PetscCall(PetscCalloc1(nComp * c->numFreqs * nr, dPre));
  PetscCall(VecScatterCreateToZero(c->dPre, &toZero, &preAll));
  PetscCall(PetscTime(&t0));
  PetscCall(refillOperatorData(c));
  PetscCall(PetscTime(&t1));
  c->tAssembly += t1 - t0;
  PetscCall(beginTaskRound(c));
  for (;;) {
    PetscInt       numPairs = 0, grp;
    PetscLogDouble tTask;

    PetscCall(nextTask(c, &grp));
    if (grp < 0) break;
    PetscCall(PetscTime(&tTask));
    gr.size = groupStart[grp + 1] - groupStart[grp];
    PetscCall(groupSources(c, groupStart[grp], &gr, wAll, dLoc, wLoc, toZero, preAll, *dPre, &chi2));
    receiverBasis(c, &gr);
    for (PetscInt r = 0; r < nr; r++) {
      J->maxBasis = PetscMax(J->maxBasis, gr.numBasis[r]);
      for (PetscInt b = 0; b < gr.numBasis[r]; b++) {
        pairs[2 * numPairs]     = r;
        pairs[2 * numPairs + 1] = b;
        numPairs++;
      }
    }
    J->numSolves += numPairs;

    for (PetscInt q0 = 0; q0 < numPairs; q0 += batch) {
      const PetscInt nq = PetscMin(batch, numPairs - q0);
      PetscInt       cols;

      if (NB) PetscCall(MatGetSize(NB, NULL, &cols));
      if (!NB || cols != nq) {
        PetscCall(MatDestroy(&NB));
        PetscCall(MatDestroy(&NX));
        PetscCall(createRhsMatrix(bTemplate, nq, &NB));
        PetscCall(createRhsMatrix(bTemplate, nq, &NX));
      }
      traceBeginOperation(TRACE_OP_RHS);
      PetscCall(blockRhs(c, &gr, &pairs[2 * q0], nq, e, NB));
      traceEndOperation();
      traceBeginOperation(TRACE_OP_ADJOINT_SOLVE);
      PetscCall(solveRhsBlock(c, c->ksp, NB, NX));
      traceEndOperation();
      PetscCall(PetscTime(&t0));
      traceBeginOperation(TRACE_OP_GRADIENT);
      PetscCall(MatDenseGetArray(J->T, &Tarr));
      PetscCall(addBlockSensitivity(c, &gr, &pairs[2 * q0], NX, nq, Tarr, lda, S, closure));
      PetscCall(MatDenseRestoreArray(J->T, &Tarr));
      traceEndOperation();
      PetscCall(PetscTime(&t1));
      J->tSensitivity += t1 - t0;
    }
    PetscCall(PetscTime(&t1));
    c->tBusy += t1 - tTask;
  }
  PetscCall(VecScatterDestroy(&toZero));
  PetscCall(VecDestroy(&preAll));
  PetscCall(PetscTime(&tWait));
  if (petgemTeams()->numTeams > 1) {
    const PetgemTeams *teams = petgemTeams();
    PetscMPIInt        n;

    PetscCall(PetscMPIIntCast(J->numData, &n));
    traceBeginOperation(TRACE_OP_TEAM_EXCHANGE);
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, wAll, n, MPIU_REAL, MPI_SUM, teams->peers));
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &J->numSolves, 1, MPIU_INT, MPI_SUM, teams->peers));
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &J->maxBasis, 1, MPIU_INT, MPI_MAX, teams->peers));
    PetscCall(sumOverTeams(&chi2, 1));
    PetscCall(reducePrediction(c, *dPre));
    traceEndOperation();
  }
  PetscCall(PetscTime(&tNow));
  c->tTeamWait += tNow - tWait;
  *rms = PetscSqrtReal(chi2 / (PetscReal)c->numData);
  PetscCall(scaleJacobian(c, wAll, J));
  PetscCall(MatAssemblyBegin(J->T, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(J->T, MAT_FINAL_ASSEMBLY));
  if (petgemTeams()->numTeams > 1) {
    PetscCall(PetscTime(&tWait));
    traceBeginOperation(TRACE_OP_TEAM_EXCHANGE);
    PetscCall(reduceJacobian(c, J));
    traceEndOperation();
    PetscCall(PetscTime(&tNow));
    c->tTeamWait += tNow - tWait;
  }

  PetscCall(MatDestroy(&NB));
  PetscCall(MatDestroy(&NX));
  PetscCall(VecDestroy(&e));
  PetscCall(VecDestroy(&bTemplate));
  PetscCall(PetscFree(pairs));
  PetscCall(PetscFree(closure));
  PetscCall(PetscFree3(gr.w, gr.numBasis, gr.basis));
  PetscCall(PetscFree4(gr.entry, gr.y, gr.s, gr.coef));
  PetscCall(PetscFree(S));
  PetscCall(PetscFree2(dLoc, wLoc));
  PetscCall(PetscFree(groupStart));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Exact sensitivity s_m = sum_j |T[m][j]|^2.
 */
PetscErrorCode jacobianSensitivity(const ImJacobian *J, Vec s) {
  PetscFunctionBeginUser;
  const PetscScalar *Tarr;
  PetscScalar       *sa;
  PetscInt           n, nRows, lda;

  PetscCall(VecGetLocalSize(s, &n));
  PetscCall(MatGetLocalSize(J->T, &nRows, NULL));
  PetscCheck(n == nRows, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Sensitivity Vec of %" PetscInt_FMT " values for %" PetscInt_FMT " rows", n,
             nRows);
  PetscCall(MatDenseGetLDA(J->T, &lda));
  PetscCall(MatDenseGetArrayRead(J->T, &Tarr));
  PetscCall(VecGetArray(s, &sa));
  for (PetscInt m = 0; m < n; m++) sa[m] = 0.0;
  for (PetscInt j = 0; j < J->numData; j++)
    for (PetscInt m = 0; m < n; m++) {
      const PetscScalar t = Tarr[(PetscCount)j * lda + m];
      sa[m] += PetscRealPart(t * PetscConj(t));
    }
  PetscCall(VecRestoreArray(s, &sa));
  PetscCall(MatDenseRestoreArrayRead(J->T, &Tarr));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Frees the Jacobian.
 */
PetscErrorCode destroyJacobian(ImJacobian *J) {
  PetscFunctionBeginUser;
  PetscCall(MatDestroy(&J->T));
  PetscCall(PetscFree(J->W));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "Jacobian" section of the run report.
 */
PetscErrorCode logJacobian(const InversionContext *c, const ImJacobian *J) {
  PetscFunctionBeginUser;
  MPI_Comm comm = PetscObjectComm((PetscObject)c->dm);
  PetscInt numParams;

  PetscCall(VecGetSize(c->X0, &numParams));
  PetscCall(logSection(comm, "Jacobian"));
  PetscCall(logKvf(comm, "Data", "%s complex (%s real rows)", formatGroupedInt(J->numData), formatGroupedInt(2 * J->numData)));
  PetscCall(logKvStr(comm, "Parameters", formatGroupedInt(numParams)));
  PetscCall(logKvf(comm, "Adjoint solves", "%s (at most %" PetscInt_FMT " per receiver and frequency), %" PetscInt_FMT " per block",
                   formatGroupedInt(J->numSolves), J->maxBasis, c->imParams->jacobianBatch));
  PetscCall(logKvf(comm, "Memory per rank", "%.3g GiB (limit %s GiB)", (double)(J->memory / IM_GIB),
                   formatCompactReal(c->imParams->jacobianMemory)));
  PetscCall(logKvf(comm, "Sensitivity products", "%.1f s", (double)J->tSensitivity));
  PetscFunctionReturn(PETSC_SUCCESS);
}
