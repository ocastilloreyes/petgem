/*
 * Filename: inversion_csem.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-11-26
 *
 * Description:
 * CSEM inversion problem of the im.csem kernel: the right-hand-side provider
 * (one transmitter per entry, total or secondary field) and the data
 * functional of the field and ratio components (Ex..Hz, Zij = Ei / Hj).
 */

/* PETSc libraries */
#include <petsc.h>
#include <petscdmplex.h>
#include <petscviewerhdf5.h>

/* PETGEM functions */
#include "assembly.h"
#include "common.h"
#include "constants.h"
#include "csem.h"
#include "csem_primary.h"
#include "grid.h"
#include "inversion.h"
#include "inversion_internal.h"
#include "receiver_interp.h"

/**
 * @brief Right-hand-side provider data of the CSEM inversion.
 */
typedef struct {
  const ImParams       *imParams;          /**< Inversion parameters (sources). */
  const CsemBackground *background;        /**< Background of the secondary formulation; NULL for the total field. */
  Vec                   materialsId;       /**< Per-cell material-id Vec. */
  CsemPrimary           primary;           /**< Primary field of every frequency (secondary formulation). */
  Vec (*recvPrimary)[NUM_RECEIVER_FIELDS]; /**< Primary E and H at the receivers per frequency (parallel, like recv). */
} CsemRhs;

/**
 * @brief Data functional data of the CSEM inversion.
 */
typedef struct {
  const ImParams *imParams;                      /**< Inversion parameters (components, error level). */
  const char     *names[IM_NUM_DATA_COMPONENTS]; /**< Names of the fitted components. */
  Vec (*dObs)[IM_NUM_DATA_COMPONENTS];           /**< Observed data per frequency and component (sequential). */
  Vec (*W)[IM_NUM_DATA_COMPONENTS];              /**< Data weights 1 / max(errorLevel |dObs|, e), 0 for missing data (sequential). */
} CsemData;

/**
 * @brief Primary field of every frequency, its values at the receivers and
 *        the secondary right-hand side matrices.
 *
 * sigma_b is compared with the starting model (X = 0). E_p,h is set on the
 * free cells and on the cells with sigma != sigma_b.
 *
 * @param[in,out] r  Provider data; primary and recvPrimary are set here.
 * @param[in,out] c  Inversion context; conductivity and B are set here.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode setupPrimaryField(CsemRhs *r, InversionContext *c) {
  PetscFunctionBeginUser;
  const ImParams *imParams = r->imParams;
  const PetscInt  numCells = c->grid.cellEnd - c->grid.cellStart;
  MPI_Comm        comm     = PetscObjectComm((PetscObject)c->dm);
  CsemSourceSet  *sets;
  PetscBool      *freeCells;
  Vec             b, X;

  PetscCall(VecDuplicate(c->X0, &X));
  PetscCall(VecZeroEntries(X));
  PetscCall(applyLogToSigma(c->dmInversion, c->dmConductivity, X, c->X0, c->conductivity, &c->grid, c->graph));
  PetscCall(VecDestroy(&X));
  PetscCall(createCsemPrimary(r->background, c->dm, &c->grid, c->conductivity, r->materialsId, &r->primary));

  PetscCall(PetscMalloc2(imParams->numFreqs, &sets, numCells, &freeCells));
  for (PetscInt i = 0; i < numCells; i++) freeCells[i] = c->graph->isFixed[i] ? PETSC_FALSE : PETSC_TRUE;
  if (r->primary.type == CSEM_PRIMARY_LAYERED)
    for (PetscInt k = 0; k < imParams->numFreqs; k++)
      for (PetscInt j = 0; j < csemNumDipoles(&imParams->imSources[k].set); j++) {
        const CsemSource *src    = &imParams->imSources[k].set.sourceArray[j];
        PetscBool         inFree = PETSC_FALSE;
        PetscCall(csemSourceInCells(c->dm, &c->grid, freeCells, src, &inFree));
        PetscCheck(!inFree, comm, PETSC_ERR_ARG_WRONG,
                   "runCsemInversion: record %" PetscInt_FMT " of entry %" PetscInt_FMT
                   " at (%g, %g, %g) touches a free cell; the layered secondary formulation needs the source cells in -im_fixed_materials",
                   j + 1, k + 1, (double)src->position[0], (double)src->position[1], (double)src->position[2]);
      }

  for (PetscInt k = 0; k < imParams->numFreqs; k++) sets[k] = imParams->imSources[k].set;
  PetscCall(computeCsemPrimary(imParams->numFreqs, sets, c->dm, &c->grid, freeCells, &r->primary));
  PetscCall(PetscFree2(sets, freeCells));

  PetscCall(createRhsVector(c->dm, &b));
  for (PetscInt k = 0; k < imParams->numFreqs; k++) PetscCall(createRhsMatrix(b, 1, &c->B[k]));
  PetscCall(VecDestroy(&b));

  PetscCall(PetscCalloc1(imParams->numFreqs, &r->recvPrimary));
  for (PetscInt k = 0; k < imParams->numFreqs; k++) {
    PetscCall(createReceiverFields(c->Q, r->recvPrimary[k]));
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++) PetscCall(VecZeroEntries(r->recvPrimary[k][fld]));
    PetscCall(addCsemPrimaryAtReceivers(&r->primary, k, 0, c->dm, c->Q, c->receivers, r->recvPrimary[k]));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Right-hand side of every frequency (InversionRhsProvider.setup).
 *
 * Total field: the source of each frequency. Secondary field: the primary
 * field (setupPrimaryField); the right-hand sides are assembled with the model.
 *
 * @param[in,out] ctx  CsemRhs.
 * @param[in,out] c    Inversion context; B is set here.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode csemRhsSetup(void *ctx, InversionContext *c) {
  PetscFunctionBeginUser;
  CsemRhs *r = (CsemRhs *)ctx;

  if (r->background) {
    PetscCall(setupPrimaryField(r, c));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  for (PetscInt k = 0; k < r->imParams->numFreqs; k++)
    PetscCall(assembleCsemRhs(r->imParams->imSources[k].set, c->dm, &c->grid, c->iwmu[k], &c->B[k]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Secondary right-hand side of every frequency for the current
 *        conductivity (InversionRhsProvider.refill).
 *
 * @param[in,out] ctx  CsemRhs.
 * @param[in,out] c    Inversion context; B is set here.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode csemRhsRefill(void *ctx, InversionContext *c) {
  PetscFunctionBeginUser;
  CsemRhs *r = (CsemRhs *)ctx;
  PetscCall(assembleCsemSecondaryRhs(&r->primary, c->dm, &c->grid, c->conductivity, c->B));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adds the primary fields of one frequency at the receivers
 *        (InversionRhsProvider.addReceiverPrimary).
 *
 * @param[in]     ctx  CsemRhs.
 * @param[in,out] c    Inversion context; recv is updated here.
 * @param[in]     k    Frequency index.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode csemAddReceiverPrimary(void *ctx, InversionContext *c, PetscInt k) {
  PetscFunctionBeginUser;
  CsemRhs *r = (CsemRhs *)ctx;
  for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++)
    if (c->recv[0][fld]) PetscCall(VecAXPY(c->recv[0][fld], 1.0, r->recvPrimary[k][fld]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adds E_p,h of one frequency to a local solution
 *        (InversionRhsProvider.addPrimaryField).
 *
 * @param[in]     ctx     CsemRhs.
 * @param[in]     c       Inversion context.
 * @param[in]     k       Frequency index.
 * @param[in]     col     Right-hand side (0).
 * @param[in,out] xLocal  Local solution; x_s + E_p,h on return.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode csemAddPrimaryField(void *ctx, InversionContext *c, PetscInt k, PetscInt col, Vec xLocal) {
  PetscFunctionBeginUser;
  CsemRhs *r = (CsemRhs *)ctx;
  (void)c;
  PetscCall(VecAXPY(xLocal, 1.0, r->primary.Ep[k][col]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the field formulation (InversionRhsProvider.log).
 *
 * @param[in] ctx  CsemRhs.
 * @param[in] c    Inversion context.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode csemRhsLog(void *ctx, InversionContext *c) {
  PetscFunctionBeginUser;
  CsemRhs *r = (CsemRhs *)ctx;
  PetscCall(logCsemFormulation(PetscObjectComm((PetscObject)c->dm), &r->primary));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Observed data and data weights of every frequency
 *        (InversionDataFunctional.setup).
 *
 * Weights 1 / max(errorLevel |dObs|, e), e the standard error of
 * /observed/<component>_error when the observed-data file holds it (external
 * mode) and the value is not NaN; missing (NaN) data get weight 0.
 *
 * @param[in,out] ctx      CsemData; dObs and W are set here.
 * @param[in]     c        Inversion context.
 * @param[out]    numData  2 x the observed values that are not missing.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode csemDataSetup(void *ctx, InversionContext *c, PetscInt *numData) {
  PetscFunctionBeginUser;
  CsemData       *data         = (CsemData *)ctx;
  const ImParams *imParams     = data->imParams;
  const PetscInt  numReceivers = c->Q->numReceivers;
  const PetscInt  numFreqs     = imParams->numFreqs;
  const PetscReal errorLevel   = imParams->errorLevel;
  const char     *file         = (imParams->observedFile[0] != '\0') ? imParams->observedFile : imParams->common.inputFile;
  PetscScalar    *dObs;
  PetscReal      *err;
  char            errors[256], fitted[512];
  PetscInt        numFitted;

  PetscCall(loadObservedDataset(imParams, numReceivers, &dObs));
  PetscCall(PetscCalloc2(numFreqs, &data->dObs, numFreqs, &data->W));
  PetscCall(PetscMalloc1(numFreqs * numReceivers, &err));
  errors[0] = '\0';
  fitted[0] = '\0';
  *numData  = 0;
  for (PetscInt i = 0; i < imParams->numComponents; i++) {
    PetscBool found = PETSC_FALSE;
    char      one[64];

    numFitted = 0;

    if (imParams->observedMode == OBS_EXTERNAL) {
      char name[32];
      PetscCall(PetscSNPrintf(name, sizeof(name), "%s_error", imDataComponentNames[imParams->components[i]]));
      PetscCall(readObservedDataset(file, name, numFreqs, numReceivers, PETSC_FALSE, err, &found));
      if (found) {
        PetscCall(PetscStrlcat(errors, (errors[0] == '\0') ? "/observed/" : ", /observed/", sizeof(errors)));
        PetscCall(PetscStrlcat(errors, name, sizeof(errors)));
      }
    }
    for (PetscInt k = 0; k < numFreqs; k++) {
      const PetscScalar *obs = &dObs[(i * numFreqs + k) * numReceivers];
      PetscScalar       *d, *w;

      PetscCall(VecCreateSeq(PETSC_COMM_SELF, numReceivers, &data->dObs[k][i]));
      PetscCall(VecDuplicate(data->dObs[k][i], &data->W[k][i]));
      PetscCall(VecGetArray(data->dObs[k][i], &d));
      PetscCall(VecGetArray(data->W[k][i], &w));
      for (PetscInt r = 0; r < numReceivers; r++) {
        const PetscBool missing = (PetscBool)(PetscIsNanReal(PetscRealPart(obs[r])) || PetscIsNanReal(PetscImaginaryPart(obs[r])));
        const PetscReal absVal  = missing ? 0.0 : PetscAbsScalar(obs[r]);
        PetscReal       sigma   = absVal * errorLevel;

        if (found && !PetscIsNanReal(err[k * numReceivers + r])) sigma = PetscMax(sigma, err[k * numReceivers + r]);
        d[r] = missing ? 0.0 : obs[r];
        w[r] = (!missing && sigma > 0.0) ? 1.0 / sigma : 0.0;
        if (!missing) numFitted++;
      }
      PetscCall(VecRestoreArray(data->W[k][i], &w));
      PetscCall(VecRestoreArray(data->dObs[k][i], &d));
    }
    *numData += 2 * numFitted;
    PetscCall(PetscSNPrintf(one, sizeof(one), "%s%s %s", i ? ", " : "", imDataComponentNames[imParams->components[i]],
                            formatGroupedInt(numFitted)));
    PetscCall(PetscStrlcat(fitted, one, sizeof(fitted)));
  }
  PetscCall(PetscFree(err));
  PetscCall(PetscFree(dObs));
  if (errors[0] != '\0') {
    PetscCall(logKvf(PetscObjectComm((PetscObject)c->dm), "Standard errors", "max(error, error level x |d|), error from %s", errors));
  } else {
    PetscCall(logKvStr(PetscObjectComm((PetscObject)c->dm), "Standard errors", "error level x |d|"));
  }
  PetscCall(logKvf(PetscObjectComm((PetscObject)c->dm), "Data fitted", "%s (%s real)", fitted, formatGroupedInt(*numData)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Fitted data of one data component from the fields at the receivers
 *        (InversionDataFunctional.predicted).
 *
 * Field components are copied; impedance components are the ratio of two
 * fields.
 *
 * @param[in]     ctx  CsemData.
 * @param[in,out] c    Inversion context; dPre is set here from recv.
 * @param[in]     k    Frequency index.
 * @param[in]     i    Data component.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode csemComponentData(void *ctx, InversionContext *c, PetscInt k, PetscInt i) {
  PetscFunctionBeginUser;
  CsemData          *data = (CsemData *)ctx;
  ReceiverField      num, den;
  const PetscScalar *e, *h = NULL;
  PetscScalar       *p;
  PetscInt           n;

  (void)k;
  imDataComponentFields(data->imParams->components[i], &num, &den);
  if (den == NUM_RECEIVER_FIELDS) {
    PetscCall(VecCopy(c->recv[0][num], c->dPre));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(VecGetLocalSize(c->dPre, &n));
  PetscCall(VecGetArrayRead(c->recv[0][num], &e));
  PetscCall(VecGetArrayRead(c->recv[0][den], &h));
  PetscCall(VecGetArray(c->dPre, &p));
  for (PetscInt r = 0; r < n; r++) p[r] = e[r] / h[r];
  PetscCall(VecRestoreArray(c->dPre, &p));
  PetscCall(VecRestoreArrayRead(c->recv[0][den], &h));
  PetscCall(VecRestoreArrayRead(c->recv[0][num], &e));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Derivatives of the fitted components with respect to the fields at the
 *        receivers of this rank (InversionDataFunctional.derivative).
 *
 * 1 for a field component; 1 / H and -E / H^2 for Zij = E / H.
 *
 * @param[in]  ctx  CsemData.
 * @param[in]  c    Inversion context (recv of entry k).
 * @param[in]  k    Entry index.
 * @param[out] d    Derivatives, layout of InversionDataFunctional.derivative.
 * @param[out] w    Data weights.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode csemDerivative(void *ctx, InversionContext *c, PetscInt k, PetscScalar *d, PetscReal *w) {
  PetscFunctionBeginUser;
  CsemData *data = (CsemData *)ctx;
  PetscInt  start, end;

  PetscCall(VecGetOwnershipRange(c->dPre, &start, &end));
  for (PetscInt i = 0; i < data->imParams->numComponents; i++) {
    const PetscInt     n = end - start;
    ReceiverField      num, den;
    const PetscScalar *e = NULL, *h = NULL, *wt;

    imDataComponentFields(data->imParams->components[i], &num, &den);
    if (den != NUM_RECEIVER_FIELDS) {
      PetscCall(VecGetArrayRead(c->recv[0][num], &e));
      PetscCall(VecGetArrayRead(c->recv[0][den], &h));
    }
    PetscCall(VecGetArrayRead(data->W[k][i], &wt));
    for (PetscInt r = 0; r < n; r++) {
      PetscScalar *dr = &d[(i * n + r) * NUM_RECEIVER_FIELDS];

      w[i * n + r] = PetscRealPart(wt[start + r]);
      for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++) dr[fld] = 0.0;
      if (den == NUM_RECEIVER_FIELDS) {
        dr[num] = 1.0;
      } else {
        dr[num] = 1.0 / h[r];
        dr[den] = -e[r] / (h[r] * h[r]);
      }
    }
    PetscCall(VecRestoreArrayRead(data->W[k][i], &wt));
    if (den != NUM_RECEIVER_FIELDS) {
      PetscCall(VecRestoreArrayRead(c->recv[0][den], &h));
      PetscCall(VecRestoreArrayRead(c->recv[0][num], &e));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes the error_level attribute of the inversion output
 *        (InversionDataFunctional.writeAttributes).
 *
 * @param[in] ctx     CsemData.
 * @param[in] viewer  HDF5 viewer of the output file.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode csemWriteAttributes(void *ctx, PetscViewer viewer) {
  PetscFunctionBeginUser;
  const CsemData *data = (const CsemData *)ctx;

  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "error_level", PETSC_REAL, &data->imParams->errorLevel));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Weighted misfit of one data component.
 *
 * Sum over receivers of rho(|W (dObs - d)|) with d = c->dPre (imMisfitTerm).
 * With adjoint, adds J^T a to c->adjSrc, with a = imAdjointFactor and J the
 * derivative of d with respect to the fields at the receivers.
 *
 * @param[in,out] c        Inversion context.
 * @param[in]     data     CsemData.
 * @param[in]     k        Frequency index.
 * @param[in]     i        Data component.
 * @param[in]     adjoint  PETSC_TRUE to add the adjoint source.
 * @param[out]    misfit   Misfit and sum of |W (dObs - d)|^2, summed over ranks.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode weightedMisfit(InversionContext *c, const CsemData *data, PetscInt k, PetscInt i, PetscBool adjoint,
                                     PetscReal misfit[2]) {
  PetscFunctionBeginUser;
  const PetscScalar  iwmu  = c->iwmu[k];
  const PetscReal    huber = data->imParams->huber;
  ReceiverField      num, den;
  const PetscScalar *pre, *d, *w, *e = NULL, *h = NULL;
  PetscScalar       *aNum = NULL, *aDen = NULL;
  PetscInt           start, end;
  PetscReal          local[2] = {0.0, 0.0};

  imDataComponentFields(data->imParams->components[i], &num, &den);
  PetscCall(VecGetOwnershipRange(c->dPre, &start, &end));
  PetscCall(VecGetArrayRead(c->dPre, &pre));
  PetscCall(VecGetArrayRead(data->dObs[k][i], &d));
  PetscCall(VecGetArrayRead(data->W[k][i], &w));
  if (adjoint) {
    PetscCall(VecGetArray(c->adjSrc[0][num], &aNum));
    if (den != NUM_RECEIVER_FIELDS) {
      PetscCall(VecGetArray(c->adjSrc[0][den], &aDen));
      PetscCall(VecGetArrayRead(c->recv[0][num], &e));
      PetscCall(VecGetArrayRead(c->recv[0][den], &h));
    }
  }
  for (PetscInt r = 0; r < end - start; r++) {
    const PetscInt    rGlobal = start + r; /* global receiver index into the sequential dObs and W */
    const PetscScalar resid   = d[rGlobal] - pre[r];
    const PetscReal   wr      = PetscRealPart(w[rGlobal]);
    const PetscScalar dtD     = wr * resid;
    const PetscReal   t2      = PetscRealPart(dtD * PetscConj(dtD));
    PetscReal         psi;
    local[0] += imMisfitTerm(t2, huber, &psi);
    local[1] += t2;
    if (!adjoint) continue;
    {
      const PetscScalar a = imAdjointFactor(c, k, i * c->Q->numReceivers + rGlobal, wr, psi, resid);
      if (den == NUM_RECEIVER_FIELDS) {
        aNum[r] += (num >= RECV_HX) ? a / iwmu : a;
      } else {
        aNum[r] += a / h[r];
        aDen[r] -= a * e[r] / (h[r] * h[r] * iwmu);
      }
    }
  }
  if (adjoint) {
    PetscCall(VecRestoreArray(c->adjSrc[0][num], &aNum));
    if (den != NUM_RECEIVER_FIELDS) {
      PetscCall(VecRestoreArrayRead(c->recv[0][den], &h));
      PetscCall(VecRestoreArrayRead(c->recv[0][num], &e));
      PetscCall(VecRestoreArray(c->adjSrc[0][den], &aDen));
    }
  }
  PetscCall(VecRestoreArrayRead(data->W[k][i], &w));
  PetscCall(VecRestoreArrayRead(data->dObs[k][i], &d));
  PetscCall(VecRestoreArrayRead(c->dPre, &pre));
  PetscCallMPI(MPI_Allreduce(local, misfit, 2, MPIU_REAL, MPI_SUM, PetscObjectComm((PetscObject)c->dm)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Misfit of one frequency summed over the fitted components
 *        (InversionDataFunctional.misfit).
 *
 * @param[in]     ctx      CsemData.
 * @param[in,out] c        Inversion context; dPre and, with adjoint, adjSrc are set here.
 * @param[in]     k        Frequency index.
 * @param[in]     adjoint  PETSC_TRUE to add the adjoint source.
 * @param[out]    misfit   Misfit of the frequency.
 * @param[out]    chi2     Sum of |W (dObs - d)|^2 of the frequency.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode csemMisfit(void *ctx, InversionContext *c, PetscInt k, PetscBool adjoint, PetscReal *misfit, PetscReal *chi2) {
  PetscFunctionBeginUser;
  CsemData *data = (CsemData *)ctx;

  *misfit = 0.0;
  *chi2   = 0.0;
  for (PetscInt i = 0; i < data->imParams->numComponents; i++) {
    PetscReal m[2];
    PetscCall(csemComponentData(ctx, c, k, i));
    PetscCall(weightedMisfit(c, data, k, i, adjoint, m));
    *misfit += m[0];
    *chi2 += m[1];
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief CSEM inversion driver (im.csem).
 *
 * One right-hand side per entry, the transmitter of imParams->imSources[k];
 * with background, the secondary right-hand side is reassembled for every
 * model and the primary field is added at the receivers and to the solution
 * of the gradient.
 */
PetscErrorCode runCsemInversion(const ImParams *imParams, const DM dm, const Grid *grid, Vec conductivity, Vec materialsId, Vec receivers,
                                const CsemBackground *background, InversionStats *stats) {
  PetscFunctionBeginUser;
  PetscReal *freqs;
  CsemRhs   *rhs;
  CsemData  *data;

  PetscCall(PetscMalloc1(imParams->numFreqs, &freqs));
  PetscCall(PetscNew(&rhs));
  PetscCall(PetscNew(&data));
  rhs->imParams    = imParams;
  rhs->background  = background;
  rhs->materialsId = materialsId;
  data->imParams   = imParams;
  for (PetscInt k = 0; k < imParams->numFreqs; k++) freqs[k] = imParams->imSources[k].freq;

  InversionProblem problem = {
      .simulationType = PETGEM_SIM_IM,
      .frequencies    = freqs,
      .fixedCells     = NULL,
      .rhs =
          {
              .numColumns         = 1,
              .ctx                = rhs,
              .setup              = csemRhsSetup,
              .refill             = background ? csemRhsRefill : NULL,
              .addReceiverPrimary = background ? csemAddReceiverPrimary : NULL,
              .addPrimaryField    = background ? csemAddPrimaryField : NULL,
              .log                = background ? csemRhsLog : NULL,
          },
      .data =
          {
              .numComponents   = imParams->numComponents,
              .componentNames  = data->names,
              .ctx             = data,
              .setup           = csemDataSetup,
              .misfit          = csemMisfit,
              .predicted       = csemComponentData,
              .derivative      = csemDerivative,
              .writeAttributes = csemWriteAttributes,
          },
  };
  for (PetscInt i = 0; i < imParams->numComponents; i++) {
    ReceiverField fields[2];
    data->names[i] = imDataComponentNames[imParams->components[i]];
    imDataComponentFields(imParams->components[i], &fields[0], &fields[1]);
    for (PetscInt j = 0; j < 2; j++)
      if (fields[j] != NUM_RECEIVER_FIELDS) problem.data.fields[fields[j]] = PETSC_TRUE;
  }

  PetscCall(runInversion(imParams, &problem, dm, grid, conductivity, materialsId, receivers, stats));

  for (PetscInt k = 0; k < imParams->numFreqs; k++) {
    if (background) PetscCall(destroyReceiverFields(rhs->recvPrimary[k]));
    for (PetscInt i = 0; i < imParams->numComponents; i++) {
      PetscCall(VecDestroy(&data->dObs[k][i]));
      PetscCall(VecDestroy(&data->W[k][i]));
    }
  }
  if (background) PetscCall(destroyCsemPrimary(&rhs->primary));
  PetscCall(PetscFree(rhs->recvPrimary));
  PetscCall(PetscFree2(data->dObs, data->W));
  PetscCall(PetscFree(rhs));
  PetscCall(PetscFree(data));
  PetscCall(PetscFree(freqs));
  PetscFunctionReturn(PETSC_SUCCESS);
}
