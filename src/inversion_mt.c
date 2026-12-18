/*
 * Filename: inversion_mt.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-11-26
 *
 * Description:
 * MT inversion problem of the im.mt kernel: the right-hand-side provider of
 * the two polarizations, the impedance and tipper data functional, the
 * observed data and their standard errors, and the cells held fixed.
 */

/* C libraries */
#include <math.h>
#include <string.h>

/* PETSc libraries */
#include <petsc.h>
#include <petscdmplex.h>
#include <petscviewerhdf5.h>

/* PETGEM functions */
#include "common.h"
#include "constants.h"
#include "grid.h"
#include "inversion.h"
#include "inversion_internal.h"
#include "inversion_mt.h"
#include "mt.h"
#include "mt_transfer.h"
#include "receiver_interp.h"
#include "trace.h"

/**
 * @brief Right-hand-side provider data of the MT inversion.
 */
typedef struct {
  const ImMtParams *imMtParams;  /**< MT inversion options and frequencies. */
  IS                faces;       /**< Local boundary faces. */
  const MtBoxFace  *tags;        /**< Box face of each entry of faces. */
  PetscInt          numFixed[2]; /**< Cells fixed by the boundary faces and by the core box. */
  Mt1DProfile       profile;     /**< Layered conductivity of the lateral faces. */
  PetscInt          numNodes1D;  /**< 1D nodes of the last frequency. */
} MtRhs;

/**
 * @brief Data functional data of the MT inversion.
 */
typedef struct {
  const ImMtParams *imMtParams;             /**< MT inversion options (components, floors). */
  const char       *names[MT_NUM_TRANSFER]; /**< Names of the fitted components. */
  PetscScalar      *dObs;                   /**< Observed data, numComponents x numFreqs x numReceivers; 0 for missing data. */
  PetscReal        *W;                      /**< Data weights 1 / standard error, same layout; 0 for missing data. */
} MtData;

/**
 * @brief Resolves the -im_mt_components names into transfer-function components.
 *
 * Names are case-insensitive and may not repeat. The names are freed here.
 *
 * @param[in,out] names       Component names given on the command line.
 * @param[in]     n           Number of names.
 * @param[out]    imMtParams  MT inversion options; components and
 *                            numComponents are set here.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode setMtComponents(char *names[], PetscInt n, ImMtParams *imMtParams) {
  PetscFunctionBeginUser;
  PetscCheck(n > 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG, "-im_mt_components needs at least one component");
  for (PetscInt i = 0; i < n; i++) {
    PetscInt found = -1;
    for (PetscInt c = 0; c < MT_NUM_TRANSFER && found < 0; c++) {
      PetscBool eq;
      PetscCall(PetscStrcasecmp(names[i], mtTransferNames[c], &eq));
      if (eq) found = c;
    }
    PetscCheck(found >= 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG, "-im_mt_components: unknown component '%s' (Zxx Zxy Zyx Zyy Tzx Tzy)",
               names[i]);
    for (PetscInt j = 0; j < i; j++)
      PetscCheck(imMtParams->components[j] != (MtTransfer)found, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG, "-im_mt_components: '%s' repeated",
                 names[i]);
    imMtParams->components[i] = (MtTransfer)found;
    PetscCall(PetscFree(names[i]));
  }
  imMtParams->numComponents = n;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Fields of both polarizations at one local receiver.
 *
 * Fields without an array are set to 0.
 *
 * @param[in]  recv  recv[p][fld]: local array of the field at the receivers, or NULL.
 * @param[in]  r     Local receiver index.
 * @param[out] f     Fields of both polarizations.
 */
static void gatherReceiverFields(const PetscScalar *recv[IM_MAX_RHS_COLUMNS][NUM_RECEIVER_FIELDS], PetscInt r, MtReceiverFields *f) {
  for (PetscInt p = 0; p < MT_NUM_POLARIZATIONS; p++)
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++) f->field[p][fld] = recv[p][fld] ? recv[p][fld][r] : 0.0;
}

/**
 * @brief Right-hand sides of both polarizations for every frequency
 *        (InversionRhsProvider.setup).
 *
 * The conductivity is set to the starting model (X = 0), the 1D profile of
 * the lateral faces is built once and, per frequency, H(z) and the boundary
 * right-hand side are computed.
 *
 * @param[in,out] ctx  MtRhs; profile is set here.
 * @param[in,out] c    Inversion context; conductivity and B are set here.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode mtRhsSetup(void *ctx, InversionContext *c) {
  PetscFunctionBeginUser;
  MtRhs *r = (MtRhs *)ctx;
  Vec    X;

  PetscCall(VecDuplicate(c->X0, &X));
  PetscCall(VecZeroEntries(X));
  PetscCall(applyLogToSigma(c->dmInversion, c->dmConductivity, X, c->X0, c->conductivity, &c->grid, c->graph));
  PetscCall(VecDestroy(&X));

  PetscCall(buildMt1DProfile(c->dm, c->conductivity, r->faces, r->tags, &r->profile));
  for (PetscInt k = 0; k < c->numFreqs; k++) {
    MtParams  mtParams = r->imMtParams->mt;
    Mt1DField field;

    mtParams.frequency = c->problem->frequencies[k];
    PetscCall(solveMt1D(&r->profile, &mtParams, &field));
    PetscCall(assembleMtBoundaryRhs(mtParams.frequency, c->dm, &c->grid, r->faces, r->tags, &field, &c->B[k]));
    r->numNodes1D = field.numNodes;
    PetscCall(destroyMt1DField(&field));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "MT" section of the run report (InversionRhsProvider.log).
 *
 * @param[in] ctx  MtRhs.
 * @param[in] c    Inversion context.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode mtRhsLog(void *ctx, InversionContext *c) {
  PetscFunctionBeginUser;
  MtRhs             *r       = (MtRhs *)ctx;
  const Mt1DProfile *profile = &r->profile;
  MPI_Comm           comm    = PetscObjectComm((PetscObject)c->dm);
  PetscInt           numFaces, numFacesGlobal;

  PetscCall(ISGetLocalSize(r->faces, &numFaces));
  PetscCallMPI(MPI_Allreduce(&numFaces, &numFacesGlobal, 1, MPIU_INT, MPI_SUM, comm));
  PetscCall(logSection(comm, "MT"));
  PetscCall(logKvStr(comm, "Polarizations", "x, y"));
  PetscCall(logKvInt(comm, "Boundary faces", numFacesGlobal));
  PetscCall(logKvInt(comm, "1D nodes (last freq.)", r->numNodes1D));
  PetscCall(logKvInt(comm, "1D layers", profile->numLayers));
  for (PetscInt l = profile->numLayers - 1; l >= 0; l--) {
    char key[32];
    PetscCall(PetscSNPrintf(key, sizeof(key), "  Layer %" PetscInt_FMT, profile->numLayers - l));
    PetscCall(
        logKvf(comm, key, "z = [%g, %g] m, sigma = %g S/m", (double)profile->z[l], (double)profile->z[l + 1], (double)profile->sigma[l]));
  }
  PetscCall(logKvf(comm, "Fixed cells", "%s on Gamma_2..Gamma_6, %s outside the core box", formatGroupedInt(r->numFixed[0]),
                   formatGroupedInt(r->numFixed[1])));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Observed data and data weights of every frequency
 *        (InversionDataFunctional.setup).
 *
 * Weights 1 / standard error (loadMtObservedData); missing (NaN) data get
 * weight 0. Fails if a datum that is not missing has a zero standard error.
 *
 * @param[in,out] ctx      MtData; dObs and W are set here.
 * @param[in]     c        Inversion context.
 * @param[out]    numData  2 x the observed values that are not missing.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode mtDataSetup(void *ctx, InversionContext *c, PetscInt *numData) {
  PetscFunctionBeginUser;
  MtData        *data  = (MtData *)ctx;
  const PetscInt block = c->imParams->numFreqs * c->Q->numReceivers;
  const PetscInt n     = data->imMtParams->numComponents * block;
  PetscReal     *stdError;
  PetscInt       numFitted   = 0;
  char           fitted[512] = "";

  PetscCall(loadMtObservedData(c->imParams, data->imMtParams, c->Q->numReceivers, &data->dObs, &stdError));
  PetscCall(PetscMalloc1(n, &data->W));
  *numData = 0;
  for (PetscInt i = 0; i < n; i++) {
    const PetscBool missing =
        (PetscBool)(PetscIsNanReal(PetscRealPart(data->dObs[i])) || PetscIsNanReal(PetscImaginaryPart(data->dObs[i])));
    PetscCheck(missing || stdError[i] > 0.0, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
               "/observed/%s: zero standard error at frequency %" PetscInt_FMT ", receiver %" PetscInt_FMT
               " (give /observed/%s_error or a positive error floor)",
               data->names[i / block], (i % block) / c->Q->numReceivers, i % c->Q->numReceivers, data->names[i / block]);
    data->W[i] = missing ? 0.0 : 1.0 / stdError[i];
    if (missing)
      data->dObs[i] = 0.0;
    else
      numFitted++;
    if ((i + 1) % block == 0) {
      char one[64];

      PetscCall(PetscSNPrintf(one, sizeof(one), "%s%s %s", i + 1 > block ? ", " : "", data->names[i / block], formatGroupedInt(numFitted)));
      PetscCall(PetscStrlcat(fitted, one, sizeof(fitted)));
      *numData += 2 * numFitted;
      numFitted = 0;
    }
  }
  PetscCall(logKvf(PETSC_COMM_WORLD, "Data fitted", "%s (%s real)", fitted, formatGroupedInt(*numData)));
  PetscCall(PetscFree(stdError));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Misfit of one frequency over the fitted components and its adjoint
 *        source (InversionDataFunctional.misfit).
 *
 * Per receiver, Z and T of both polarizations (evalMtTransfer) and, for each
 * component d, rho(|W (dObs - d)|) (imMisfitTerm); with adjoint,
 * a = imAdjointFactor is propagated to the fields of both polarizations with
 * evalMtTransferDerivative, the H fields divided by i omega mu.
 *
 * @note The derivative of a component couples the two polarizations, so both
 *       columns of the adjoint right-hand side receive a source from every
 *       datum.
 *
 * @param[in]     ctx      MtData.
 * @param[in,out] c        Inversion context; with adjoint, adjSrc is updated here.
 * @param[in]     k        Frequency index.
 * @param[in]     adjoint  PETSC_TRUE to add the adjoint source.
 * @param[out]    misfit   Misfit of the frequency, summed over ranks.
 * @param[out]    chi2     Sum of |W (dObs - d)|^2 of the frequency, summed over ranks.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode mtMisfit(void *ctx, InversionContext *c, PetscInt k, PetscBool adjoint, PetscReal *misfit, PetscReal *chi2) {
  PetscFunctionBeginUser;
  MtData            *data         = (MtData *)ctx;
  const ImMtParams  *imMtParams   = data->imMtParams;
  const PetscInt     numReceivers = c->Q->numReceivers, numFreqs = c->numFreqs;
  const PetscScalar  iwmu                                          = c->iwmu[k];
  const PetscScalar *recv[IM_MAX_RHS_COLUMNS][NUM_RECEIVER_FIELDS] = {{NULL}};
  PetscScalar       *adj[IM_MAX_RHS_COLUMNS][NUM_RECEIVER_FIELDS]  = {{NULL}};
  const PetscReal    huber                                         = c->imParams->huber;
  PetscInt           start, end;
  PetscReal          local[2] = {0.0, 0.0}, sum[2];

  PetscCall(VecGetOwnershipRange(c->dPre, &start, &end));
  for (PetscInt p = 0; p < MT_NUM_POLARIZATIONS; p++)
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++) {
      if (!c->recv[p][fld]) continue;
      PetscCall(VecGetArrayRead(c->recv[p][fld], &recv[p][fld]));
      if (adjoint) PetscCall(VecGetArray(c->adjSrc[p][fld], &adj[p][fld]));
    }
  for (PetscInt r = 0; r < end - start; r++) {
    MtReceiverFields f;
    PetscScalar      Z[MT_NUM_IMPEDANCE], T[MT_NUM_TIPPER];

    gatherReceiverFields(recv, r, &f);
    evalMtTransfer(&f, Z, T);
    for (PetscInt i = 0; i < imMtParams->numComponents; i++) {
      const MtTransfer  comp  = imMtParams->components[i];
      const PetscInt    idx   = (i * numFreqs + k) * numReceivers + start + r;
      const PetscScalar pre   = (comp < MT_TZX) ? Z[comp] : T[comp - MT_TZX];
      const PetscScalar resid = data->dObs[idx] - pre;
      const PetscReal   wr    = data->W[idx];
      const PetscScalar dtD   = wr * resid;
      const PetscReal   t2    = PetscRealPart(dtD * PetscConj(dtD));
      PetscReal         psi;
      MtReceiverFields  d;

      local[0] += imMisfitTerm(t2, huber, &psi);
      local[1] += t2;
      if (!adjoint || wr == 0.0) continue;
      {
        const PetscScalar a = imAdjointFactor(c, k, i * numReceivers + start + r, wr, psi, resid);
        evalMtTransferDerivative(&f, comp, &d);
        for (PetscInt p = 0; p < MT_NUM_POLARIZATIONS; p++)
          for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++) {
            if (!adj[p][fld]) continue;
            adj[p][fld][r] += (fld >= RECV_HX) ? a * d.field[p][fld] / iwmu : a * d.field[p][fld];
          }
      }
    }
  }
  for (PetscInt p = 0; p < MT_NUM_POLARIZATIONS; p++)
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++) {
      if (!c->recv[p][fld]) continue;
      PetscCall(VecRestoreArrayRead(c->recv[p][fld], &recv[p][fld]));
      if (adjoint) PetscCall(VecRestoreArray(c->adjSrc[p][fld], &adj[p][fld]));
    }
  PetscCallMPI(MPI_Allreduce(local, sum, 2, MPIU_REAL, MPI_SUM, PetscObjectComm((PetscObject)c->dm)));
  *misfit = sum[0];
  *chi2   = sum[1];
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Derivatives of the fitted components with respect to the fields at the
 *        receivers of this rank (InversionDataFunctional.derivative).
 *
 * evalMtTransferDerivative of every component and receiver, both polarizations.
 *
 * @param[in]  ctx  MtData.
 * @param[in]  c    Inversion context (recv of frequency k).
 * @param[in]  k    Frequency index.
 * @param[out] d    Derivatives, layout of InversionDataFunctional.derivative.
 * @param[out] w    Data weights.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode mtDerivative(void *ctx, InversionContext *c, PetscInt k, PetscScalar *d, PetscReal *w) {
  PetscFunctionBeginUser;
  MtData            *data         = (MtData *)ctx;
  const ImMtParams  *imMtParams   = data->imMtParams;
  const PetscInt     numReceivers = c->Q->numReceivers, numFreqs = c->numFreqs;
  const PetscScalar *recv[IM_MAX_RHS_COLUMNS][NUM_RECEIVER_FIELDS] = {{NULL}};
  PetscInt           start, end;

  PetscCall(VecGetOwnershipRange(c->dPre, &start, &end));
  for (PetscInt p = 0; p < MT_NUM_POLARIZATIONS; p++)
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++)
      if (c->recv[p][fld]) PetscCall(VecGetArrayRead(c->recv[p][fld], &recv[p][fld]));
  for (PetscInt r = 0; r < end - start; r++) {
    MtReceiverFields f;

    gatherReceiverFields(recv, r, &f);
    for (PetscInt i = 0; i < imMtParams->numComponents; i++) {
      const PetscInt   n = end - start;
      MtReceiverFields df;

      w[i * n + r] = data->W[(i * numFreqs + k) * numReceivers + start + r];
      evalMtTransferDerivative(&f, imMtParams->components[i], &df);
      for (PetscInt p = 0; p < MT_NUM_POLARIZATIONS; p++)
        for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++)
          d[((i * n + r) * MT_NUM_POLARIZATIONS + p) * NUM_RECEIVER_FIELDS + fld] = recv[p][fld] ? df.field[p][fld] : 0.0;
    }
  }
  for (PetscInt p = 0; p < MT_NUM_POLARIZATIONS; p++)
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++)
      if (c->recv[p][fld]) PetscCall(VecRestoreArrayRead(c->recv[p][fld], &recv[p][fld]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief One fitted component at the receivers (InversionDataFunctional.predicted).
 *
 * @param[in]     ctx  MtData.
 * @param[in,out] c    Inversion context; dPre is set here from recv.
 * @param[in]     k    Frequency index.
 * @param[in]     i    Fitted component index.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode mtComponentData(void *ctx, InversionContext *c, PetscInt k, PetscInt i) {
  PetscFunctionBeginUser;
  MtData            *data                                          = (MtData *)ctx;
  const MtTransfer   comp                                          = data->imMtParams->components[i];
  const PetscScalar *recv[IM_MAX_RHS_COLUMNS][NUM_RECEIVER_FIELDS] = {{NULL}};
  PetscScalar       *p;
  PetscInt           n;

  (void)k;
  PetscCall(VecGetLocalSize(c->dPre, &n));
  for (PetscInt q = 0; q < MT_NUM_POLARIZATIONS; q++)
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++)
      if (c->recv[q][fld]) PetscCall(VecGetArrayRead(c->recv[q][fld], &recv[q][fld]));
  PetscCall(VecGetArray(c->dPre, &p));
  for (PetscInt r = 0; r < n; r++) {
    MtReceiverFields f;
    PetscScalar      Z[MT_NUM_IMPEDANCE], T[MT_NUM_TIPPER];
    gatherReceiverFields(recv, r, &f);
    evalMtTransfer(&f, Z, T);
    p[r] = (comp < MT_TZX) ? Z[comp] : T[comp - MT_TZX];
  }
  PetscCall(VecRestoreArray(c->dPre, &p));
  for (PetscInt q = 0; q < MT_NUM_POLARIZATIONS; q++)
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++)
      if (c->recv[q][fld]) PetscCall(VecRestoreArrayRead(c->recv[q][fld], &recv[q][fld]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes the error_floor_z and error_floor_t attributes of the
 *        inversion output (InversionDataFunctional.writeAttributes).
 *
 * @param[in] ctx     MtData.
 * @param[in] viewer  HDF5 viewer of the output file.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode mtWriteAttributes(void *ctx, PetscViewer viewer) {
  PetscFunctionBeginUser;
  const MtData *data = (const MtData *)ctx;

  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "error_floor_z", PETSC_REAL, &data->imMtParams->errorFloorZ));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "error_floor_t", PETSC_REAL, &data->imMtParams->errorFloorT));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Reads the MT inversion options.
 *
 * Defaults: components Zxx, Zxy, Zyx, Zyy; floors 0.05 (impedance) and 0.02
 * (tipper); no core box.
 */
PetscErrorCode readImMtParams(ImMtParams *imMtParams) {
  PetscFunctionBeginUser;
  PetscCall(PetscMemzero(imMtParams, sizeof(*imMtParams)));
  imMtParams->mt.refine1D   = MT_1D_REFINE;
  imMtParams->numComponents = MT_NUM_IMPEDANCE;
  for (PetscInt i = 0; i < MT_NUM_IMPEDANCE; i++) imMtParams->components[i] = (MtTransfer)i;
  imMtParams->errorFloorZ = 0.05;
  imMtParams->errorFloorT = 0.02;

  PetscOptionsBegin(PETSC_COMM_WORLD, NULL, "im.mt: MT inversion options (optional)", "PETGEM");
  {
    char     *names[MT_NUM_TRANSFER];
    PetscInt  n   = MT_NUM_TRANSFER;
    PetscBool set = PETSC_FALSE;
    PetscCall(PetscOptionsStringArray("-im_mt_components", "Fitted transfer functions: Zxx Zxy Zyx Zyy Tzx Tzy (comma-separated)", "im.mt",
                                      names, &n, &set));
    if (set) PetscCall(setMtComponents(names, n, imMtParams));
  }
  PetscCall(PetscOptionsReal("-im_mt_error_floor_z", "Relative impedance error floor on sqrt(|Zxy Zyx|)", "im.mt", imMtParams->errorFloorZ,
                             &imMtParams->errorFloorZ, NULL));
  PetscCall(PetscOptionsReal("-im_mt_error_floor_t", "Absolute tipper error floor", "im.mt", imMtParams->errorFloorT,
                             &imMtParams->errorFloorT, NULL));
  {
    PetscInt n = 2 * NUM_DIMENSIONS;
    PetscCall(PetscOptionsRealArray("-im_mt_core_box", "Core region xmin,xmax,ymin,ymax,zmin,zmax; cells outside it are held fixed",
                                    "im.mt", imMtParams->coreBox, &n, &imMtParams->coreBoxSet));
    PetscCheck(!imMtParams->coreBoxSet || n == 2 * NUM_DIMENSIONS, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
               "-im_mt_core_box needs 6 values (xmin,xmax,ymin,ymax,zmin,zmax), got %" PetscInt_FMT, n);
  }
  PetscOptionsEnd();

  PetscCheck(imMtParams->errorFloorZ >= 0.0 && imMtParams->errorFloorT >= 0.0, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
             "-im_mt_error_floor_z and -im_mt_error_floor_t must be >= 0");
  if (imMtParams->coreBoxSet)
    for (PetscInt d = 0; d < NUM_DIMENSIONS; d++)
      PetscCheck(imMtParams->coreBox[2 * d] < imMtParams->coreBox[2 * d + 1], PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
                 "-im_mt_core_box: min >= max in dimension %" PetscInt_FMT, d);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Reads the inversion frequencies from the bundle's /mt/freq dataset.
 */
PetscErrorCode loadImMtFrequencies(ImParams *imParams, ImMtParams *imMtParams) {
  PetscFunctionBeginUser;
  const char *file = imParams->common.inputFile;
  PetscInt    n;
  PetscReal  *freqs;

  PetscCall(loadMtFrequencies(&imParams->common, &n, &freqs));
  PetscCheck(n > 0 && n <= IM_MAX_FREQUENCIES, PETSC_COMM_WORLD, PETSC_ERR_FILE_UNEXPECTED,
             "loadImMtFrequencies: /mt/freq has %" PetscInt_FMT " entries, expected 1..%d (bundle %s)", n, IM_MAX_FREQUENCIES, file);
  for (PetscInt k = 0; k < n; k++) {
    PetscCheck(freqs[k] > 0.0, PETSC_COMM_WORLD, PETSC_ERR_FILE_UNEXPECTED,
               "loadImMtFrequencies: /mt/freq[%" PetscInt_FMT "] = %g is not positive (bundle %s)", k, (double)freqs[k], file);
    imMtParams->frequencies[k] = freqs[k];
  }
  imParams->numFreqs = n;
  PetscCall(PetscFree(freqs));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "MT frequencies" and "Inversion parameters"
 *        sections of the im.mt run report.
 */
PetscErrorCode logImMtSummary(const ImParams *imParams, const ImMtParams *imMtParams) {
  PetscFunctionBeginUser;
  MPI_Comm comm = PETSC_COMM_WORLD;
  char     line[1024], error[128];

  PetscCall(logSection(comm, "MT frequencies"));
  PetscCall(logKvInt(comm, "Number of frequencies", imParams->numFreqs));
  line[0] = '\0';
  for (PetscInt k = 0; k < imParams->numFreqs; k++) {
    if (k > 0) PetscCall(PetscStrlcat(line, ", ", sizeof(line)));
    PetscCall(PetscStrlcat(line, formatReal(imMtParams->frequencies[k]), sizeof(line)));
  }
  PetscCall(logKvStr(comm, "Frequencies (Hz)", line));
  if (imMtParams->coreBoxSet) {
    const PetscReal *b = imMtParams->coreBox;
    PetscCall(logKvf(comm, "Core box (m)", "x [%s, %s], y [%s, %s], z [%s, %s]", formatReal(b[0]), formatReal(b[1]), formatReal(b[2]),
                     formatReal(b[3]), formatReal(b[4]), formatReal(b[5])));
  } else {
    PetscCall(logKvStr(comm, "Core box (m)", "none"));
  }

  line[0] = '\0';
  for (PetscInt i = 0; i < imMtParams->numComponents; i++) {
    if (i > 0) PetscCall(PetscStrlcat(line, ", ", sizeof(line)));
    PetscCall(PetscStrlcat(line, mtTransferNames[imMtParams->components[i]], sizeof(line)));
  }
  PetscCall(PetscSNPrintf(error, sizeof(error), "Z %s sqrt(|Zxy Zyx|), T %s", formatReal(imMtParams->errorFloorZ),
                          formatReal(imMtParams->errorFloorT)));
  PetscCall(logInversionParameters(imParams, line, "Error floors", error));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Reads the observed transfer functions and their standard errors.
 *
 * The observed Zxy and Zyx are read for the impedance floor even when they
 * are not fitted; when absent, the floor is relative to |Zij|.
 */
PetscErrorCode loadMtObservedData(const ImParams *imParams, const ImMtParams *imMtParams, PetscInt numReceivers, PetscScalar **dObs,
                                  PetscReal **stdError) {
  PetscFunctionBeginUser;
  MPI_Comm       comm  = PETSC_COMM_WORLD;
  const char    *file  = (imParams->observedFile[0] != '\0') ? imParams->observedFile : imParams->common.inputFile;
  const PetscInt nc    = imMtParams->numComponents;
  const PetscInt block = imParams->numFreqs * numReceivers;
  PetscScalar   *ref;
  PetscReal     *err;
  PetscBool      hasZ = PETSC_FALSE;
  char           line[256], errors[256];

  PetscCheck(imParams->observedMode == OBS_EXTERNAL, comm, PETSC_ERR_ARG_WRONG,
             "im.mt reads /observed/<component> (-im_observed_mode external)");
  PetscCall(PetscMalloc1(nc * block, dObs));
  PetscCall(PetscMalloc1(nc * block, stdError));
  PetscCall(PetscMalloc2(2 * block, &ref, block, &err));
  line[0]   = '\0';
  errors[0] = '\0';
  for (PetscInt i = 0; i < nc; i++) {
    const char *name = mtTransferNames[imMtParams->components[i]];
    PetscBool   found;

    PetscCall(readObservedDataset(file, name, imParams->numFreqs, numReceivers, PETSC_TRUE, &(*dObs)[i * block], &found));
    PetscCheck(found, comm, PETSC_ERR_FILE_READ, "Cannot find /observed/%s in %s (see -im_mt_components)", name, file);
    PetscCall(PetscStrlcat(line, (i == 0) ? "/observed/" : ", /observed/", sizeof(line)));
    PetscCall(PetscStrlcat(line, name, sizeof(line)));
    if (imMtParams->components[i] < MT_TZX) hasZ = PETSC_TRUE;
  }

  for (PetscInt j = 0; j < 2 * block; j++) ref[j] = NAN;
  if (hasZ)
    for (PetscInt j = 0; j < 2; j++) {
      const MtTransfer comp = (j == 0) ? MT_ZXY : MT_ZYX;
      PetscBool        found;
      PetscCall(readObservedDataset(file, mtTransferNames[comp], imParams->numFreqs, numReceivers, PETSC_TRUE, &ref[j * block], &found));
    }

  for (PetscInt i = 0; i < nc; i++) {
    const MtTransfer comp = imMtParams->components[i];
    char             name[32];
    PetscBool        found;

    PetscCall(PetscSNPrintf(name, sizeof(name), "%s_error", mtTransferNames[comp]));
    PetscCall(readObservedDataset(file, name, imParams->numFreqs, numReceivers, PETSC_FALSE, err, &found));
    if (!found)
      for (PetscInt j = 0; j < block; j++) err[j] = NAN;
    else {
      PetscCall(PetscStrlcat(errors, (errors[0] == '\0') ? "/observed/" : ", /observed/", sizeof(errors)));
      PetscCall(PetscStrlcat(errors, name, sizeof(errors)));
    }
    for (PetscInt j = 0; j < block; j++)
      (*stdError)[i * block + j] =
          mtStandardError(comp, (*dObs)[i * block + j], ref[j], ref[block + j], err[j], imMtParams->errorFloorZ, imMtParams->errorFloorT);
  }
  PetscCall(PetscFree2(ref, err));

  PetscCall(logSection(comm, "Observed data"));
  PetscCall(logKvStr(comm, "Datasets", line));
  PetscCall(logKvInt(comm, "Number of receivers", numReceivers));
  if (errors[0] != '\0')
    PetscCall(logKvf(comm, "Standard errors", "max(error, floor), error from %s", errors));
  else
    PetscCall(logKvStr(comm, "Standard errors", "floor"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Flags the cells held fixed by the MT inversion.
 *
 * The cell of each boundary face off Gamma_1, then, with a core box, every
 * other cell whose centroid lies outside it.
 */
PetscErrorCode buildMtFixedCells(const DM dm, const Grid *grid, IS faces, const MtBoxFace *tags, const ImMtParams *imMtParams,
                                 PetscBool **fixedCells, PetscInt numFixed[2]) {
  PetscFunctionBeginUser;
  const PetscInt  numCells = grid->cellEnd - grid->cellStart;
  MPI_Comm        comm     = PetscObjectComm((PetscObject)dm);
  const PetscInt *idx;
  PetscInt        numFaces;

  PetscCall(PetscCalloc1(numCells, fixedCells));
  numFixed[0] = numFixed[1] = 0;
  PetscCall(ISGetLocalSize(faces, &numFaces));
  PetscCall(ISGetIndices(faces, &idx));
  for (PetscInt i = 0; i < numFaces; i++) {
    const PetscInt *support;
    PetscInt        c;

    if (tags[i] == MT_FACE_TOP) continue;
    PetscCall(DMPlexGetSupport(dm, idx[i], &support));
    c = support[0] - grid->cellStart;
    if (c < 0 || c >= numCells || (*fixedCells)[c]) continue;
    (*fixedCells)[c] = PETSC_TRUE;
    numFixed[0]++;
  }
  PetscCall(ISRestoreIndices(faces, &idx));

  if (imMtParams->coreBoxSet)
    for (PetscInt c = 0; c < numCells; c++) {
      const PetscReal *b      = imMtParams->coreBox;
      PetscBool        inside = PETSC_TRUE;
      Cell             cell;

      if ((*fixedCells)[c]) continue;
      PetscCall(extractCellCoordinates(dm, grid->cellStart + c, &cell));
      for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) {
        PetscReal x = 0.0;
        for (PetscInt v = 0; v < 4; v++) x += 0.25 * cell.coordinates[NUM_DIMENSIONS * v + d];
        if (x < b[2 * d] || x > b[2 * d + 1]) inside = PETSC_FALSE;
      }
      if (inside) continue;
      (*fixedCells)[c] = PETSC_TRUE;
      numFixed[1]++;
    }
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, numFixed, 2, MPIU_INT, MPI_SUM, comm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief MT inversion driver (im.mt).
 *
 * Classifies the boundary faces, flags the fixed cells and runs the shared
 * inversion driver with the two-polarization right-hand-side provider and
 * the transfer-function data functional.
 */
PetscErrorCode runMtInversion(const ImParams *imParams, const ImMtParams *imMtParams, const DM dm, const Grid *grid, Vec conductivity,
                              Vec materialsId, Vec receivers, InversionStats *stats) {
  PetscFunctionBeginUser;
  MtRhs      rhs  = {.imMtParams = imMtParams};
  MtData     data = {.imMtParams = imMtParams};
  MtBoxFace *tags;
  PetscBool *fixedCells;

  traceBeginStep(TRACE_STEP_BOUNDARY);
  PetscCall(getBoundaryFaces(dm, &rhs.faces));
  PetscCall(classifyMtBoxFaces(dm, rhs.faces, &tags));
  rhs.tags = tags;
  PetscCall(buildMtFixedCells(dm, grid, rhs.faces, tags, imMtParams, &fixedCells, rhs.numFixed));
  traceEndStep();

  InversionProblem problem = {
      .simulationType = PETGEM_SIM_IM_MT,
      .frequencies    = imMtParams->frequencies,
      .fixedCells     = fixedCells,
      .rhs =
          {
              .numColumns = MT_NUM_POLARIZATIONS,
              .ctx        = &rhs,
              .setup      = mtRhsSetup,
              .log        = mtRhsLog,
          },
      .data =
          {
              .numComponents   = imMtParams->numComponents,
              .componentNames  = data.names,
              .ctx             = &data,
              .setup           = mtDataSetup,
              .misfit          = mtMisfit,
              .predicted       = mtComponentData,
              .derivative      = mtDerivative,
              .writeAttributes = mtWriteAttributes,
          },
  };
  for (PetscInt i = 0; i < imMtParams->numComponents; i++) {
    data.names[i] = mtTransferNames[imMtParams->components[i]];
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++)
      if (mtTransferUsesField(imMtParams->components[i], (ReceiverField)fld)) problem.data.fields[fld] = PETSC_TRUE;
  }

  PetscCall(runInversion(imParams, &problem, dm, grid, conductivity, materialsId, receivers, stats));

  PetscCall(PetscFree(data.dObs));
  PetscCall(PetscFree(data.W));
  PetscCall(destroyMt1DProfile(&rhs.profile));
  PetscCall(PetscFree(fixedCells));
  PetscCall(PetscFree(tags));
  PetscCall(ISDestroy(&rhs.faces));
  PetscFunctionReturn(PETSC_SUCCESS);
}
