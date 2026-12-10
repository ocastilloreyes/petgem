/*
 * Filename: inversion_io.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-10-09
 *
 * Description:
 * Input and output of the inversion: options, CSEM sources, observed data,
 * run report, results and VTU snapshots.
 */

/* C libraries */
#include <hdf5.h>
#include <stdio.h>
#include <string.h>

/* PETSc libraries */
#include <petscviewerhdf5.h>

/* PETGEM functions */
#include "common.h"
#include "constants.h"
#include "csem.h"
#include "grid.h"
#include "inversion.h"
#include "inversion_internal.h"
#include "io.h"

/**
 * @brief Resolves the -im_data_components names into data components.
 *
 * Names are case-insensitive and may not repeat. The names are freed here.
 *
 * @param[in,out] names     Component names given on the command line.
 * @param[in]     n         Number of names.
 * @param[out]    imParams  Inversion parameters; components and numComponents
 *                          are set here.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode setDataComponents(char *names[], PetscInt n, ImParams *imParams) {
  PetscFunctionBeginUser;
  PetscCheck(n > 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG, "-im_data_components needs at least one component");
  for (PetscInt i = 0; i < n; i++) {
    PetscInt found = -1;
    for (PetscInt c = 0; c < IM_NUM_DATA_COMPONENTS && found < 0; c++) {
      PetscBool eq;
      PetscCall(PetscStrcasecmp(names[i], imDataComponentNames[c], &eq));
      if (eq) found = c;
    }
    PetscCheck(found >= 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
               "-im_data_components: unknown component '%s' (Ex Ey Ez Hx Hy Hz Zxx Zxy Zyx Zyy)", names[i]);
    for (PetscInt j = 0; j < i; j++)
      PetscCheck(imParams->components[j] != (ImDataComponent)found, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
                 "-im_data_components: '%s' repeated", names[i]);
    imParams->components[i] = (ImDataComponent)found;
    PetscCall(PetscFree(names[i]));
  }
  imParams->numComponents = n;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes this rank's VTU piece: exploded tetrahedra with per-cell fields.
 *
 * Every cell carries its own 4 vertices, so no global point numbering is
 * needed. Ranks without cells write a valid empty piece.
 *
 * @param[in] filename   Output .vtu path.
 * @param[in] nCells     Number of owned cells.
 * @param[in] coords     Vertex coordinates, 12 reals per cell.
 * @param[in] numFields  Number of cell fields; the first is the active scalar.
 * @param[in] names      Field names.
 * @param[in] values     Field values per cell.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode writeVtuPiece(const char *filename, PetscInt nCells, const PetscReal *coords, PetscInt numFields,
                                    const char *const names[], const PetscReal *const values[]) {
  PetscFunctionBeginUser;
  FILE          *fp   = fopen(filename, "w");
  const PetscInt npts = 4 * nCells;

  PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "writeVtuPiece: cannot open %s", filename);
  fprintf(fp, "<?xml version=\"1.0\"?>\n");
  fprintf(fp, "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
  fprintf(fp, "  <UnstructuredGrid>\n");
  fprintf(fp, "    <Piece NumberOfPoints=\"%" PetscInt_FMT "\" NumberOfCells=\"%" PetscInt_FMT "\">\n", npts, nCells);
  fprintf(fp, "      <Points>\n");
  fprintf(fp, "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n");
  for (PetscInt p = 0; p < npts; p++) {
    fprintf(fp, "%.9g %.9g %.9g\n", (double)coords[3 * p], (double)coords[3 * p + 1], (double)coords[3 * p + 2]);
  }
  fprintf(fp, "        </DataArray>\n      </Points>\n");
  fprintf(fp, "      <Cells>\n");
  fprintf(fp, "        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n");
  for (PetscInt p = 0; p < npts; p++) fprintf(fp, "%" PetscInt_FMT " ", p);
  fprintf(fp, "\n        </DataArray>\n");
  fprintf(fp, "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n");
  for (PetscInt c = 1; c <= nCells; c++) fprintf(fp, "%" PetscInt_FMT " ", 4 * c);
  fprintf(fp, "\n        </DataArray>\n");
  fprintf(fp, "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n");
  for (PetscInt c = 0; c < nCells; c++) fprintf(fp, "10 "); /* VTK_TETRA */
  fprintf(fp, "\n        </DataArray>\n      </Cells>\n");
  fprintf(fp, "      <CellData Scalars=\"%s\">\n", names[0]);
  for (PetscInt f = 0; f < numFields; f++) {
    fprintf(fp, "        <DataArray type=\"Float64\" Name=\"%s\" format=\"ascii\">\n", names[f]);
    for (PetscInt c = 0; c < nCells; c++) fprintf(fp, "%.9g\n", (double)values[f][c]);
    fprintf(fp, "        </DataArray>\n");
  }
  fprintf(fp, "      </CellData>\n");
  fprintf(fp, "    </Piece>\n  </UnstructuredGrid>\n</VTKFile>\n");
  fclose(fp);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Name of the VTU piece of one rank, relative to the directory of the master file.
 *
 * @param[in]  stem  File stem.
 * @param[in]  rank  Rank.
 * @param[out] name  Piece name.
 * @param[in]  len   Size of name.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode vtuPieceName(const char *stem, PetscMPIInt rank, char *name, size_t len) {
  PetscFunctionBeginUser;
  PetscCall(PetscSNPrintf(name, len, "%s_r%04d.vtu", stem, rank));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes the master .pvtu file that references the pieces of all ranks.
 *
 * @param[in] filename   Master file.
 * @param[in] stem       File stem of the pieces.
 * @param[in] size       Number of ranks.
 * @param[in] numFields  Number of cell fields.
 * @param[in] names      Field names.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode writePvtuMaster(const char *filename, const char *stem, PetscMPIInt size, PetscInt numFields,
                                      const char *const names[]) {
  PetscFunctionBeginUser;
  FILE *fp = fopen(filename, "w");
  char  piece[PETSC_MAX_PATH_LEN];

  PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "writePvtuMaster: cannot open %s", filename);
  fprintf(fp, "<?xml version=\"1.0\"?>\n");
  fprintf(fp, "<VTKFile type=\"PUnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
  fprintf(fp, "  <PUnstructuredGrid GhostLevel=\"0\">\n");
  fprintf(fp, "    <PPoints>\n");
  fprintf(fp, "      <PDataArray type=\"Float64\" NumberOfComponents=\"3\"/>\n");
  fprintf(fp, "    </PPoints>\n");
  fprintf(fp, "    <PCells>\n");
  fprintf(fp, "      <PDataArray type=\"Int64\" Name=\"connectivity\"/>\n");
  fprintf(fp, "      <PDataArray type=\"Int64\" Name=\"offsets\"/>\n");
  fprintf(fp, "      <PDataArray type=\"UInt8\" Name=\"types\"/>\n");
  fprintf(fp, "    </PCells>\n");
  fprintf(fp, "    <PCellData Scalars=\"%s\">\n", names[0]);
  for (PetscInt f = 0; f < numFields; f++) fprintf(fp, "      <PDataArray type=\"Float64\" Name=\"%s\"/>\n", names[f]);
  fprintf(fp, "    </PCellData>\n");
  for (PetscMPIInt rank = 0; rank < size; rank++) {
    PetscCall(vtuPieceName(stem, rank, piece, sizeof(piece)));
    fprintf(fp, "    <Piece Source=\"%s\"/>\n", piece);
  }
  fprintf(fp, "  </PUnstructuredGrid>\n</VTKFile>\n");
  fclose(fp);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Copies a per-cell global Vec into a new named MPI Vec in the bundle cell order.
 *
 * @param[in]  src        Global Vec of a per-cell DM: bs values per owned cell, in cell order.
 * @param[in]  bs         Values per cell.
 * @param[in]  blocked    PETSC_TRUE to give the copy block size bs (one HDF5 row per cell).
 * @param[in]  cellIndex  Bundle cell index of every owned cell.
 * @param[in]  name       Name of the copy (HDF5 dataset name).
 * @param[out] out        The copy: bs values per cell, cells in the bundle order.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode createBundleOrderCopy(Vec src, PetscInt bs, PetscBool blocked, IS cellIndex, const char *name, Vec *out) {
  PetscFunctionBeginUser;
  PetscInt           localSize, globalSize, numCells;
  const PetscInt    *idx;
  const PetscScalar *v;

  PetscCall(VecGetLocalSize(src, &localSize));
  PetscCall(VecGetSize(src, &globalSize));
  PetscCall(ISGetLocalSize(cellIndex, &numCells));
  PetscCheck(localSize == bs * numCells, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ,
             "%s: %" PetscInt_FMT " local values for %" PetscInt_FMT " cells", name, localSize, numCells);
  PetscCall(VecCreate(PetscObjectComm((PetscObject)src), out));
  PetscCall(VecSetSizes(*out, PETSC_DECIDE, globalSize));
  if (blocked) PetscCall(VecSetBlockSize(*out, bs));
  PetscCall(VecSetType(*out, VECMPI));
  PetscCall(ISGetIndices(cellIndex, &idx));
  PetscCall(VecGetArrayRead(src, &v));
  for (PetscInt i = 0; i < numCells; i++)
    for (PetscInt j = 0; j < bs; j++) PetscCall(VecSetValue(*out, bs * idx[i] + j, v[bs * i + j], INSERT_VALUES));
  PetscCall(VecRestoreArrayRead(src, &v));
  PetscCall(ISRestoreIndices(cellIndex, &idx));
  PetscCall(VecAssemblyBegin(*out));
  PetscCall(VecAssemblyEnd(*out));
  PetscCall(PetscObjectSetName((PetscObject)*out, name));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Loads /log_perturbation of a previous inversion output into X.
 */
PetscErrorCode loadRestartModel(const char *file, IS cellIndex, PetscInt bs, Vec X) {
  PetscFunctionBeginUser;
  MPI_Comm        comm = PetscObjectComm((PetscObject)X);
  PetscViewer     viewer;
  Vec             saved;
  IS              from, to;
  VecScatter      scatter;
  PetscInt        n, N, nSaved, bsSaved, rstart, numCells;
  const PetscInt *idx;
  PetscBool       exists;

  PetscCall(PetscTestFile(file, 'r', &exists));
  PetscCheck(exists, comm, PETSC_ERR_FILE_OPEN, "-im_restart: cannot read %s", file);
  PetscCall(VecCreate(comm, &saved));
  PetscCall(PetscObjectSetName((PetscObject)saved, "log_perturbation"));
  PetscCall(PetscViewerHDF5Open(comm, file, FILE_MODE_READ, &viewer));
  PetscCall(VecLoad(saved, viewer));
  PetscCall(PetscViewerDestroy(&viewer));
  PetscCall(VecGetSize(saved, &nSaved));
  PetscCall(VecGetBlockSize(saved, &bsSaved));
  PetscCall(VecGetSize(X, &N));
  PetscCheck(nSaved == N && bsSaved == bs, comm, PETSC_ERR_FILE_UNEXPECTED,
             "-im_restart: %s holds %" PetscInt_FMT " cells with %" PetscInt_FMT " values each, the model has %" PetscInt_FMT
             " cells with %" PetscInt_FMT " (-im_anisotropy)",
             file, nSaved / bsSaved, bsSaved, N / bs, bs);

  PetscCall(VecGetLocalSize(X, &n));
  PetscCall(VecGetOwnershipRange(X, &rstart, NULL));
  PetscCall(ISGetLocalSize(cellIndex, &numCells));
  PetscCall(ISGetIndices(cellIndex, &idx));
  PetscCall(ISCreateBlock(comm, bs, numCells, idx, PETSC_COPY_VALUES, &from));
  PetscCall(ISRestoreIndices(cellIndex, &idx));
  PetscCall(ISCreateStride(comm, n, rstart, 1, &to));
  PetscCall(VecScatterCreate(saved, from, X, to, &scatter));
  PetscCall(VecScatterBegin(scatter, saved, X, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(scatter, saved, X, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterDestroy(&scatter));
  PetscCall(ISDestroy(&from));
  PetscCall(ISDestroy(&to));
  PetscCall(VecDestroy(&saved));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Reads one observed data component from /observed/<name>.
 *
 * The dataset is complex128 {r, i} of numFreqs x numReceivers. Read on rank 0
 * and broadcast.
 *
 * @param[in]  file          Observed data file.
 * @param[in]  name          Dataset name.
 * @param[in]  numFreqs      Number of frequencies.
 * @param[in]  numReceivers  Number of receivers.
 * @param[out] obs           Observed data, numFreqs x numReceivers.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode readObservedExternal(const char *file, const char *name, PetscInt numFreqs, PetscInt numReceivers, PetscScalar *obs) {
  PetscFunctionBeginUser;
  PetscBool found;

  PetscCall(readObservedDataset(file, name, numFreqs, numReceivers, PETSC_TRUE, obs, &found));
  PetscCheck(found, PETSC_COMM_WORLD, PETSC_ERR_FILE_READ, "Cannot find /observed/%s in %s (see -im_data_components)", name, file);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Reads the observed data components from an fm.csem responses file.
 *
 * Source k of /sources/src{k}/fields gives row k - 1 of each component. Read on
 * every rank.
 *
 * @param[in]  file          fm.csem responses file.
 * @param[in]  imParams      Inversion parameters (data components,
 *                           frequencies).
 * @param[in]  numReceivers  Number of receivers.
 * @param[out] obs           Observed data; component i, frequency k starts at
 *                           (i * numFreqs + k) * numReceivers.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode readObservedFmNative(const char *file, const ImParams *imParams, PetscInt numReceivers, PetscScalar *obs) {
  PetscFunctionBeginUser;
  const char *const fieldNames[NUM_RECEIVER_FIELDS] = {"Ex", "Ey", "Ez", "Hx", "Hy", "Hz"};
  const PetscInt    numFreqs                        = imParams->numFreqs;
  PetscViewer       viewer;

  PetscCall(PetscViewerHDF5Open(PETSC_COMM_SELF, file, FILE_MODE_READ, &viewer));
  for (PetscInt k = 0; k < numFreqs; k++) {
    char               group[PETSC_MAX_PATH_LEN];
    Vec                v[NUM_RECEIVER_FIELDS] = {NULL};
    const PetscScalar *a[NUM_RECEIVER_FIELDS] = {NULL};

    PetscCall(PetscSNPrintf(group, sizeof(group), "/sources/src%" PetscInt_FMT "/fields", k + 1));
    PetscCall(PetscViewerHDF5PushGroup(viewer, group));
    for (PetscInt i = 0; i < imParams->numComponents; i++) {
      ReceiverField num, den;
      imDataComponentFields(imParams->components[i], &num, &den);
      for (PetscInt j = 0; j < 2; j++) {
        const ReceiverField fld = (j == 0) ? num : den;
        PetscInt            n;
        if (fld == NUM_RECEIVER_FIELDS || v[fld]) continue;
        PetscCall(loadSerialVec(viewer, fieldNames[fld], &v[fld]));
        PetscCall(VecGetSize(v[fld], &n));
        PetscCheck(n == numReceivers, PETSC_COMM_WORLD, PETSC_ERR_FILE_READ,
                   "%s: %s/%s length %" PetscInt_FMT " != expected receivers %" PetscInt_FMT, file, group, fieldNames[fld], n,
                   numReceivers);
        PetscCall(VecGetArrayRead(v[fld], &a[fld]));
      }
    }
    PetscCall(PetscViewerHDF5PopGroup(viewer));
    for (PetscInt i = 0; i < imParams->numComponents; i++) {
      ReceiverField num, den;
      PetscScalar  *row = &obs[(i * numFreqs + k) * numReceivers];
      imDataComponentFields(imParams->components[i], &num, &den);
      for (PetscInt r = 0; r < numReceivers; r++) row[r] = (den == NUM_RECEIVER_FIELDS) ? a[num][r] : a[num][r] / a[den][r];
    }
    for (PetscInt f = 0; f < NUM_RECEIVER_FIELDS; f++) {
      if (!v[f]) continue;
      PetscCall(VecRestoreArrayRead(v[f], &a[f]));
      PetscCall(VecDestroy(&v[f]));
    }
  }
  PetscCall(PetscViewerDestroy(&viewer));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes n reals held on rank 0 as an MPI Vec.
 *
 * @param[in] viewer  HDF5 viewer.
 * @param[in] comm    Communicator of the Vec.
 * @param[in] name    Dataset name.
 * @param[in] values  Values (rank 0).
 * @param[in] n       Number of values.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode writeRealHistory(PetscViewer viewer, MPI_Comm comm, const char *name, const PetscReal *values, PetscInt n) {
  PetscFunctionBeginUser;
  PetscMPIInt rank;
  Vec         v;

  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  PetscCall(VecCreateMPI(comm, (rank == 0) ? n : 0, n, &v));
  PetscCall(PetscObjectSetName((PetscObject)v, name));
  if (rank == 0) {
    PetscScalar *a;
    PetscCall(VecGetArray(v, &a));
    for (PetscInt i = 0; i < n; i++) a[i] = values[i];
    PetscCall(VecRestoreArray(v, &a));
  }
  PetscCall(VecView(v, viewer));
  PetscCall(VecDestroy(&v));
  PetscFunctionReturn(PETSC_SUCCESS);
}

const char *const imDataComponentNames[IM_NUM_DATA_COMPONENTS] = {"Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "Zxx", "Zxy", "Zyx", "Zyy"};

/**
 * @brief Receiver fields of a data component.
 */
void imDataComponentFields(ImDataComponent comp, ReceiverField *numerator, ReceiverField *denominator) {
  /* Zxx, Zxy, Zyx, Zyy = E{x,x,y,y} / H{x,y,x,y} */
  static const ReceiverField zNum[4] = {RECV_EX, RECV_EX, RECV_EY, RECV_EY};
  static const ReceiverField zDen[4] = {RECV_HX, RECV_HY, RECV_HX, RECV_HY};
  if (comp < IM_DATA_ZXX) {
    *numerator   = (ReceiverField)comp;
    *denominator = NUM_RECEIVER_FIELDS;
  } else {
    *numerator   = zNum[comp - IM_DATA_ZXX];
    *denominator = zDen[comp - IM_DATA_ZXX];
  }
}

/**
 * @brief Reads inversion parameters from the PETSc options database.
 *
 * This function initializes inversion-control parameters and applies
 * optional CLI overrides for optimization, regularization, diagnostics,
 * and debugging behavior.
 *
 * The FEM basis order (-order) is optional. The value of the bundled
 * HDF5 input is propagated into the inversion parameters after
 * loadModelInputs. A CLI-provided -order
 * overrides the bundled value. A value of 0 means "not overridden".
 *
 * The routine also initializes defaults for L-BFGS settings, Tikhonov
 * regularization, RMS stopping criteria, snapshot generation, and
 * optional smoothing controls.
 *
 * Transmiter/frequency metadata is not loaded here; it is populated later
 * from the unified input bundle.
 */
PetscErrorCode readImParams(ImParams *imParams) {
  PetscFunctionBeginUser;

  /* Inversion control defaults (read into the struct so the option block
   * below can honor them when the corresponding -im_* flag is absent). */
  imParams->maxIter               = 80;
  imParams->lbfgsMemory           = 5;
  imParams->lambda                = 0.1;
  imParams->anisotropy            = IM_ISOTROPIC;
  imParams->lambdaAnisotropy      = 0.0;
  imParams->errorLevel            = 0.01;
  imParams->huber                 = 0.0;
  imParams->gtol                  = 1e-5;
  imParams->rmsTol                = 0.0; /* 0 => disabled */
  imParams->numFixedMaterials     = IM_MAX_FIXED_MATERIALS;
  imParams->fixedMaterialsFromCli = PETSC_FALSE;
  imParams->snapshotInterval      = 0;
  imParams->restartFile[0]        = '\0';
  imParams->observedMode          = OBS_EXTERNAL;
  imParams->observedFile[0]       = '\0';
  imParams->rmsRelTol             = 1.0e-3; /* <0.1% improvement/iter => plateau */
  imParams->rmsStallWindow        = 3;
  imParams->precondProbes         = 0;
  imParams->precondPower          = 0.5;
  imParams->precondRefresh        = 0;
  imParams->gradientCheck         = PETSC_FALSE;
  imParams->numCheckSteps         = 4;
  imParams->checkSteps[0]         = 1e-1;
  imParams->checkSteps[1]         = 1e-2;
  imParams->checkSteps[2]         = 1e-3;
  imParams->checkSteps[3]         = 1e-4;
  imParams->numComponents         = 1;
  imParams->components[0]         = IM_DATA_EX;
  imParams->jacobian              = PETSC_FALSE;
  imParams->jacobianCheck         = PETSC_FALSE;
  imParams->jacobianWrite         = PETSC_FALSE;
  imParams->jacobianBatch         = 16;
  imParams->jacobianMemory        = 1.0;
  imParams->posterior             = PETSC_FALSE;
  imParams->posteriorCheck        = PETSC_FALSE;
  imParams->posteriorRank         = 0;
  imParams->posteriorTol          = 0.03;
  imParams->posteriorModes        = 0;
  imParams->numPsfPoints          = 0;

  /* -order is parsed by readPetgemParams() into imParams->common.order. */
  PetscOptionsBegin(PETSC_COMM_WORLD, NULL, "im.csem: inversion options (optional)", "PETGEM");
  PetscCall(PetscOptionsInt("-im_max_iter", "Maximum L-BFGS iterations", "im.csem", imParams->maxIter, &imParams->maxIter, NULL));
  PetscCall(PetscOptionsInt("-im_lbfgs_memory", "L-BFGS memory size M", "im.csem", imParams->lbfgsMemory, &imParams->lbfgsMemory, NULL));
  PetscCall(PetscOptionsReal("-im_lambda", "Tikhonov regularization weight", "im.csem", imParams->lambda, &imParams->lambda, NULL));
  {
    const char *modes[] = {"iso", "vti"};
    PetscInt    idx     = (PetscInt)imParams->anisotropy;
    PetscCall(PetscOptionsEList("-im_anisotropy", "Model parameters per cell: 'iso' log(rho) or 'vti' log(rho_h), log(rho_v)", "im.csem",
                                modes, 2, modes[idx], &idx, NULL));
    imParams->anisotropy = (ImAnisotropy)idx;
  }
  PetscCall(PetscOptionsReal("-im_lambda_anisotropy", "Weight lambda_a of lambda_a ||X_h - X_v||^2 / N (-im_anisotropy vti)", "im.csem",
                             imParams->lambdaAnisotropy, &imParams->lambdaAnisotropy, NULL));
  PetscCall(PetscOptionsReal("-im_error_level", "Relative data-error level (CLI overrides bundle /observed@error_level)", "im.csem",
                             imParams->errorLevel, &imParams->errorLevel, &imParams->errorLevelFromCli));
  PetscCall(PetscOptionsReal("-im_huber", "Huber threshold in data errors: weighted residuals above it enter the misfit linearly (0 = L2)",
                             "im.csem", imParams->huber, &imParams->huber, NULL));
  PetscCall(PetscOptionsReal("-im_gtol", "Gradient-norm convergence tolerance", "im.csem", imParams->gtol, &imParams->gtol, NULL));
  PetscCall(PetscOptionsReal("-im_rms_tol", "Absolute RMS early-stop threshold (0 = disabled)", "im.csem", imParams->rmsTol,
                             &imParams->rmsTol, NULL));
  PetscCall(PetscOptionsReal("-im_rms_rtol", "Relative RMS-improvement threshold for the plateau early stop (0 = disabled)", "im.csem",
                             imParams->rmsRelTol, &imParams->rmsRelTol, NULL));
  PetscCall(PetscOptionsInt("-im_rms_stall_window", "Consecutive iterations below -im_rms_rtol required to declare an RMS plateau",
                            "im.csem", imParams->rmsStallWindow, &imParams->rmsStallWindow, NULL));
  PetscCall(PetscOptionsInt("-im_precond_probes", "Probes of the Gauss-Newton diagonal that preconditions L-BFGS (0 = no preconditioner)",
                            "im.csem", imParams->precondProbes, &imParams->precondProbes, NULL));
  PetscCall(PetscOptionsReal("-im_precond_power", "Exponent p of the L-BFGS initial inverse Hessian (D + 2 lambda / N)^-p", "im.csem",
                             imParams->precondPower, &imParams->precondPower, NULL));
  PetscCall(PetscOptionsInt("-im_precond_refresh", "L-BFGS iterations between estimates of the diagonal (0 = once)", "im.csem",
                            imParams->precondRefresh, &imParams->precondRefresh, NULL));
  PetscCall(PetscOptionsIntArray(
      "-im_fixed_materials",
      "Comma-separated list of material IDs excluded from gradient smoothing (CLI overrides bundle /im_meta/fixed_materials)", "im.csem",
      imParams->fixedMaterials, &imParams->numFixedMaterials, &imParams->fixedMaterialsFromCli));
  PetscCall(PetscOptionsString("-im_restart",
                               "Start from /log_perturbation of a previous inversion output with the same bundle and -im_anisotropy",
                               "im.csem", imParams->restartFile, imParams->restartFile, sizeof(imParams->restartFile), NULL));
  PetscCall(PetscOptionsInt("-im_snapshot_interval", "Write VTU snapshot every N accepted L-BFGS steps, plus the last one (0 = disabled)",
                            "im.csem", imParams->snapshotInterval, &imParams->snapshotInterval, NULL));
  {
    /* Observed-data abstraction: source schema + file. */
    const char *obsModes[] = {"external", "fm_native"};
    PetscInt    obsModeIdx = (PetscInt)imParams->observedMode;
    PetscCall(
        PetscOptionsEList("-im_observed_mode",
                          "Observed-data source: 'external' (bundle /observed/<component>) or 'fm_native' (fm.csem /sources/src*/fields)",
                          "im.csem", obsModes, 2, obsModes[obsModeIdx], &obsModeIdx, NULL));
    imParams->observedMode = (ObservedDataMode)obsModeIdx;
    PetscCall(PetscOptionsString("-im_observed_file",
                                 "Observed-data file (default: the input bundle for 'external'; required for 'fm_native')", "im.csem",
                                 imParams->observedFile, imParams->observedFile, sizeof(imParams->observedFile), NULL));
  }
  {
    char     *names[IM_NUM_DATA_COMPONENTS];
    PetscInt  n   = IM_NUM_DATA_COMPONENTS;
    PetscBool set = PETSC_FALSE;
    PetscCall(PetscOptionsStringArray("-im_data_components", "Fitted data components: Ex Ey Ez Hx Hy Hz Zxx Zxy Zyx Zyy (comma-separated)",
                                      "im.csem", names, &n, &set));
    if (set) PetscCall(setDataComponents(names, n, imParams));
  }
  PetscCall(PetscOptionsBool("-im_gradient_check", "Compare the adjoint gradient with central differences at the starting model and stop",
                             "im.csem", imParams->gradientCheck, &imParams->gradientCheck, NULL));
  {
    PetscInt  n   = IM_MAX_GRADIENT_CHECK_STEPS;
    PetscBool set = PETSC_FALSE;
    PetscCall(PetscOptionsRealArray("-im_gradient_check_eps", "Step sizes in log(rho) of the gradient check (comma-separated)", "im.csem",
                                    imParams->checkSteps, &n, &set));
    if (set) imParams->numCheckSteps = n;
  }
  PetscCall(PetscOptionsBool("-im_jacobian",
                             "Compute the Jacobian of the data at the starting (or -im_restart) model and its sensitivity, and stop",
                             "im.csem", imParams->jacobian, &imParams->jacobian, NULL));
  PetscCall(PetscOptionsBool("-im_jacobian_check",
                             "Compare the Jacobian with the adjoint gradient and J v with central differences (-im_gradient_check_eps)",
                             "im.csem", imParams->jacobianCheck, &imParams->jacobianCheck, NULL));
  PetscCall(PetscOptionsBool("-im_jacobian_write", "Write the Jacobian to the output file", "im.csem", imParams->jacobianWrite,
                             &imParams->jacobianWrite, NULL));
  PetscCall(PetscOptionsInt("-im_jacobian_batch", "Adjoint right-hand sides per solve of the Jacobian", "im.csem", imParams->jacobianBatch,
                            &imParams->jacobianBatch, NULL));
  PetscCall(PetscOptionsReal("-im_jacobian_memory", "Memory limit of the Jacobian per rank (GiB)", "im.csem", imParams->jacobianMemory,
                             &imParams->jacobianMemory, NULL));
  PetscCall(PetscOptionsBool("-im_posterior", "Linearized posterior of the regularized problem from the Jacobian", "im.csem",
                             imParams->posterior, &imParams->posterior, NULL));
  PetscCall(PetscOptionsBool("-im_posterior_check", "Compare the posterior with the dense eigendecomposition", "im.csem",
                             imParams->posteriorCheck, &imParams->posteriorCheck, NULL));
  PetscCall(PetscOptionsInt("-im_posterior_rank", "Most eigenpairs of the posterior (0: the most that fit -im_jacobian_memory)", "im.csem",
                            imParams->posteriorRank, &imParams->posteriorRank, NULL));
  PetscCall(PetscOptionsReal("-im_posterior_tol", "Eigenvalue below which the eigendecomposition of the posterior stops", "im.csem",
                             imParams->posteriorTol, &imParams->posteriorTol, NULL));
  PetscCall(PetscOptionsInt("-im_posterior_modes", "Leading eigenvectors of the posterior written", "im.csem", imParams->posteriorModes,
                            &imParams->posteriorModes, NULL));
  {
    PetscInt  n   = 3 * IM_MAX_PSF_POINTS;
    PetscBool set = PETSC_FALSE;
    PetscCall(PetscOptionsRealArray("-im_posterior_psf", "Points x,y,z of the point-spread functions (comma-separated)", "im.csem",
                                    imParams->psfPoints, &n, &set));
    if (set) {
      PetscCheck(n % 3 == 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_SIZ, "-im_posterior_psf needs x,y,z per point (got %" PetscInt_FMT " values)",
                 n);
      imParams->numPsfPoints = n / 3;
    }
  }
  PetscOptionsEnd();

  /* A -help run has now printed the inversion option group; skip validation and the parameter summary. The caller
   * (runCsemInverse) exits right after parsing. */
  {
    PetscBool helpRequested = PETSC_FALSE;
    PetscCall(PetscOptionsHasHelp(NULL, &helpRequested));
    if (helpRequested) {
      PetscFunctionReturn(PETSC_SUCCESS);
    }
  }

  if (!imParams->fixedMaterialsFromCli) imParams->numFixedMaterials = 0;
  PetscCheck(!imParams->gradientCheck || imParams->restartFile[0] == '\0', PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP,
             "-im_restart and -im_gradient_check are exclusive");
  PetscCheck(!imParams->gradientCheck || !imParams->jacobian, PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP,
             "-im_jacobian and -im_gradient_check are exclusive");
  PetscCheck(imParams->jacobian || (!imParams->jacobianCheck && !imParams->jacobianWrite), PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP,
             "-im_jacobian_check and -im_jacobian_write need -im_jacobian");
  PetscCheck(imParams->jacobianBatch >= 1 && imParams->jacobianMemory > 0.0, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
             "-im_jacobian_batch must be >= 1 and -im_jacobian_memory > 0");
  PetscCheck(imParams->jacobian ||
                 (!imParams->posterior && !imParams->posteriorCheck && imParams->posteriorModes == 0 && imParams->numPsfPoints == 0),
             PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP, "-im_posterior needs -im_jacobian");
  PetscCheck(imParams->posterior || (!imParams->posteriorCheck && imParams->posteriorModes == 0 && imParams->numPsfPoints == 0),
             PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP, "-im_posterior_check, -im_posterior_modes and -im_posterior_psf need -im_posterior");
  PetscCheck(!imParams->posterior || imParams->lambda > 0.0, PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP,
             "-im_posterior needs -im_lambda > 0 (the prior of the regularized problem)");
  PetscCheck(imParams->posteriorRank >= 0 && imParams->posteriorTol > 0.0 && imParams->posteriorModes >= 0 &&
                 (imParams->posteriorRank == 0 || imParams->posteriorModes <= imParams->posteriorRank),
             PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
             "-im_posterior_rank must be >= 0, -im_posterior_tol > 0 and 0 <= -im_posterior_modes <= -im_posterior_rank");
  PetscCheck(imParams->huber >= 0.0, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE, "-im_huber must be >= 0 (got %g)",
             (double)imParams->huber);
  PetscCheck(imParams->lambdaAnisotropy >= 0.0, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE, "-im_lambda_anisotropy must be >= 0 (got %g)",
             (double)imParams->lambdaAnisotropy);
  PetscCheck(imParams->lambdaAnisotropy == 0.0 || imParams->anisotropy == IM_VTI, PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP,
             "-im_lambda_anisotropy needs -im_anisotropy vti");
  PetscCheck(imParams->precondProbes >= 0 && imParams->precondRefresh >= 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
             "-im_precond_probes and -im_precond_refresh must be >= 0");
  PetscCheck(imParams->precondPower > 0.0 && imParams->precondPower <= 1.0, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
             "-im_precond_power must be in (0, 1] (got %g)", (double)imParams->precondPower);
  PetscCheck(imParams->precondProbes == 0 || imParams->lambda > 0.0, PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP,
             "-im_precond_probes needs -im_lambda > 0");

  /* fm-native observed data lives in a forward responses file, not the bundle, so a path is mandatory in that mode. */
  PetscCheck(imParams->observedMode != OBS_FM_NATIVE || imParams->observedFile[0] != '\0', PETSC_COMM_WORLD, PETSC_ERR_ARG_NULL,
             "-im_observed_mode fm_native requires -im_observed_file (path to the fm.csem responses HDF5).");

  /* numFreqs/imSources are populated later by setupInversionSources (from the unified bundle's /sources group). */
  imParams->numFreqs  = 0;
  imParams->imSources = NULL;

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Loads inversion metadata overrides from the HDF5 bundle.
 *
 * This function reads optional inversion-related metadata from the
 * unified PETGEM input file and applies it to the inversion parameter
 * structure. It complements readImParams() by filling values
 * that are defined at the case level rather than the CLI.
 *
 * The following fields may be updated from the bundle:
 *   - error_level attribute of /observed → imParams->errorLevel
 *   - /im_meta/fixed_materials → fixed material IDs list
 *
 * CLI values always take precedence:
 *   - If errorLevelFromCli is set, /observed is ignored.
 *   - If fixedMaterialsFromCli is set, bundle values are ignored.
 *
 * Missing entries are silently skipped, leaving defaults unchanged.
 */
PetscErrorCode loadInversionMetaFromBundle(const char *bundleFile, ImParams *imParams) {
  PetscFunctionBeginUser;

  PetscCheck(bundleFile && bundleFile[0] != '\0', PETSC_COMM_WORLD, PETSC_ERR_ARG_NULL,
             "loadInversionMetaFromBundle: bundleFile is empty.");

  MPI_Comm    comm            = PETSC_COMM_WORLD;
  const char *errLevelOrigin  = imParams->errorLevelFromCli ? "CLI" : "default";
  const char *fixedMatsOrigin = imParams->fixedMaterialsFromCli ? "CLI" : "default";

  /* Open the bundle through the PETSc viewer. PetscViewerHDF5HasAttribute /
   * HasObject internally silence the underlying H5E error stack while probing
   * for optional entries, so missing entries return cleanly via the `has`
   * flag without any manual H5Eset_auto2 handling. */
  PetscViewer viewer;
  PetscCall(PetscViewerHDF5Open(comm, bundleFile, FILE_MODE_READ, &viewer));

  /* /observed @error_level (optional) */
  if (!imParams->errorLevelFromCli) {
    PetscBool hasAttr = PETSC_FALSE;
    PetscCall(PetscViewerHDF5HasAttribute(viewer, "/observed", "error_level", &hasAttr));
    if (hasAttr) {
      PetscCall(PetscViewerHDF5ReadAttribute(viewer, "/observed", "error_level", PETSC_REAL, NULL, &imParams->errorLevel));
      errLevelOrigin = "bundle";
    }
  }

  /* /im_meta/fixed_materials (optional, int32 array written by the Python
   * preprocess). Presence is probed with PetscViewerHDF5HasDataset; the read
   * itself stays on the raw H5D path because the dataset is stored as int32
   * while PetscInt may be 64-bit under --with-64-bit-indices, requiring an
   * explicit per-element widen. */
  if (!imParams->fixedMaterialsFromCli) {
    PetscBool hasObj = PETSC_FALSE;
    PetscCall(PetscViewerHDF5HasDataset(viewer, "/im_meta/fixed_materials", &hasObj));
    if (hasObj) {
      hid_t file = -1;
      PetscCall(PetscViewerHDF5GetFileId(viewer, &file));
      hid_t dset = H5Dopen2(file, "/im_meta/fixed_materials", H5P_DEFAULT);
      PetscCheck(dset >= 0, comm, PETSC_ERR_FILE_READ, "/im_meta/fixed_materials present but H5Dopen2 failed");
      hid_t   sp      = H5Dget_space(dset);
      hsize_t dims[1] = {0};
      herr_t  status;
      H5Sget_simple_extent_dims(sp, dims, NULL);
      H5Sclose(sp);
      PetscInt n = (PetscInt)dims[0];
      PetscCheck(n <= IM_MAX_FIXED_MATERIALS, comm, PETSC_ERR_SUP,
                 "/im_meta/fixed_materials has %" PetscInt_FMT " entries; "
                 "IM_MAX_FIXED_MATERIALS=%d. Bump the cap in include/constants.h.",
                 n, IM_MAX_FIXED_MATERIALS);
      int *buf;
      PetscCall(PetscMalloc1(n, &buf));
      status = H5Dread(dset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf);
      H5Dclose(dset);
      PetscCheck(status >= 0, comm, PETSC_ERR_FILE_READ, "Cannot read /im_meta/fixed_materials from %s", bundleFile);
      for (PetscInt i = 0; i < n; i++) {
        imParams->fixedMaterials[i] = (PetscInt)buf[i];
      }
      imParams->numFixedMaterials = n;
      PetscCall(PetscFree(buf));
      fixedMatsOrigin = "bundle";
    }
  }

  PetscCall(PetscViewerDestroy(&viewer));

  imParams->errorLevelOrigin     = errLevelOrigin;
  imParams->fixedMaterialsOrigin = fixedMatsOrigin;

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Loads inversion sources from the unified PETGEM HDF5 bundle.
 *
 * Rows with the same frequency and transmitter id form one entry.
 */
PetscErrorCode setupInversionSources(const char *bundleFile, ImParams *imParams) {
  PetscFunctionBeginUser;

  PetscInt   count, numEntries = 0, *entry;
  PetscReal *rows, *entryRows;

  PetscCheck(bundleFile && bundleFile[0] != '\0', PETSC_COMM_WORLD, PETSC_ERR_ARG_NULL, "setupInversionSources: bundleFile is empty.");

  /* Same /sources group as the forward kernel, one row per (frequency, record) */
  PetscCall(loadSourceRows(bundleFile, &count, &rows));
  PetscCall(PetscMalloc2(count, &entry, count * CSEM_SRC_NUM_COLUMNS, &entryRows));
  PetscCall(PetscCalloc1(count, &imParams->imSources));
  for (PetscInt i = 0; i < count; i++) {
    const PetscReal *r  = &rows[i * CSEM_SRC_NUM_COLUMNS];
    const PetscInt   tx = (PetscInt)PetscFloorReal(r[CSEM_SRC_TRANSMITTER] + 0.5);

    PetscCheck(r[CSEM_SRC_FREQ] > 0.0, PETSC_COMM_WORLD, PETSC_ERR_FILE_UNEXPECTED,
               "%s: /sources/freq[%" PetscInt_FMT "] is missing or not positive", bundleFile, i);
    entry[i] = -1;
    for (PetscInt e = 0; e < numEntries; e++)
      if (imParams->imSources[e].freq == r[CSEM_SRC_FREQ] && imParams->imSources[e].transmitter == tx) entry[i] = e;
    if (entry[i] < 0) {
      imParams->imSources[numEntries].freq        = r[CSEM_SRC_FREQ];
      imParams->imSources[numEntries].transmitter = tx;
      entry[i]                                    = numEntries++;
    }
  }

  for (PetscInt e = 0; e < numEntries; e++) {
    PetscInt n = 0;
    for (PetscInt i = 0; i < count; i++) {
      if (entry[i] != e) continue;
      PetscCall(PetscArraycpy(&entryRows[n * CSEM_SRC_NUM_COLUMNS], &rows[i * CSEM_SRC_NUM_COLUMNS], CSEM_SRC_NUM_COLUMNS));
      entryRows[n * CSEM_SRC_NUM_COLUMNS + CSEM_SRC_TRANSMITTER] = 0.0;
      n++;
    }
    PetscCall(createCsemSourceSet(bundleFile, n, entryRows, &imParams->imSources[e].set));
  }
  PetscCall(PetscFree2(entry, entryRows));
  PetscCall(PetscFree(rows));

  imParams->numFreqs = numEntries;

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Frees the source records of the inversion entries.
 */
PetscErrorCode destroyInversionSources(ImParams *imParams) {
  PetscFunctionBeginUser;
  for (PetscInt e = 0; e < imParams->numFreqs; e++) PetscCall(destroyCsemSourceSet(&imParams->imSources[e].set));
  PetscCall(PetscFree(imParams->imSources));
  imParams->numFreqs = 0;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "CSEM sources" and "Inversion parameters" sections.
 *
 * When every entry holds the same single record the record is printed once
 * after the list of frequencies; otherwise one table row is printed per entry
 * (frequency and the source-table row of its transmitter). The parameters
 * section (logInversionParameters) gets the data components and the error
 * level.
 */
PetscErrorCode logInversionSummary(const ImParams *imParams) {
  PetscFunctionBeginUser;

  MPI_Comm          comm   = PETSC_COMM_WORLD;
  const CsemSource *s0     = &imParams->imSources[0].set.sourceArray[0];
  PetscBool         shared = PETSC_TRUE;
  PetscInt          numTx  = 0;
  char              line[1024], error[128];

  for (PetscInt i = 0; i < imParams->numFreqs; i++) {
    const CsemSourceSet *set = &imParams->imSources[i].set;
    const CsemSource    *s   = &set->sourceArray[0];
    numTx                    = PetscMax(numTx, imParams->imSources[i].transmitter + 1);
    if (csemNumDipoles(set) != 1 || s->type != s0->type || s->position[0] != s0->position[0] || s->position[1] != s0->position[1] ||
        s->position[2] != s0->position[2] || s->current != s0->current || s->length != s0->length || s->dipAngle != s0->dipAngle ||
        s->azimuthAngle != s0->azimuthAngle)
      shared = PETSC_FALSE;
  }

  PetscCall(logSection(comm, "CSEM sources"));
  PetscCall(logKvInt(comm, "Number of entries", imParams->numFreqs));
  PetscCall(logKvInt(comm, "Number of sources", shared ? 1 : numTx));
  if (shared) {
    line[0] = '\0';
    for (PetscInt i = 0; i < imParams->numFreqs; i++) {
      if (i > 0) PetscCall(PetscStrlcat(line, ", ", sizeof(line)));
      PetscCall(PetscStrlcat(line, formatReal(imParams->imSources[i].freq), sizeof(line)));
    }
    PetscCall(logKvStr(comm, "Frequencies (Hz)", line));
    PetscCall(logSubsection(comm, "Source 1"));
    PetscCall(logSubKvf(comm, "Type", "%s", csemSourceTypeNames[s0->type]));
    PetscCall(logSubKvf(comm, "Current (A)", "%s", formatReal(s0->current)));
    PetscCall(logSubKvf(comm, s0->type == CSEM_SOURCE_WIRE ? "Center (m)" : "Position (m)", "(%s, %s, %s)", formatReal(s0->position[0]),
                        formatReal(s0->position[1]), formatReal(s0->position[2])));
    PetscCall(logSubKvf(comm, s0->type == CSEM_SOURCE_MAGNETIC ? "Area (m^2)" : "Length (m)", "%s", formatReal(s0->length)));
    PetscCall(logSubKvf(comm, "Dip / azimuth (deg)", "%s / %s", formatReal(s0->dipAngle), formatReal(s0->azimuthAngle)));
  } else {
    PetscCall(PetscSNPrintf(line, sizeof(line), "%5s %10s  ", "Entry", "Freq (Hz)"));
    PetscCall(logCsemSourceTableHeader(comm, line));
    for (PetscInt i = 0; i < imParams->numFreqs; i++) {
      PetscCall(PetscSNPrintf(line, sizeof(line), "%5" PetscInt_FMT " %10s  ", i + 1, formatCompactReal(imParams->imSources[i].freq)));
      PetscCall(logCsemSourceTableRow(comm, line, &imParams->imSources[i].set, 0, imParams->imSources[i].transmitter + 1));
    }
  }

  line[0] = '\0';
  for (PetscInt i = 0; i < imParams->numComponents; i++) {
    if (i > 0) PetscCall(PetscStrlcat(line, ", ", sizeof(line)));
    PetscCall(PetscStrlcat(line, imDataComponentNames[imParams->components[i]], sizeof(line)));
  }
  PetscCall(PetscSNPrintf(error, sizeof(error), "%s (from %s)", formatReal(imParams->errorLevel), imParams->errorLevelOrigin));
  PetscCall(logInversionParameters(imParams, line, "Error level", error));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "Inversion parameters" section of the run report.
 */
PetscErrorCode logInversionParameters(const ImParams *imParams, const char *components, const char *errorKey, const char *errorValue) {
  PetscFunctionBeginUser;

  MPI_Comm comm = PETSC_COMM_WORLD;
  char     line[1024];

  PetscCall(logSection(comm, "Inversion parameters"));
  PetscCall(logKvInt(comm, "Max iterations", imParams->maxIter));
  PetscCall(logKvInt(comm, "L-BFGS memory (M)", imParams->lbfgsMemory));
  PetscCall(logKvReal(comm, "Tikhonov lambda", imParams->lambda));
  if (imParams->anisotropy == IM_VTI) {
    PetscCall(logKvStr(comm, "Model", "log(rho_h), log(rho_v) per cell (VTI)"));
    PetscCall(logKvReal(comm, "Anisotropy lambda_a", imParams->lambdaAnisotropy));
  } else {
    PetscCall(logKvStr(comm, "Model", "log(rho) per cell (isotropic)"));
  }
  if (imParams->rmsTol > 0.0) {
    PetscCall(logKvf(comm, "Stop: RMS target", "RMS <= %s", formatCompactReal(imParams->rmsTol)));
  } else {
    PetscCall(logKvStr(comm, "Stop: RMS target", "disabled"));
  }
  if (imParams->rmsRelTol > 0.0) {
    PetscCall(logKvf(comm, "Stop: RMS plateau", "drop < %s for %" PetscInt_FMT " iterations", formatCompactReal(imParams->rmsRelTol),
                     imParams->rmsStallWindow));
  } else {
    PetscCall(logKvStr(comm, "Stop: RMS plateau", "disabled"));
  }
  PetscCall(logKvf(comm, "Stop: gradient", "|g|/|x| <= %s", formatCompactReal(imParams->gtol)));
  if (imParams->precondProbes > 0) {
    char when[64];
    if (imParams->precondRefresh > 0)
      PetscCall(PetscSNPrintf(when, sizeof(when), "every %" PetscInt_FMT " iterations", imParams->precondRefresh));
    else
      PetscCall(PetscStrncpy(when, "starting model", sizeof(when)));
    if (imParams->anisotropy == IM_VTI)
      PetscCall(logKvf(comm, "L-BFGS H0", "(B + 2 (lambda I + lambda_a A)/N)^-%s per cell, B from %" PetscInt_FMT " probes, %s",
                       formatCompactReal(imParams->precondPower), imParams->precondProbes, when));
    else
      PetscCall(logKvf(comm, "L-BFGS H0", "(D + 2 lambda/N)^-%s, D from %" PetscInt_FMT " probes, %s",
                       formatCompactReal(imParams->precondPower), imParams->precondProbes, when));
  } else {
    PetscCall(logKvStr(comm, "L-BFGS H0", "gamma I"));
  }
  PetscCall(logKvStr(comm, "Data components", components));
  PetscCall(logKvStr(comm, errorKey, errorValue));
  if (imParams->huber > 0.0) {
    PetscCall(logKvf(comm, "Data misfit", "Huber, threshold %s data errors", formatCompactReal(imParams->huber)));
  } else {
    PetscCall(logKvStr(comm, "Data misfit", "L2"));
  }

  line[0] = '\0';
  for (PetscInt i = 0; i < imParams->numFixedMaterials; i++) {
    char one[24];
    PetscCall(PetscSNPrintf(one, sizeof(one), "%s%" PetscInt_FMT, (i == 0) ? "" : " ", imParams->fixedMaterials[i]));
    PetscCall(PetscStrlcat(line, one, sizeof(line)));
  }
  if (imParams->numFixedMaterials == 0) PetscCall(PetscStrncpy(line, "none", sizeof(line)));
  PetscCall(logKvf(comm, "Fixed materials", "%s (from %s)", line, imParams->fixedMaterialsOrigin));
  if (imParams->snapshotInterval > 0) {
    PetscCall(logKvf(comm, "VTU snapshot", "every %s accepted L-BFGS step(s)", formatGroupedInt(imParams->snapshotInterval)));
  } else {
    PetscCall(logKvStr(comm, "VTU snapshot", "disabled"));
  }
  if (imParams->restartFile[0] != '\0') PetscCall(logKvStr(comm, "Starting model", imParams->restartFile));
  if (imParams->gradientCheck) PetscCall(logKvStr(comm, "Gradient check", "on (no inversion)"));
  if (imParams->jacobian)
    PetscCall(logKvf(comm, "Jacobian", "on (no inversion)%s%s", imParams->jacobianCheck ? ", check" : "",
                     imParams->jacobianWrite ? ", written" : ""));
  if (imParams->posterior && imParams->posteriorRank > 0)
    PetscCall(logKvf(comm, "Posterior", "rank <= %" PetscInt_FMT ", tol %s%s", imParams->posteriorRank,
                     formatCompactReal(imParams->posteriorTol), imParams->posteriorCheck ? ", check" : ""));
  else if (imParams->posterior)
    PetscCall(logKvf(comm, "Posterior", "rank <= memory limit, tol %s%s", formatCompactReal(imParams->posteriorTol),
                     imParams->posteriorCheck ? ", check" : ""));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Reads the /observed dataset name of numFreqs x numReceivers when it
 *        exists.
 *
 * Rank 0 opens the file and reads the dataset with the {r, i} compound type
 * (complex) or as float64 (real); the existence flag and the values are
 * broadcast.
 */
PetscErrorCode readObservedDataset(const char *file, const char *name, PetscInt numFreqs, PetscInt numReceivers, PetscBool isComplex,
                                   void *values, PetscBool *found) {
  PetscFunctionBeginUser;
  MPI_Comm    comm = PETSC_COMM_WORLD;
  PetscMPIInt rank, exists = 0;
  char        path[64];

  PetscCall(PetscSNPrintf(path, sizeof(path), "/observed/%s", name));
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  if (rank == 0) {
    hid_t fileId = H5Fopen(file, H5F_ACC_RDONLY, H5P_DEFAULT);

    PetscCheck(fileId >= 0, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "Cannot open %s", file);
    exists = (H5Lexists(fileId, "/observed", H5P_DEFAULT) > 0 && H5Lexists(fileId, path, H5P_DEFAULT) > 0) ? 1 : 0;
    if (exists) {
      hid_t   dset, space, memType;
      hsize_t dims[2] = {0, 0};
      herr_t  status;

      dset = H5Dopen2(fileId, path, H5P_DEFAULT);
      PetscCheck(dset >= 0, PETSC_COMM_SELF, PETSC_ERR_FILE_READ, "Cannot open %s in %s", path, file);
      space = H5Dget_space(dset);
      PetscCheck(H5Sget_simple_extent_ndims(space) == 2, PETSC_COMM_SELF, PETSC_ERR_FILE_READ, "%s must be 2D", path);
      H5Sget_simple_extent_dims(space, dims, NULL);
      H5Sclose(space);
      PetscCheck((PetscInt)dims[0] == numFreqs && (PetscInt)dims[1] == numReceivers, PETSC_COMM_SELF, PETSC_ERR_FILE_READ,
                 "%s shape [%llu x %llu] != expected [%" PetscInt_FMT " x %" PetscInt_FMT "]", path, (unsigned long long)dims[0],
                 (unsigned long long)dims[1], numFreqs, numReceivers);

      if (isComplex) {
        memType = H5Tcreate(H5T_COMPOUND, sizeof(PetscScalar));
        H5Tinsert(memType, "r", 0, H5T_NATIVE_DOUBLE);
        H5Tinsert(memType, "i", sizeof(double), H5T_NATIVE_DOUBLE);
      } else {
        memType = H5Tcopy(H5T_NATIVE_DOUBLE);
      }
      status = H5Dread(dset, memType, H5S_ALL, H5S_ALL, H5P_DEFAULT, values);
      H5Tclose(memType);
      H5Dclose(dset);
      PetscCheck(status >= 0, PETSC_COMM_SELF, PETSC_ERR_FILE_READ, "Cannot read %s from %s", path, file);
    }
    H5Fclose(fileId);
  }
  PetscCallMPI(MPI_Bcast(&exists, 1, MPI_INT, 0, comm));
  *found = exists ? PETSC_TRUE : PETSC_FALSE;
  if (exists) {
    if (isComplex)
      PetscCallMPI(MPI_Bcast(values, (PetscMPIInt)(numFreqs * numReceivers), MPIU_SCALAR, 0, comm));
    else
      PetscCallMPI(MPI_Bcast(values, (PetscMPIInt)(numFreqs * numReceivers), MPIU_REAL, 0, comm));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Observed-data abstraction entry point used by the inverse
 *        kernel.
 */
PetscErrorCode loadObservedDataset(const ImParams *imParams, PetscInt numReceivers, PetscScalar **dObs) {
  PetscFunctionBeginUser;
  MPI_Comm        comm  = PETSC_COMM_WORLD;
  const char     *file  = (imParams->observedFile[0] != '\0') ? imParams->observedFile : imParams->common.inputFile;
  const char     *where = (strcmp(file, imParams->common.inputFile) == 0) ? "input bundle" : file;
  const PetscBool fm    = (PetscBool)(imParams->observedMode == OBS_FM_NATIVE);
  const PetscInt  block = imParams->numFreqs * numReceivers;
  char            line[256];

  PetscCall(PetscMalloc1(imParams->numComponents * block, dObs));
  line[0] = '\0';
  if (fm) {
    PetscCall(readObservedFmNative(file, imParams, numReceivers, *dObs));
    PetscCall(PetscStrncpy(line, "/sources/src*/fields", sizeof(line)));
  } else {
    for (PetscInt i = 0; i < imParams->numComponents; i++) {
      const char *name = imDataComponentNames[imParams->components[i]];
      PetscCall(readObservedExternal(file, name, imParams->numFreqs, numReceivers, &(*dObs)[i * block]));
      PetscCall(PetscStrlcat(line, (i == 0) ? "/observed/" : ", /observed/", sizeof(line)));
      PetscCall(PetscStrlcat(line, name, sizeof(line)));
    }
  }

  PetscCall(logSection(comm, "Observed data"));
  PetscCall(logKvStr(comm, "Datasets", line));
  PetscCall(logKvStr(comm, "File", where));
  PetscCall(logKvInt(comm, "Number of frequencies", imParams->numFreqs));
  PetscCall(logKvInt(comm, "Number of receivers", numReceivers));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes predicted_<component>, data_components and rms_predicted.
 *
 * The values are owned by rank 0; the block size gives the (numFreqs, numReceivers) shape.
 *
 * @param[in] viewer        HDF5 viewer.
 * @param[in] comm          Communicator.
 * @param[in] imParams      Inversion parameters (numFreqs).
 * @param[in] problem       Inversion problem (component names).
 * @param[in] dPre          Predicted data, component-major numComponents x numFreqs x numReceivers (rank 0).
 * @param[in] numReceivers  Number of receivers.
 * @param[in] rmsPre        Data RMS of dPre.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode writePredictedData(PetscViewer viewer, MPI_Comm comm, const ImParams *imParams, const InversionProblem *problem,
                                         const PetscScalar *dPre, PetscInt numReceivers, PetscReal rmsPre) {
  PetscFunctionBeginUser;
  PetscMPIInt    rank;
  const PetscInt n = imParams->numFreqs * numReceivers;
  char           components[256];

  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  components[0] = '\0';
  for (PetscInt i = 0; i < problem->data.numComponents; i++) {
    const char *comp = problem->data.componentNames[i];
    char        name[32];
    Vec         preVec;

    PetscCall(PetscSNPrintf(name, sizeof(name), "predicted_%s", comp));
    PetscCall(VecCreate(comm, &preVec));
    PetscCall(VecSetSizes(preVec, (rank == 0) ? n : 0, n));
    PetscCall(VecSetBlockSize(preVec, numReceivers));
    PetscCall(VecSetType(preVec, VECMPI));
    PetscCall(PetscObjectSetName((PetscObject)preVec, name));
    if (rank == 0) {
      PetscScalar *p;
      PetscCall(VecGetArray(preVec, &p));
      PetscCall(PetscArraycpy(p, &dPre[i * n], n));
      PetscCall(VecRestoreArray(preVec, &p));
    }
    PetscCall(VecView(preVec, viewer));
    PetscCall(VecDestroy(&preVec));
    PetscCall(PetscStrlcat(components, (i == 0) ? "" : ",", sizeof(components)));
    PetscCall(PetscStrlcat(components, comp, sizeof(components)));
  }
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "data_components", PETSC_STRING, components));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "rms_predicted", PETSC_REAL, &rmsPre));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes final inversion results to an HDF5 file.
 *
 * This function exports the inverted conductivity model and the
 * log-perturbation field to an HDF5 file, along with metadata
 * describing the inversion run (convergence, regularization,
 * and configuration parameters).
 *
 * The output file is:
 *   {output_dir}/{output_filename}.h5
 *
 * The following datasets are written:
 *   - conductivity      : global conductivity model (3 components/cell)
 *   - log_perturbation  : inverted model parameter vector (2 values per cell with -im_anisotropy vti)
 *   - hessian_diagonal  : Gauss-Newton diagonal of the L-BFGS preconditioner (with -im_precond_probes)
 *   - rms_history       : RMS misfit per objective-gradient evaluation (optional)
 *   - grad_norm_history : ||g|| per accepted L-BFGS iteration, initial model first
 *   - predicted_<comp>  : each fitted component of the recovered model, numFreqs x numReceivers
 *
 * Additional attributes store provenance and inversion metadata, including
 * PETGEM version, the stopping reason, and BOTH iteration counters: attribute
 * num_iterations is the accepted-L-BFGS-step count, num_objgrad_evaluations is
 * the number of objective-gradient evaluations, which is what rms_history is
 * indexed by. They differ by the rejected line-search trials, so consumers must
 * not use one where the other is meant.
 */
PetscErrorCode writeInversionResults(const ImParams *imParams, const InversionProblem *problem, DM dmConductivity, Vec conductivity, Vec X,
                                     IS cellIndex, const PetscReal *allRms, PetscInt numIters, PetscInt numEvals, const char *reasonStr,
                                     const PetscReal *gradNorms, PetscInt numGradNorms, const PetscScalar *dPre, PetscInt numReceivers,
                                     PetscReal rmsPre, Vec hessDiag) {
  PetscFunctionBeginUser;

  MPI_Comm comm = PetscObjectComm((PetscObject)dmConductivity);

  /* Output path: composed by the shared builder from the parameters already
   * parsed by readPetgemParams. */
  char outFile[PETSC_MAX_PATH_LEN];
  PetscCall(buildOutputPath(&imParams->common, ".h5", outFile, sizeof(outFile)));

  /* Scatter local conductivity to global for output */
  Vec globalConductivity;
  PetscCall(DMCreateGlobalVector(dmConductivity, &globalConductivity));
  PetscCall(DMLocalToGlobal(dmConductivity, conductivity, INSERT_VALUES, globalConductivity));

  /* Plain MPI copies (no DM) in the bundle cell order: VecView_Plex_HDF5 rejects the per-cell section's block size */
  const PetscInt nc = imModelComponents(imParams);
  Vec            outRes, outX;
  PetscCall(createBundleOrderCopy(globalConductivity, NUM_CONDUCTIVITY_COMPONENTS, PETSC_FALSE, cellIndex, "conductivity", &outRes));
  PetscCall(createBundleOrderCopy(X, nc, (PetscBool)(nc > 1), cellIndex, "log_perturbation", &outX));

  /* Create HDF5 viewer and write vectors */
  PetscViewer viewer;
  PetscCall(PetscViewerHDF5Open(comm, outFile, FILE_MODE_WRITE, &viewer));

  PetscCall(VecView(outRes, viewer));
  PetscCall(VecView(outX, viewer));
  if (hessDiag) {
    Vec outD;
    PetscCall(createBundleOrderCopy(hessDiag, nc, (PetscBool)(nc > 1), cellIndex, "hessian_diagonal", &outD));
    PetscCall(VecView(outD, viewer));
    PetscCall(VecDestroy(&outD));
  }

  /* Root provenance block shared with fm.csem, then the inversion attributes. */
  PetscCall(writeRunProvenance(viewer, &imParams->common, problem->simulationType));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "num_frequencies", PETSC_INT, &imParams->numFreqs));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "lambda", PETSC_REAL, &imParams->lambda));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "anisotropy", PETSC_STRING, (imParams->anisotropy == IM_VTI) ? "vti" : "iso"));
  if (imParams->anisotropy == IM_VTI)
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "lambda_anisotropy", PETSC_REAL, &imParams->lambdaAnisotropy));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "huber", PETSC_REAL, &imParams->huber));
  PetscCall(problem->data.writeAttributes(problem->data.ctx, viewer));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "num_iterations", PETSC_INT, &numIters));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "num_objgrad_evaluations", PETSC_INT, &numEvals));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "convergence_reason", PETSC_STRING, reasonStr));

  /* RMS per objective-gradient evaluation, ||g|| per accepted iteration */
  if (numEvals > 0) PetscCall(writeRealHistory(viewer, comm, "rms_history", allRms, numEvals));
  PetscCall(writeRealHistory(viewer, comm, "grad_norm_history", gradNorms, numGradNorms));

  /* Predicted data of the recovered model */
  PetscCall(writePredictedData(viewer, comm, imParams, problem, dPre, numReceivers, rmsPre));

  PetscCall(PetscViewerDestroy(&viewer));
  PetscCall(VecDestroy(&outRes));
  PetscCall(VecDestroy(&outX));
  PetscCall(VecDestroy(&globalConductivity));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes the gradient check to {output_dir}/{output_filename}.h5.
 */
PetscErrorCode writeGradientCheck(const ImParams *imParams, const InversionProblem *problem, MPI_Comm comm, const PetscReal *eps,
                                  const PetscReal *fd, const PetscReal *adjoint, const PetscReal *fdObjective,
                                  const PetscReal *gradObjective, PetscInt n) {
  PetscFunctionBeginUser;
  char        outFile[PETSC_MAX_PATH_LEN], components[256];
  PetscViewer viewer;

  PetscCall(buildOutputPath(&imParams->common, ".h5", outFile, sizeof(outFile)));
  PetscCall(PetscViewerHDF5Open(comm, outFile, FILE_MODE_WRITE, &viewer));
  PetscCall(writeRunProvenance(viewer, &imParams->common, problem->simulationType));
  components[0] = '\0';
  for (PetscInt i = 0; i < problem->data.numComponents; i++) {
    PetscCall(PetscStrlcat(components, (i == 0) ? "" : ",", sizeof(components)));
    PetscCall(PetscStrlcat(components, problem->data.componentNames[i], sizeof(components)));
  }
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "data_components", PETSC_STRING, components));
  PetscCall(writeRealHistory(viewer, comm, "gradient_check_eps", eps, n));
  PetscCall(writeRealHistory(viewer, comm, "gradient_check_fd", fd, n));
  PetscCall(writeRealHistory(viewer, comm, "gradient_check_adjoint", adjoint, n));
  PetscCall(writeRealHistory(viewer, comm, "gradient_check_objective_fd", fdObjective, n));
  PetscCall(writeRealHistory(viewer, comm, "gradient_check_objective_gradient", gradObjective, n));
  PetscCall(PetscViewerDestroy(&viewer));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes a matrix with the rows of dmInversion as a dataset: numCells rows of nc x numCols values, cells in the bundle order.
 *
 * Row c holds column j of value v of cell c at v numCols + j (jacobian: d_j / d log(rho), and d_j / d log(rho_v) with IM_VTI).
 *
 * @param[in] viewer     HDF5 viewer.
 * @param[in] A          MATDENSE matrix, rows as the global Vec of dmInversion.
 * @param[in] cellIndex  Bundle cell index of every owned cell.
 * @param[in] nc         Values per cell.
 * @param[in] name       Dataset name.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode writeCellMatrix(PetscViewer viewer, Mat A, IS cellIndex, PetscInt nc, const char *name) {
  PetscFunctionBeginUser;
  MPI_Comm           comm = PetscObjectComm((PetscObject)A);
  const PetscScalar *Aarr;
  const PetscInt    *idx;
  PetscScalar       *r;
  PetscInt           numCells, numCols, bs, lda, rstart, N;
  Vec                rows, out;
  IS                 from, to;
  VecScatter         scatter;

  PetscCall(MatGetSize(A, NULL, &numCols));
  bs = nc * numCols;
  PetscCall(ISGetLocalSize(cellIndex, &numCells));
  PetscCall(VecCreateMPI(comm, numCells * bs, PETSC_DETERMINE, &rows));
  PetscCall(VecGetSize(rows, &N));
  PetscCall(MatDenseGetLDA(A, &lda));
  PetscCall(MatDenseGetArrayRead(A, &Aarr));
  PetscCall(VecGetArray(rows, &r));
  for (PetscInt e = 0; e < numCells; e++)
    for (PetscInt v = 0; v < nc; v++)
      for (PetscInt j = 0; j < numCols; j++) r[(PetscCount)e * bs + v * numCols + j] = Aarr[(PetscCount)j * lda + nc * e + v];
  PetscCall(VecRestoreArray(rows, &r));
  PetscCall(MatDenseRestoreArrayRead(A, &Aarr));

  PetscCall(VecCreate(comm, &out));
  PetscCall(VecSetSizes(out, PETSC_DECIDE, N));
  PetscCall(VecSetBlockSize(out, bs));
  PetscCall(VecSetType(out, VECMPI));
  PetscCall(PetscObjectSetName((PetscObject)out, name));
  PetscCall(VecGetOwnershipRange(rows, &rstart, NULL));
  PetscCall(ISCreateStride(comm, numCells * bs, rstart, 1, &from));
  PetscCall(ISGetIndices(cellIndex, &idx));
  PetscCall(ISCreateBlock(comm, bs, numCells, idx, PETSC_COPY_VALUES, &to));
  PetscCall(ISRestoreIndices(cellIndex, &idx));
  PetscCall(VecScatterCreate(rows, from, out, to, &scatter));
  PetscCall(VecScatterBegin(scatter, rows, out, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(scatter, rows, out, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterDestroy(&scatter));
  PetscCall(ISDestroy(&from));
  PetscCall(ISDestroy(&to));
  PetscCall(VecDestroy(&rows));
  PetscCall(VecView(out, viewer));
  PetscCall(VecDestroy(&out));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes the posterior products of -im_posterior.
 *
 * prior_std and posterior_std in the bundle cell order,
 * posterior_eigenvalues, posterior_modes and posterior_psf (writeCellMatrix),
 * posterior_psf_points and posterior_psf_cells, and the attributes.
 *
 * @param[in] viewer  HDF5 viewer.
 * @param[in] c       Inversion context.
 * @param[in] P       Posterior.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode writePosterior(PetscViewer viewer, const InversionContext *c, const ImPosterior *P) {
  PetscFunctionBeginUser;
  const ImParams *imParams  = c->imParams;
  const PetscInt  nc        = imModelComponents(imParams);
  MPI_Comm        comm      = PetscObjectComm((PetscObject)c->dm);
  const char     *names[2]  = {"prior_std", "posterior_std"};
  Vec             vecs[2]   = {P->priorStd, P->posteriorStd};
  PetscInt        converged = P->converged ? 1 : 0;

  for (PetscInt q = 0; q < 2; q++) {
    Vec out;
    PetscCall(createBundleOrderCopy(vecs[q], nc, (PetscBool)(nc > 1), c->cellIndex, names[q], &out));
    PetscCall(VecView(out, viewer));
    PetscCall(VecDestroy(&out));
  }
  PetscCall(writeRealHistory(viewer, comm, "posterior_eigenvalues", P->eigenvalues, P->rank));
  if (P->modes) PetscCall(writeCellMatrix(viewer, P->modes, c->cellIndex, nc, "posterior_modes"));
  if (P->psf) {
    PetscMPIInt rank;
    IS          cells;

    PetscCall(writeCellMatrix(viewer, P->psf, c->cellIndex, nc, "posterior_psf"));
    PetscCall(writeRealHistory(viewer, comm, "posterior_psf_points", imParams->psfPoints, 3 * imParams->numPsfPoints));
    PetscCallMPI(MPI_Comm_rank(comm, &rank));
    PetscCall(ISCreateGeneral(comm, (rank == 0) ? imParams->numPsfPoints : 0, P->psfCells, PETSC_COPY_VALUES, &cells));
    PetscCall(PetscObjectSetName((PetscObject)cells, "posterior_psf_cells"));
    PetscCall(ISView(cells, viewer));
    PetscCall(ISDestroy(&cells));
  }
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "posterior_precision", PETSC_REAL, &P->precision));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "posterior_rank", PETSC_INT, &P->rank));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "posterior_rank_limit", PETSC_INT, &P->rankLimit));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "posterior_converged", PETSC_INT, &converged));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "posterior_products", PETSC_INT, &P->numProducts));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "posterior_tol", PETSC_REAL, &imParams->posteriorTol));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "lambda", PETSC_REAL, &imParams->lambda));
  if (nc > 1) PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "lambda_anisotropy", PETSC_REAL, &imParams->lambdaAnisotropy));
  if (imParams->posteriorCheck) {
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "posterior_check_eigenvalue_error", PETSC_REAL, &P->checkEigen));
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "posterior_check_std_error", PETSC_REAL, &P->checkStd));
    if (P->psf) PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "posterior_check_psf_error", PETSC_REAL, &P->checkPsf));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes the Jacobian products to {output_dir}/{output_filename}.h5.
 */
PetscErrorCode writeJacobianResults(const InversionContext *c, const ImJacobian *J, Vec X, Vec sensitivity, const PetscScalar *dPre,
                                    PetscReal rmsPre, PetscReal adjointError, const PetscReal *eps, const PetscReal *fdError,
                                    PetscInt numSteps, const ImPosterior *post) {
  PetscFunctionBeginUser;
  const ImParams         *imParams = c->imParams;
  const InversionProblem *problem  = c->problem;
  const PetscInt          nc       = imModelComponents(imParams);
  MPI_Comm                comm     = PetscObjectComm((PetscObject)c->dm);
  char                    outFile[PETSC_MAX_PATH_LEN];
  PetscViewer             viewer;
  Vec                     globalConductivity, outRes, outX, outS;

  PetscCall(buildOutputPath(&imParams->common, ".h5", outFile, sizeof(outFile)));
  PetscCall(DMCreateGlobalVector(c->dmConductivity, &globalConductivity));
  PetscCall(DMLocalToGlobal(c->dmConductivity, c->conductivity, INSERT_VALUES, globalConductivity));
  PetscCall(createBundleOrderCopy(globalConductivity, NUM_CONDUCTIVITY_COMPONENTS, PETSC_FALSE, c->cellIndex, "conductivity", &outRes));
  PetscCall(createBundleOrderCopy(X, nc, (PetscBool)(nc > 1), c->cellIndex, "log_perturbation", &outX));
  PetscCall(createBundleOrderCopy(sensitivity, nc, (PetscBool)(nc > 1), c->cellIndex, "sensitivity", &outS));

  PetscCall(PetscViewerHDF5Open(comm, outFile, FILE_MODE_WRITE, &viewer));
  PetscCall(VecView(outRes, viewer));
  PetscCall(VecView(outX, viewer));
  PetscCall(VecView(outS, viewer));
  PetscCall(writeRunProvenance(viewer, &imParams->common, problem->simulationType));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "num_frequencies", PETSC_INT, &imParams->numFreqs));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "anisotropy", PETSC_STRING, (imParams->anisotropy == IM_VTI) ? "vti" : "iso"));
  PetscCall(problem->data.writeAttributes(problem->data.ctx, viewer));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "jacobian_data", PETSC_INT, &J->numData));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "jacobian_adjoint_solves", PETSC_INT, &J->numSolves));
  PetscCall(writePredictedData(viewer, comm, imParams, problem, dPre, c->Q->numReceivers, rmsPre));
  if (numSteps > 0) {
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "jacobian_check_adjoint_error", PETSC_REAL, &adjointError));
    PetscCall(writeRealHistory(viewer, comm, "jacobian_check_eps", eps, numSteps));
    PetscCall(writeRealHistory(viewer, comm, "jacobian_check_fd_error", fdError, numSteps));
  }
  if (imParams->jacobianWrite) PetscCall(writeCellMatrix(viewer, J->T, c->cellIndex, nc, "jacobian"));
  if (post) PetscCall(writePosterior(viewer, c, post));
  PetscCall(PetscViewerDestroy(&viewer));
  PetscCall(VecDestroy(&outRes));
  PetscCall(VecDestroy(&outX));
  PetscCall(VecDestroy(&outS));
  PetscCall(VecDestroy(&globalConductivity));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes a parallel VTU snapshot of the inversion state.
 *
 * This function exports the current inversion iterate as a ParaView
 * compatible parallel VTK dataset (.pvtu + per-rank .vtu pieces).
 * It is typically called every accepted L-BFGS step when snapshotting
 * is enabled.
 *
 * Each MPI rank writes only its locally owned cells (no global gather).
 * Cell data is written in exploded tetrahedral form to avoid global
 * point renumbering.
 *
 * The snapshot carries cell-centered scalar fields:
 *   - rho            : 1 / sigma_x (conductivity-derived resistivity, Ohm.m)
 *   - rho_v          : 1 / sigma_z (-im_anisotropy vti only)
 *
 * Output structure, inside a snapshot directory under {output_dir}:
 *   - snapshots/iterNNNN.pvtu       (master, rank 0)
 *   - snapshots/iterNNNN_rRRRR.vtu  (one per rank)
 *
 * The .pvtu file aggregates all per-rank pieces into a single dataset
 * for visualization in ParaView, referencing them relatively.
 */
PetscErrorCode writeInversionSnapshotVtu(const InversionContext *ctx, PetscInt acceptedIter) {
  PetscFunctionBeginUser;
  MPI_Comm           comm      = PetscObjectComm((PetscObject)ctx->dm);
  const PetscInt     nOwned    = ctx->grid.cellEnd - ctx->grid.cellStart;
  const PetscBool    vti       = (PetscBool)(ctx->imParams->anisotropy == IM_VTI);
  const char *const  names[2]  = {"rho", "rho_v"};
  const PetscReal   *values[2] = {NULL, NULL};
  PetscMPIInt        rank;
  PetscSection       sec;
  const PetscScalar *sigma;
  PetscReal         *rho, *rhoV = NULL;
  char               snapDir[PETSC_MAX_PATH_LEN], stem[32];

  PetscCallMPI(MPI_Comm_rank(comm, &rank));

  /* {output_dir}/snapshots, shared by every run writing to that directory */
  PetscCall(joinPath(ctx->imParams->common.outputDirectory, "snapshots", snapDir, sizeof(snapDir)));
  if (rank == 0) {
    PetscBool exists = PETSC_FALSE;
    PetscCall(PetscTestDirectory(snapDir, 'w', &exists));
    if (!exists) PetscCall(PetscMkdir(snapDir));
  }
  PetscCallMPI(MPI_Barrier(comm));

  /* rho = 1/sigma_x (and rho_v = 1/sigma_z) of every owned cell */
  PetscCall(PetscCalloc1(nOwned, &rho));
  if (vti) PetscCall(PetscCalloc1(nOwned, &rhoV));
  PetscCall(DMGetLocalSection(ctx->dmConductivity, &sec));
  PetscCall(VecGetArrayRead(ctx->conductivity, &sigma));
  for (PetscInt i = ctx->grid.cellStart; i < ctx->grid.cellEnd; i++) {
    const PetscInt li = i - ctx->grid.cellStart;
    PetscInt       off;
    PetscCall(PetscSectionGetOffset(sec, i, &off));
    rho[li] = (PetscRealPart(sigma[off]) > 0.0) ? 1.0 / PetscRealPart(sigma[off]) : 0.0;
    if (vti) rhoV[li] = (PetscRealPart(sigma[off + 2]) > 0.0) ? 1.0 / PetscRealPart(sigma[off + 2]) : 0.0;
  }
  PetscCall(VecRestoreArrayRead(ctx->conductivity, &sigma));

  values[0] = rho;
  values[1] = rhoV;
  PetscCall(PetscSNPrintf(stem, sizeof(stem), "iter%04" PetscInt_FMT, acceptedIter));
  PetscCall(writeCellFieldsVtu(ctx, snapDir, stem, vti ? 2 : 1, names, values));
  PetscCall(PetscFree(rho));
  PetscCall(PetscFree(rhoV));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes one VTU piece per rank and the master .pvtu of per-cell fields of the owned cells.
 */
PetscErrorCode writeCellFieldsVtu(const InversionContext *ctx, const char *dir, const char *stem, PetscInt numFields,
                                  const char *const names[], const PetscReal *const values[]) {
  PetscFunctionBeginUser;
  MPI_Comm       comm   = PetscObjectComm((PetscObject)ctx->dm);
  const PetscInt nOwned = ctx->grid.cellEnd - ctx->grid.cellStart;
  PetscMPIInt    rank, size;
  PetscReal     *coords;
  char           file[PETSC_MAX_PATH_LEN], piece[PETSC_MAX_PATH_LEN];

  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  PetscCallMPI(MPI_Comm_size(comm, &size));
  PetscCall(PetscCalloc1(12 * nOwned, &coords));
  for (PetscInt i = ctx->grid.cellStart; i < ctx->grid.cellEnd; i++) {
    Cell cell;
    PetscCall(extractCellCoordinates(ctx->dm, i, &cell));
    for (PetscInt j = 0; j < 12; j++) coords[12 * (i - ctx->grid.cellStart) + j] = cell.coordinates[j];
  }
  PetscCall(vtuPieceName(stem, rank, piece, sizeof(piece)));
  PetscCall(joinPath(dir, piece, file, sizeof(file)));
  PetscCall(writeVtuPiece(file, nOwned, coords, numFields, names, values));
  PetscCall(PetscFree(coords));

  /* Master after every piece exists */
  PetscCallMPI(MPI_Barrier(comm));
  if (rank == 0) {
    PetscCall(PetscSNPrintf(file, sizeof(file), "%s/%s.pvtu", dir, stem));
    PetscCall(writePvtuMaster(file, stem, size, numFields, names));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}
