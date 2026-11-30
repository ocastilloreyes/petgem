/*
 * Filename: csem.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-10-09
 *
 * Description:
 * CSEM physics: transmitters, the PEC grid, the dipole right-hand side and the
 * fields at the receivers.
 */

/* PETSc libraries */
#include <petscviewerhdf5.h>

/* PETGEM functions */
#include "assembly.h"
#include "common.h"
#include "constants.h"
#include "csem.h"
#include "fem.h"
#include "grid.h"
#include "io.h"
#include "receiver_interp.h"

#define CSEM_LOG_MAX_BLOCKS 8

/**
 * @brief Reads the /sources group of a bundle as a row table.
 *
 * Row i holds entry i in CSEM_SRC_* column order. /sources/freq,
 * /sources/type and /sources/transmitter are optional. Fails when the group
 * is empty, a frequency is negative, a type is not a CsemSourceType or a
 * transmitter id is not a non-negative integer.
 */
PetscErrorCode loadSourceRows(const char *bundleFile, PetscInt *numRows, PetscReal **rows) {
  PetscFunctionBeginUser;

  const char        *names[]    = {"position", "current", "length", "dipAngle", "azimuthAngle", "freq", "type", "transmitter"};
  const PetscInt     first[]    = {CSEM_SRC_X,       CSEM_SRC_CURRENT, CSEM_SRC_LENGTH, CSEM_SRC_DIP,
                                   CSEM_SRC_AZIMUTH, CSEM_SRC_FREQ,    CSEM_SRC_TYPE,   CSEM_SRC_TRANSMITTER};
  const PetscInt     width[]    = {3, 1, 1, 1, 1, 1, 1, 1};
  const PetscBool    optional[] = {PETSC_FALSE, PETSC_FALSE, PETSC_FALSE, PETSC_FALSE, PETSC_FALSE, PETSC_TRUE, PETSC_TRUE, PETSC_TRUE};
  const PetscInt     numVecs    = 8;
  PetscViewer        viewer;
  Vec                v;
  const PetscScalar *a;
  PetscInt           n;

  PetscCall(PetscViewerHDF5Open(PETSC_COMM_SELF, bundleFile, FILE_MODE_READ, &viewer));
  PetscCall(PetscViewerHDF5PushGroup(viewer, "/sources"));
  for (PetscInt i = 0; i < numVecs; i++) {
    if (optional[i]) {
      PetscBool has;
      PetscCall(PetscViewerHDF5HasDataset(viewer, names[i], &has));
      if (!has) {
        for (PetscInt j = 0; j < *numRows; j++) {
          PetscReal *r = &(*rows)[j * CSEM_SRC_NUM_COLUMNS];
          r[first[i]] =
              (first[i] == CSEM_SRC_TRANSMITTER) ? (PetscReal)j : (first[i] == CSEM_SRC_TYPE ? (PetscReal)CSEM_SOURCE_ELECTRIC : 0.0);
        }
        continue;
      }
    }
    PetscCall(loadSerialVec(viewer, names[i], &v));
    PetscCall(VecGetSize(v, &n));
    n /= width[i];
    if (i == 0) {
      *numRows = n;
      PetscCall(PetscMalloc1(n * CSEM_SRC_NUM_COLUMNS, rows));
    }
    PetscCheck(n == *numRows, PETSC_COMM_SELF, PETSC_ERR_FILE_UNEXPECTED,
               "%s: /sources/%s has %" PetscInt_FMT " entries, expected %" PetscInt_FMT, bundleFile, names[i], n, *numRows);
    PetscCall(VecGetArrayRead(v, &a));
    for (PetscInt j = 0; j < n; j++) {
      for (PetscInt k = 0; k < width[i]; k++) (*rows)[j * CSEM_SRC_NUM_COLUMNS + first[i] + k] = PetscRealPart(a[j * width[i] + k]);
    }
    PetscCall(VecRestoreArrayRead(v, &a));
    PetscCall(VecDestroy(&v));
  }
  PetscCall(PetscViewerHDF5PopGroup(viewer));
  PetscCall(PetscViewerDestroy(&viewer));

  PetscCheck(*numRows > 0, PETSC_COMM_SELF, PETSC_ERR_FILE_UNEXPECTED, "%s: /sources is empty", bundleFile);
  for (PetscInt i = 0; i < *numRows; i++) {
    const PetscReal *r = &(*rows)[i * CSEM_SRC_NUM_COLUMNS];
    const PetscReal  f = r[CSEM_SRC_FREQ], type = r[CSEM_SRC_TYPE], tx = r[CSEM_SRC_TRANSMITTER];
    PetscCheck(f >= 0.0, PETSC_COMM_SELF, PETSC_ERR_FILE_UNEXPECTED, "%s: /sources/freq[%" PetscInt_FMT "] = %g is negative", bundleFile, i,
               (double)f);
    PetscCheck(type == PetscFloorReal(type) && type >= 0.0 && type < (PetscReal)CSEM_NUM_SOURCE_TYPES, PETSC_COMM_SELF,
               PETSC_ERR_FILE_UNEXPECTED,
               "%s: /sources/type[%" PetscInt_FMT "] = %g is not 0 (electric dipole), 1 (magnetic dipole) or 2 (wire)", bundleFile, i,
               (double)type);
    PetscCheck(tx >= 0.0 && PetscAbsReal(tx - PetscFloorReal(tx + 0.5)) < 1e-6, PETSC_COMM_SELF, PETSC_ERR_FILE_UNEXPECTED,
               "%s: /sources/transmitter[%" PetscInt_FMT "] = %g is not a non-negative integer", bundleFile, i, (double)tx);
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Builds a source set from rows of loadSourceRows().
 *
 * freq is the frequency of the first row.
 */
PetscErrorCode createCsemSourceSet(const char *bundleFile, PetscInt numRows, const PetscReal rows[], CsemSourceSet *sources) {
  PetscFunctionBeginUser;

  PetscInt   numTx = 0, *count, *id;
  PetscReal *current;
  PetscBool  identity = PETSC_TRUE;

  sources->freq       = rows[CSEM_SRC_FREQ];
  sources->numDipoles = numRows;
  PetscCall(PetscMalloc1(numRows, &sources->sourceArray));
  PetscCall(PetscMalloc1(numRows, &id));
  for (PetscInt i = 0; i < numRows; i++) {
    const PetscReal *r = &rows[i * CSEM_SRC_NUM_COLUMNS];
    CsemSource      *s = &sources->sourceArray[i];
    for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) s->position[d] = r[CSEM_SRC_X + d];
    s->current      = r[CSEM_SRC_CURRENT];
    s->length       = r[CSEM_SRC_LENGTH];
    s->dipAngle     = r[CSEM_SRC_DIP];
    s->azimuthAngle = r[CSEM_SRC_AZIMUTH];
    s->type         = (CsemSourceType)(PetscInt)r[CSEM_SRC_TYPE];
    id[i]           = (PetscInt)PetscFloorReal(r[CSEM_SRC_TRANSMITTER] + 0.5);
    numTx           = PetscMax(numTx, id[i] + 1);
    if (id[i] != i) identity = PETSC_FALSE;
  }

  PetscCall(PetscCalloc2(numTx, &count, numTx, &current));
  for (PetscInt i = 0; i < numRows; i++) {
    const PetscInt t = id[i];
    if (count[t] == 0) current[t] = sources->sourceArray[i].current;
    PetscCheck(sources->sourceArray[i].current == current[t], PETSC_COMM_SELF, PETSC_ERR_FILE_UNEXPECTED,
               "%s: source row %" PetscInt_FMT " carries %g A, transmitter %" PetscInt_FMT " carries %g A", bundleFile, i + 1,
               (double)sources->sourceArray[i].current, t + 1, (double)current[t]);
    count[t]++;
  }
  for (PetscInt t = 0; t < numTx; t++)
    PetscCheck(count[t] > 0, PETSC_COMM_SELF, PETSC_ERR_FILE_UNEXPECTED,
               "%s: /sources/transmitter has no row for transmitter %" PetscInt_FMT, bundleFile, t + 1);
  PetscCall(PetscFree2(count, current));

  sources->numSources = numTx;
  if (identity) {
    sources->transmitter = NULL;
    PetscCall(PetscFree(id));
  } else
    sources->transmitter = id;

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Loads the CSEM transmitter set from the /sources group of the bundle.
 *
 * Forward modeling is monochromatic: the first entry's frequency applies to
 * the whole set.
 */
PetscErrorCode loadCsemSources(const PetgemParams *params, CsemSourceSet *sources) {
  PetscFunctionBeginUser;

  PetscInt   n;
  PetscReal *rows;

  PetscCall(loadSourceRows(params->inputFile, &n, &rows));
  for (PetscInt i = 0; i < n; i++)
    PetscCheck(rows[i * CSEM_SRC_NUM_COLUMNS + CSEM_SRC_FREQ] > 0.0, PETSC_COMM_SELF, PETSC_ERR_FILE_UNEXPECTED,
               "%s: /sources/freq[%" PetscInt_FMT "] is missing or not positive", params->inputFile, i);
  PetscCall(createCsemSourceSet(params->inputFile, n, rows, sources));
  PetscCall(PetscFree(rows));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Frees the dipole records and the transmitter map of a source set.
 *
 * Releases sourceArray and transmitter and resets the counters.
 *
 * @param[in,out] sources  Source set.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode destroyCsemSourceSet(CsemSourceSet *sources) {
  PetscFunctionBeginUser;
  PetscCall(PetscFree(sources->sourceArray));
  PetscCall(PetscFree(sources->transmitter));
  sources->numSources = 0;
  sources->numDipoles = 0;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Summary of the records of one transmitter.
 *
 * @param[in]  sources     Source set.
 * @param[in]  t           0-based transmitter.
 * @param[out] numRecords  Number of records.
 * @param[out] type        Kind shared by the records, or CSEM_NUM_SOURCE_TYPES when they differ.
 * @param[out] length      Summed length (m) or area (m^2).
 * @param[out] lo          Lower corner of the record positions.
 * @param[out] hi          Upper corner of the record positions.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode summarizeTransmitter(const CsemSourceSet *sources, PetscInt t, PetscInt *numRecords, CsemSourceType *type,
                                           PetscReal *length, PetscReal lo[NUM_DIMENSIONS], PetscReal hi[NUM_DIMENSIONS]) {
  PetscFunctionBeginUser;
  *numRecords = 0;
  *length     = 0.0;
  *type       = CSEM_NUM_SOURCE_TYPES;
  for (PetscInt k = 0; k < csemNumDipoles(sources); k++) {
    const CsemSource *s = &sources->sourceArray[k];
    if (csemDipoleTransmitter(sources, k) != t) continue;
    if (*numRecords == 0) {
      *type = s->type;
      for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) lo[d] = hi[d] = s->position[d];
    } else if (s->type != *type)
      *type = CSEM_NUM_SOURCE_TYPES;
    for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) {
      lo[d] = PetscMin(lo[d], s->position[d]);
      hi[d] = PetscMax(hi[d], s->position[d]);
    }
    *length += s->length;
    (*numRecords)++;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Name of a source kind, "mixed" for CSEM_NUM_SOURCE_TYPES.
 *
 * @param[in] type  Source kind.
 *
 * @return const char* Name.
 */
static const char *sourceTypeName(CsemSourceType type) {
  return (type >= 0 && type < CSEM_NUM_SOURCE_TYPES) ? csemSourceTypeNames[type] : "mixed";
}

/**
 * @brief Prints one source record as subsection lines.
 *
 * @param[in] comm  Communicator.
 * @param[in] s     Source record.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode logSourceRecord(MPI_Comm comm, const CsemSource *s) {
  PetscFunctionBeginUser;
  PetscCall(logSubKvf(comm, "Type", "%s", csemSourceTypeNames[s->type]));
  PetscCall(logSubKvf(comm, "Current (A)", "%s", formatReal(s->current)));
  PetscCall(logSubKvf(comm, s->type == CSEM_SOURCE_WIRE ? "Center (m)" : "Position (m)", "(%s, %s, %s)", formatReal(s->position[0]),
                      formatReal(s->position[1]), formatReal(s->position[2])));
  PetscCall(logSubKvf(comm, s->type == CSEM_SOURCE_MAGNETIC ? "Area (m^2)" : "Length (m)", "%s", formatReal(s->length)));
  PetscCall(logSubKvf(comm, "Dip / azimuth (deg)", "%s / %s", formatReal(s->dipAngle), formatReal(s->azimuthAngle)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the subsection of transmitter t: its record, or the summary
 *        of its records.
 *
 * @param[in] comm     Communicator.
 * @param[in] sources  Source set.
 * @param[in] t        Transmitter (0-based).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode logTransmitter(MPI_Comm comm, const CsemSourceSet *sources, PetscInt t) {
  PetscFunctionBeginUser;

  PetscInt       nd, first = -1;
  CsemSourceType type;
  PetscReal      length, lo[NUM_DIMENSIONS], hi[NUM_DIMENSIONS];
  char           title[32];

  PetscCall(summarizeTransmitter(sources, t, &nd, &type, &length, lo, hi));
  for (PetscInt k = 0; k < csemNumDipoles(sources) && first < 0; k++)
    if (csemDipoleTransmitter(sources, k) == t) first = k;
  PetscCall(PetscSNPrintf(title, sizeof(title), "Source %" PetscInt_FMT, t + 1));
  PetscCall(logSubsection(comm, title));
  if (nd == 1) {
    PetscCall(logSourceRecord(comm, &sources->sourceArray[first]));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(logSubKvf(comm, "Type", "%s", sourceTypeName(type)));
  PetscCall(logSubKvf(comm, "Current (A)", "%s", formatReal(sources->sourceArray[first].current)));
  PetscCall(logSubKvf(comm, "Records", "%" PetscInt_FMT, nd));
  PetscCall(logSubKvf(comm, type == CSEM_SOURCE_MAGNETIC ? "Summed area (m^2)" : "Summed length (m)", "%s", formatReal(length)));
  PetscCall(logSubKvf(comm, "Extent x (m)", "[%s, %s]", formatReal(lo[0]), formatReal(hi[0])));
  PetscCall(logSubKvf(comm, "Extent y (m)", "[%s, %s]", formatReal(lo[1]), formatReal(hi[1])));
  PetscCall(logSubKvf(comm, "Extent z (m)", "[%s, %s]", formatReal(lo[2]), formatReal(hi[2])));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the header of the source table.
 */
PetscErrorCode logCsemSourceTableHeader(MPI_Comm comm, const char *lead) {
  PetscFunctionBeginUser;
  PetscCall(PetscPrintf(comm, "   %s%6s  %-15s %7s  %-26s %8s %14s\n", lead, "Source", "Type", "Records", "Center (m)", "I (A)",
                        "L (m), A (m^2)"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the table row of transmitter t of a source set.
 */
PetscErrorCode logCsemSourceTableRow(MPI_Comm comm, const char *lead, const CsemSourceSet *sources, PetscInt t, PetscInt label) {
  PetscFunctionBeginUser;

  PetscInt       nd, first = -1;
  CsemSourceType type;
  PetscReal      length, lo[NUM_DIMENSIONS], hi[NUM_DIMENSIONS];
  char           center[64];

  PetscCall(summarizeTransmitter(sources, t, &nd, &type, &length, lo, hi));
  for (PetscInt k = 0; k < csemNumDipoles(sources) && first < 0; k++)
    if (csemDipoleTransmitter(sources, k) == t) first = k;
  PetscCall(PetscSNPrintf(center, sizeof(center), "(%s, %s, %s)", formatCompactReal(0.5 * (lo[0] + hi[0])),
                          formatCompactReal(0.5 * (lo[1] + hi[1])), formatCompactReal(0.5 * (lo[2] + hi[2]))));
  PetscCall(PetscPrintf(comm, "   %s%6" PetscInt_FMT "  %-15s %7" PetscInt_FMT "  %-26s %8s %14s\n", lead, label, sourceTypeName(type), nd,
                        center, formatCompactReal(sources->sourceArray[first].current), formatCompactReal(length)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the transmitters of a source set in the run report.
 *
 * The number of transmitters and of records by kind, then one subsection per
 * transmitter (its record, or the summary of its records), or one table row
 * per transmitter beyond CSEM_LOG_MAX_BLOCKS transmitters.
 *
 * @param[in] sources  Source set.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logCsemTransmitters(const CsemSourceSet *sources) {
  PetscFunctionBeginUser;

  MPI_Comm comm                           = PETSC_COMM_WORLD;
  PetscInt numType[CSEM_NUM_SOURCE_TYPES] = {0}, numKinds = 0;
  char     line[160] = "";

  for (PetscInt k = 0; k < csemNumDipoles(sources); k++) numType[sources->sourceArray[k].type]++;
  for (PetscInt i = 0; i < CSEM_NUM_SOURCE_TYPES; i++) {
    char part[48];
    if (!numType[i]) continue;
    PetscCall(PetscSNPrintf(part, sizeof(part), "%s%" PetscInt_FMT " %s%s", line[0] ? ", " : "", numType[i], csemSourceTypeNames[i],
                            numType[i] > 1 ? "s" : ""));
    PetscCall(PetscStrlcat(line, part, sizeof(line)));
    numKinds++;
  }
  PetscCall(logKvInt(comm, "Number of sources", sources->numSources));
  if (numKinds > 1)
    PetscCall(logKvf(comm, "Source records", "%" PetscInt_FMT " (%s)", csemNumDipoles(sources), line));
  else
    PetscCall(logKvStr(comm, "Source records", line));
  if (sources->numSources > CSEM_LOG_MAX_BLOCKS) {
    PetscCall(logCsemSourceTableHeader(comm, ""));
    for (PetscInt t = 0; t < sources->numSources; t++) PetscCall(logCsemSourceTableRow(comm, "", sources, t, t + 1));
  } else {
    for (PetscInt t = 0; t < sources->numSources; t++) PetscCall(logTransmitter(comm, sources, t));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Writes the attributes of transmitter k under groupPath.
 *
 * source_type is the kind of the records ("mixed" when they differ).
 */
PetscErrorCode writeCsemTransmitterAttributes(PetscViewer viewer, const char *groupPath, const CsemSourceSet *sources, PetscInt k) {
  PetscFunctionBeginUser;

  PetscInt       nd, first = -1;
  CsemSourceType type;
  PetscReal      length, lo[NUM_DIMENSIONS], hi[NUM_DIMENSIONS];

  PetscCall(summarizeTransmitter(sources, k, &nd, &type, &length, lo, hi));
  for (PetscInt j = 0; j < csemNumDipoles(sources) && first < 0; j++)
    if (csemDipoleTransmitter(sources, j) == k) first = j;
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, groupPath, "source_type", PETSC_STRING, sourceTypeName(type)));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, groupPath, "current", PETSC_REAL, &sources->sourceArray[first].current));
  if (nd == 1) {
    const CsemSource *s = &sources->sourceArray[first];
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, groupPath, "x_pos", PETSC_REAL, &s->position[0]));
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, groupPath, "y_pos", PETSC_REAL, &s->position[1]));
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, groupPath, "z_pos", PETSC_REAL, &s->position[2]));
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, groupPath, "length", PETSC_REAL, &s->length));
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, groupPath, "dip_angle", PETSC_REAL, &s->dipAngle));
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, groupPath, "azimuth_angle", PETSC_REAL, &s->azimuthAngle));
  } else {
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, groupPath, "num_records", PETSC_INT, &nd));
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, groupPath, "length", PETSC_REAL, &length));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "CSEM sources" section of the forward run report: the
 *        frequency followed by logCsemTransmitters().
 */
PetscErrorCode logForwardSources(const CsemSourceSet *sources) {
  PetscFunctionBeginUser;

  MPI_Comm comm = PETSC_COMM_WORLD;

  PetscCall(logSection(comm, "CSEM sources"));
  PetscCall(logKvReal(comm, "Frequency (Hz)", sources->freq));
  PetscCall(logCsemTransmitters(sources));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Configures the CSEM grid: H(curl) and H1 sections with PETGEM_BC_PEC.
 */
PetscErrorCode setupCsemGrid(PetscInt order, DM *dm, Grid *grid) {
  PetscFunctionBeginUser;
  PetscCall(setupNedelecGrid(order, PETGEM_BC_PEC, dm, grid));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Computes electric and magnetic fields at receivers (forward kernel).
 *
 * Locates the receivers in the mesh, interpolates the H(curl) solution X to
 * obtain E at each receiver, derives H via H = curl(E)/(iωμ), and writes a
 * SINGLE HDF5 response file containing every source. The file groups the
 * responses by source (one subgroup per transmitter) and carries run-wide
 * provenance attributes at the root:
 *
 *   /                              root attrs: petgem_version, input_filename,
 *                                              date, order, mpi_tasks,
 *                                              num_sources, frequency
 *   /sources/src{k}/               attrs: frequency and the attributes of
 *                                         writeCsemTransmitterAttributes()
 *   /sources/src{k}/fields/        Ex, Ey, Ez, Hx, Hy, Hz (PETSc Vec)
 *   /sources/src{k}/secondary_fields/  Ex..Hz of X (addPrimary only)
 *
 * With addPrimary the root attribute formulation is "secondary" and fields
 * holds X plus the primary field.
 *
 * The output filename is `{output_directory}/{output_filename}.h5`. All Vec
 * writes are collective on the kernel's MPI communicator and go through
 * PETSc's HDF5 viewer; no rank-0 gather happens.
 *
 * `receivers` is the serial Vec (PETSC_COMM_SELF, length 3·N_recv) returned
 * by loadModelInputs - passed through so postprocessing does not re-open the
 * input HDF5.
 *
 * @note Assumes 3D H(curl) Nédélec elements. Receivers outside the
 *       computational domain trigger a warning and are skipped.
 */
PetscErrorCode computeCsemResponses(const PetgemParams *params, const CsemSourceSet sources, const DM dm, const Grid *grid, Vec receivers,
                                    const Mat X, CsemReceiverPrimaryFn addPrimary, void *ctx) {
  PetscFunctionBeginUser;

  /* Variable declarations */
  const PetscScalar             constFactor = iOmegaMu(sources.freq);
  Vec                           fields[NUM_RECEIVER_FIELDS];
  PetscViewer                   viewer;
  char                          outFileName[PETSC_MAX_PATH_LEN];
  char                          groupPath[64];
  ReceiverInterpolationMatrices Q;
  MPI_Comm                      comm = PetscObjectComm((PetscObject)dm);

  /* Receiver interpolation operators, shared by all sources */
  PetscCall(buildReceiverInterpolationMatrices(receivers, dm, grid, &Q));
  PetscCall(createReceiverFields(&Q, fields));

  /* Single output file with the run provenance at the root */
  PetscCall(buildOutputPath(params, ".h5", outFileName, sizeof(outFileName)));
  PetscCall(PetscViewerHDF5Open(comm, outFileName, FILE_MODE_WRITE, &viewer));
  PetscCall(writeRunProvenance(viewer, params, PETGEM_SIM_FM));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "num_sources", PETSC_INT, &sources.numSources));
  PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "frequency", PETSC_REAL, &sources.freq));
  if (addPrimary) PetscCall(PetscViewerHDF5WriteAttribute(viewer, NULL, "formulation", PETSC_STRING, "secondary"));

  for (PetscInt i = 0; i < sources.numSources; i++) {
    Vec x;

    /* E and H at the receivers for this source */
    PetscCall(MatDenseGetColumnVecRead(X, i, &x));
    PetscCall(interpolateReceiverFields(&Q, x, constFactor, fields));
    PetscCall(MatDenseRestoreColumnVecRead(X, i, &x));

    /* /sources/src{k}/secondary_fields/{Ex..Hz}, then total = secondary + primary */
    if (addPrimary) {
      PetscCall(PetscSNPrintf(groupPath, sizeof(groupPath), "/sources/src%" PetscInt_FMT "/secondary_fields", i + 1));
      PetscCall(PetscViewerHDF5PushGroup(viewer, groupPath));
      for (PetscInt comp = 0; comp < NUM_RECEIVER_FIELDS; comp++) PetscCall(VecView(fields[comp], viewer));
      PetscCall(PetscViewerHDF5PopGroup(viewer));
      PetscCall(addPrimary(i, &Q, receivers, fields, ctx));
    }

    /* /sources/src{k}/fields/{Ex..Hz} */
    PetscCall(PetscSNPrintf(groupPath, sizeof(groupPath), "/sources/src%" PetscInt_FMT "/fields", i + 1));
    PetscCall(PetscViewerHDF5PushGroup(viewer, groupPath));
    for (PetscInt comp = 0; comp < NUM_RECEIVER_FIELDS; comp++) PetscCall(VecView(fields[comp], viewer));
    PetscCall(PetscViewerHDF5PopGroup(viewer));

    /* /sources/src{k} attributes */
    PetscCall(PetscSNPrintf(groupPath, sizeof(groupPath), "/sources/src%" PetscInt_FMT, i + 1));
    PetscCall(PetscViewerHDF5WriteAttribute(viewer, groupPath, "frequency", PETSC_REAL, &sources.freq));
    PetscCall(writeCsemTransmitterAttributes(viewer, groupPath, &sources, i));
  }

  PetscCall(PetscViewerDestroy(&viewer));
  PetscCall(destroyReceiverFields(fields));
  PetscCall(destroyReceiverInterpolationMatrices(&Q));

  PetscFunctionReturn(PETSC_SUCCESS);
}
