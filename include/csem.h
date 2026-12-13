/*
 * Filename: csem.h
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-10-09
 *
 * Description:
 * CSEM physics: transmitters, the PEC grid, the right-hand side of the source
 * records and the fields at the receivers.
 */

#ifndef CSEM_H
#define CSEM_H

#include <petsc.h>

#include "grid.h"
#include "io.h"
#include "receiver_interp.h"

/** @brief simulation_type tag of fm.csem products. */
#define PETGEM_SIM_FM "fm.csem"

/**
 * @brief Kind of a CSEM source record.
 *
 * Electric dipole: point dipole of moment I L d at the position. Magnetic
 * dipole: point dipole of moment I A d, with A = length the effective area
 * (m^2, turns included). Wire: straight segment of length L along d centered at
 * the position, carrying I from its start to its end.
 */
typedef enum { CSEM_SOURCE_ELECTRIC = 0, CSEM_SOURCE_MAGNETIC = 1, CSEM_SOURCE_WIRE = 2, CSEM_NUM_SOURCE_TYPES } CsemSourceType;

/** @brief Names of the source kinds, indexed by CsemSourceType. */
extern const char *const csemSourceTypeNames[CSEM_NUM_SOURCE_TYPES];

/**
 * @brief A single CSEM source record (dipole or wire segment).
 */
typedef struct {
  PetscReal      position[3];  /**< Dipole position or segment center (x, y, z). */
  PetscReal      current;      /**< Electric current (A). */
  PetscReal      length;       /**< Dipole or segment length (m); effective area (m^2) of a magnetic dipole. */
  PetscReal      dipAngle;     /**< Dip angle (degrees). */
  PetscReal      azimuthAngle; /**< Azimuth angle (degrees). */
  CsemSourceType type;         /**< Kind of source. */
} CsemSource;

/**
 * @brief A set of CSEM transmitters sharing one operating frequency.
 *
 * Without `transmitter`, dipole k of `sourceArray` is transmitter k. With it,
 * `sourceArray` holds `numDipoles` dipoles and the dipoles of a transmitter
 * are summed into one right-hand side (a wire or loop made of segments).
 */
typedef struct {
  PetscReal   freq;        /**< Operating frequency (Hz). */
  PetscInt    numSources;  /**< Number of transmitters (right-hand sides). */
  CsemSource *sourceArray; /**< Dipole records: numSources, or numDipoles with `transmitter`. */
  PetscInt    numDipoles;  /**< Number of dipoles when `transmitter` is set. */
  PetscInt   *transmitter; /**< 0-based transmitter of each dipole, or NULL. */
} CsemSourceSet;

/**
 * @brief Number of dipoles of a source set.
 *
 * @param[in] set  Source set.
 *
 * @return numDipoles with a transmitter map, numSources otherwise.
 */
static inline PetscInt csemNumDipoles(const CsemSourceSet *set) {
  return set->transmitter ? set->numDipoles : set->numSources;
}

/**
 * @brief Transmitter of a dipole.
 *
 * @param[in] set  Source set.
 * @param[in] k    0-based dipole.
 *
 * @return 0-based transmitter of dipole k.
 */
static inline PetscInt csemDipoleTransmitter(const CsemSourceSet *set, PetscInt k) {
  return set->transmitter ? set->transmitter[k] : k;
}

/**
 * @brief Adds the primary field of source k (0-based) to the fields at the receivers.
 *
 * @param[in]     k          Source index.
 * @param[in]     Q          Receiver interpolation matrices.
 * @param[in]     receivers  Serial Vec of 3·N_recv receiver coordinates.
 * @param[in,out] fields     Fields at the receivers.
 * @param[in]     ctx        User context.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
typedef PetscErrorCode (*CsemReceiverPrimaryFn)(PetscInt k, const ReceiverInterpolationMatrices *Q, Vec receivers,
                                                Vec fields[NUM_RECEIVER_FIELDS], void *ctx);

/** @brief Columns of a /sources row (loadSourceRows). */
typedef enum {
  CSEM_SRC_FREQ,
  CSEM_SRC_X,
  CSEM_SRC_Y,
  CSEM_SRC_Z,
  CSEM_SRC_CURRENT,
  CSEM_SRC_LENGTH,
  CSEM_SRC_DIP,
  CSEM_SRC_AZIMUTH,
  CSEM_SRC_TYPE,
  CSEM_SRC_TRANSMITTER,
  CSEM_SRC_NUM_COLUMNS
} CsemSourceColumn;

/**
 * @brief Reads the /sources group of a bundle as a row table.
 *
 * Row i holds entry i in CSEM_SRC_* column order: frequency, position,
 * current, length, dip, azimuth, type and transmitter. The optional datasets
 * give defaults when absent: /sources/freq 0, /sources/type
 * CSEM_SOURCE_ELECTRIC and /sources/transmitter the row index.
 *
 * @param[in]  bundleFile  Path to the PETGEM HDF5 bundle.
 * @param[out] numRows     Number of entries.
 * @param[out] rows        numRows x CSEM_SRC_NUM_COLUMNS reals; free with PetscFree().
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode loadSourceRows(const char *bundleFile, PetscInt *numRows, PetscReal **rows);

/**
 * @brief Loads the CSEM transmitter set from the bundle's /sources group.
 *
 * Reads on PETSC_COMM_SELF (each rank reads independently):
 *   - /sources/freq         per-entry frequency; freq[0] applies to the set
 *   - /sources/position     Vec of 3·N_src reals
 *   - /sources/current      Vec of N_src reals
 *   - /sources/length       Vec of N_src reals
 *   - /sources/dipAngle     Vec of N_src reals
 *   - /sources/azimuthAngle Vec of N_src reals
 *   - /sources/type         optional CsemSourceType of each row
 *   - /sources/transmitter  optional 0-based transmitter of each row, see createCsemSourceSet()
 *
 * @param[in]  params  Parameters; inputFile is read.
 * @param[out] sources    Transmitter set; sourceArray is allocated here.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode loadCsemSources(const PetgemParams *params, CsemSourceSet *sources);

/**
 * @brief Builds a source set from rows of loadSourceRows().
 *
 * The transmitter ids must cover 0 .. T-1 and the dipoles of a transmitter
 * must carry the same current. The map is kept only when some transmitter
 * has more than one dipole.
 *
 * @param[in]  bundleFile  Bundle name, for error messages.
 * @param[in]  numRows     Number of rows.
 * @param[in]  rows        numRows x CSEM_SRC_NUM_COLUMNS reals.
 * @param[out] sources     Source set; sourceArray and transmitter are allocated here.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode createCsemSourceSet(const char *bundleFile, PetscInt numRows, const PetscReal rows[], CsemSourceSet *sources);

/**
 * @brief Frees the dipole records and the transmitter map of a source set.
 *
 * @param[in,out] sources  Source set.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode destroyCsemSourceSet(CsemSourceSet *sources);

/**
 * @brief Copies transmitters first..first+count-1 of a source set, renumbered from 0.
 *
 * @param[in]  sources  Source set.
 * @param[in]  first    First transmitter (0-based).
 * @param[in]  count    Number of transmitters, at least 1.
 * @param[out] subset   Source set of the copied transmitters; free with destroyCsemSourceSet().
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode extractCsemTransmitters(const CsemSourceSet *sources, PetscInt first, PetscInt count, CsemSourceSet *subset);

/**
 * @brief Prints the header of the source table of the run report.
 *
 * @param[in] comm  Communicator (rank 0 prints).
 * @param[in] lead  Header text of the columns printed before the table,
 *                  with its trailing separator ("" for none).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logCsemSourceTableHeader(MPI_Comm comm, const char *lead);

/**
 * @brief Prints the source-table row of one transmitter: type, number of
 *        records, center of the record positions, current, summed length
 *        (area for magnetic dipoles) and, for a single record, dip and
 *        azimuth.
 *
 * @param[in] comm     Communicator (rank 0 prints).
 * @param[in] lead     Text of the columns printed before the row, with its
 *                     trailing separator ("" for none).
 * @param[in] sources  Source set.
 * @param[in] t        Transmitter (0-based).
 * @param[in] label    Number printed in the Source column.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logCsemSourceTableRow(MPI_Comm comm, const char *lead, const CsemSourceSet *sources, PetscInt t, PetscInt label);

/**
 * @brief Prints the transmitters of a source set in the run report.
 *
 * The number of transmitters and of records by kind, followed by one table
 * row per transmitter (logCsemSourceTableRow).
 *
 * @param[in] sources  Source set.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logCsemTransmitters(const CsemSourceSet *sources);

/**
 * @brief Writes the attributes of transmitter k under groupPath.
 *
 * Every transmitter writes source_type (a csemSourceTypeNames entry, or
 * "mixed") and current. A single record also writes x_pos, y_pos, z_pos,
 * length, dip_angle and azimuth_angle; a grouped transmitter writes
 * num_records and the summed length.
 *
 * @param[in] viewer     HDF5 viewer.
 * @param[in] groupPath  Group of the transmitter.
 * @param[in] sources    Source set.
 * @param[in] k          0-based transmitter.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode writeCsemTransmitterAttributes(PetscViewer viewer, const char *groupPath, const CsemSourceSet *sources, PetscInt k);

/**
 * @brief Prints the "CSEM sources" section of the forward run report.
 *
 * @param[in] sources  Transmitter set loaded by loadCsemSources().
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logForwardSources(const CsemSourceSet *sources);

/**
 * @brief CSEM grid: setupNedelecGrid with PETGEM_BC_PEC.
 *
 * @param[in]     order   Basis order.
 * @param[in,out] dm      DMPlex mesh configured with the FE sections.
 * @param[out]    grid    Grid struct filled with mesh statistics and FemSpace.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode setupCsemGrid(PetscInt order, DM *dm, Grid *grid);

/**
 * @brief Moment of a dipole record.
 *
 * Electric dipole and wire: I L d (A m). Magnetic dipole: I A d (A m^2).
 *
 * @param[in]  src     Source record.
 * @param[out] moment  Moment along d = computeVectorRotation(azimuth, dip).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode computeCsemSourceMoment(const CsemSource *src, PetscReal moment[NUM_DIMENSIONS]);

/**
 * @brief End points of a wire segment.
 *
 * @param[in]  src    Source record (any kind; the segment of length L along d centered at the position).
 * @param[out] start  position - L d / 2.
 * @param[out] end    position + L d / 2.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode computeCsemWireEnds(const CsemSource *src, PetscReal start[NUM_DIMENSIONS], PetscReal end[NUM_DIMENSIONS]);

/**
 * @brief Tests whether a source touches flagged cells on any rank.
 *
 * A dipole touches a cell that contains its position; a wire touches a cell
 * that it crosses over a positive length, its faces and edges included.
 * Sources outside the mesh give PETSC_FALSE.
 *
 * @param[in]  dm         DMPlex mesh.
 * @param[in]  grid       Grid (local cell range).
 * @param[in]  cells      Flag per local cell (cell - cellStart).
 * @param[in]  src        Source record.
 * @param[out] inCells    Same value on every rank.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode csemSourceInCells(const DM dm, const Grid *grid, const PetscBool cells[], const CsemSource *src, PetscBool *inCells);

/**
 * @brief Assembles the CSEM right-hand side matrix.
 *
 * Produces B with one column per transmitter, with Dirichlet boundary dofs
 * eliminated, ready for solveMaxwellSystem. Column t is constFactor times the
 * sum over the records of transmitter t of
 *   electric dipole:  <N_j, I L d> at the position,
 *   magnetic dipole:  I A d . (curl N_j) at the position,
 *   wire:             I int_segment N_j . d dl, by Gauss-Legendre quadrature
 *                     of order + 1 points on each piece of the segment inside
 *                     a cell (exact for the polynomial basis).
 * A wire piece on a face or an edge shared by several cells is weighted by
 * the inverse of the number of cells that hold it.
 *
 * @param[in]  sources      Transmitter set (one column of B per transmitter; the
 *                          records of a transmitter are summed).
 * @param[in]  dm           DMPlex mesh and H(curl) discretization.
 * @param[in]  grid         Finite-element grid descriptor.
 * @param[in]  constFactor  Scaling of B (i omega mu in the frequency domain).
 * @param[out] B            Assembled right-hand side matrix.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 *
 * @note A wire that leaves the mesh is an error.
 */
PetscErrorCode assembleCsemRhs(const CsemSourceSet sources, const DM dm, const Grid *grid, const PetscScalar constFactor, Mat *B);

/**
 * @brief Computes electric and magnetic fields at receivers (forward kernel).
 *
 * Locates the receivers in the mesh, interpolates the H(curl) solution X to
 * obtain E (and H via H = curl(E)/(i omega mu)) at each receiver, and writes a
 * SINGLE HDF5 response file containing every source. The file layout is:
 *
 *   /                              root attrs: petgem_version, input_filename,
 *                                              date, order, mpi_tasks,
 *                                              num_sources, frequency
 *   /sources/src{k}/               attrs: frequency, x_pos, y_pos, z_pos,
 *                                         current, length, dip_angle,
 *                                         azimuth_angle
 *   /sources/src{k}/fields/        Ex, Ey, Ez, Hx, Hy, Hz (PETSc Vec)
 *
 * With addPrimary, X is the secondary field: the root attribute formulation
 * is "secondary", /sources/src{k}/secondary_fields/ holds the fields of X and
 * /sources/src{k}/fields/ the total fields (X plus the primary field).
 *
 * The output filename is `{output_directory}/{output_filename}.h5`. All Vec
 * writes are collective on the kernel communicator through PETSc's HDF5
 * viewer. `receivers` is the serial Vec (PETSC_COMM_SELF, length 3·N_recv)
 * returned by loadModelInputs.
 *
 * @param[in] params      Parameters (output paths).
 * @param[in] sources     Transmitter set (one solution column per source).
 * @param[in] dm          DMPlex mesh and H(curl) discretization.
 * @param[in] grid        Finite-element grid descriptor.
 * @param[in] receivers   Serial Vec of 3·N_recv receiver coordinates.
 * @param[in] X           Solution matrix, one column per source.
 * @param[in] addPrimary  Adds the primary field of a source to the receiver fields, or NULL (total field).
 * @param[in] ctx         Context passed to addPrimary.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode computeCsemResponses(const PetgemParams *params, const CsemSourceSet sources, const DM dm, const Grid *grid, Vec receivers,
                                    const Mat X, CsemReceiverPrimaryFn addPrimary, void *ctx);

#endif /* CSEM_H */
