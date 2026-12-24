/*
 * Filename: grid.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-02-03
 *
 * Description:
 * Grid-handling functions used throughout PETGEM, built on PETSc's DMPlex.
 */

/* PETSc libraries */
#include <petscdmplex.h>
#include <petscviewerhdf5.h>

/* PETGEM functions */
#include "common.h"
#include "constants.h"
#include "fem.h"
#include "grid.h"
#include "trace.h"

/** Entries of the cell key of locatePoints: degenerate flag, then z, y, x of the centroid. */
#define CELL_KEY_SIZE 4

/**
 * @brief Number of points in [start, end) owned by this rank.
 *
 * @param[in] globalNumbering  Global point numbering of the DM (negative for
 *                             points owned elsewhere).
 * @param[in] pStart           First point of the chart.
 * @param[in] start            First point of the range.
 * @param[in] end              End of the range (exclusive).
 *
 * @return PetscInt Number of owned points.
 */
static PetscInt countOwnedPoints(const PetscInt *globalNumbering, PetscInt pStart, PetscInt start, PetscInt end) {
  PetscInt n = 0;
  for (PetscInt p = start; p < end; p++) {
    if (globalNumbering[p - pStart] >= 0) n++;
  }
  return n;
}

/**
 * @brief Sets the per-cell H(curl) dof counts and offsets of a basis order.
 *
 * The closure order of DMPlex is volume, faces, edges.
 *
 * @param[in]  order  Basis order.
 * @param[out] fem    Numbers of dofs per entity and cell, and the offsets of each
 *                    entity class.
 */
static void setupFemSpace(PetscInt order, FemSpace *fem) {
  fem->order           = order;
  fem->numDofPerEdge   = order;
  fem->numDofPerFace   = order * (order - 1);
  fem->numDofPerVolume = order * (order - 1) * (order - 2) / 2;
  fem->numEdgeDof      = NUM_EDGES_PER_CELL * fem->numDofPerEdge;
  fem->numFaceDof      = NUM_FACES_PER_CELL * fem->numDofPerFace;
  fem->numVolumeDof    = fem->numDofPerVolume;
  fem->numDofInCell    = order * (order + 2) * (order + 3) / 2;
  fem->numH1DofInCell  = (order + 1) * (order + 2) * (order + 3) / 6;

  fem->volumeDofOffset = fem->numVolumeDof ? 0 : fem->numDofInCell;
  fem->faceDofOffset   = fem->numFaceDof ? fem->numVolumeDof : fem->numDofInCell;
  fem->edgeDofOffset   = fem->numVolumeDof + fem->numFaceDof;
}

/**
 * @brief Attaches a one-field local section to a DM.
 *
 * @param[in] dm           DMPlex mesh.
 * @param[in] numDof       Number of dofs per point at each depth (vertex, edge, face,
 *                         cell).
 * @param[in] constrained  Constrained points, or NULL.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode setLocalSection(DM dm, const PetscInt numDof[4], IS *constrained) {
  PetscFunctionBeginUser;
  PetscSection section;
  PetscInt     numComp[] = {1}, bcField[] = {0};
  PetscInt     numBc = constrained ? 1 : 0;

  PetscCall(DMSetNumFields(dm, 1));
  PetscCall(DMPlexCreateSection(dm, NULL, numComp, numDof, numBc, numBc ? bcField : NULL, NULL, constrained, NULL, &section));
  PetscCall(DMSetLocalSection(dm, section));
  PetscCall(PetscSectionDestroy(&section));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Centroid of a cell with the vertices summed in lexicographic order.
 *
 * The result depends only on the vertex coordinates, not on their order in the
 * local closure, so every process computes the same value for the same cell.
 *
 * @param[in]  cell      Cell with the vertex coordinates.
 * @param[out] centroid  Centroid (x, y, z).
 */
static void sortedCentroid(const Cell *cell, PetscReal centroid[NUM_DIMENSIONS]) {
  PetscInt order[NUM_VERTICES_PER_CELL] = {0, 1, 2, 3};

  for (PetscInt i = 1; i < NUM_VERTICES_PER_CELL; i++) {
    for (PetscInt j = i; j > 0; j--) {
      const PetscReal *a = &cell->coordinates[NUM_DIMENSIONS * order[j - 1]], *b = &cell->coordinates[NUM_DIMENSIONS * order[j]];
      PetscInt         d = 0;
      while (d < NUM_DIMENSIONS && a[d] == b[d]) d++;
      if (d == NUM_DIMENSIONS || a[d] < b[d]) break;
      const PetscInt t = order[j - 1];
      order[j - 1]     = order[j];
      order[j]         = t;
    }
  }
  for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) {
    centroid[d] = 0.0;
    for (PetscInt i = 0; i < NUM_VERTICES_PER_CELL; i++) centroid[d] += cell->coordinates[NUM_DIMENSIONS * order[i] + d];
    centroid[d] /= NUM_VERTICES_PER_CELL;
  }
}

/**
 * @brief Whether a non-degenerate cell contains a point.
 *
 * Uses the tolerance of the DMPlex simplex point location (sqrt(machine
 * epsilon) on the [-1, 1] reference tetrahedron).
 *
 * @param[in]  dm        DMPlex mesh.
 * @param[in]  cellId    Cell.
 * @param[in]  point     Point coordinates.
 * @param[out] cell      Cell with the vertex coordinates.
 * @param[out] contains  PETSC_TRUE when |detJ| > PETSC_SMALL and the point lies
 *                       in the cell.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode cellContainsPoint(const DM dm, PetscInt cellId, const PetscReal point[NUM_DIMENSIONS], Cell *cell,
                                        PetscBool *contains) {
  PetscFunctionBeginUser;
  const PetscReal tol = 0.5 * PETSC_SQRT_MACHINE_EPSILON;
  PetscReal       xi[NUM_DIMENSIONS];

  *contains = PETSC_FALSE;
  PetscCall(extractCellCoordinates(dm, cellId, cell));
  PetscCall(computeCellJacobian(cell));
  if (PetscAbsReal(cell->detJacobian) <= PETSC_SMALL) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(tetrahedronXyzToReference(cell->coordinates, point, xi));
  if (xi[0] >= -tol && xi[1] >= -tol && xi[2] >= -tol && xi[0] + xi[1] + xi[2] <= 1.0 + tol) *contains = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Cell key of locatePoints: degenerate flag, then the centroid z, y, x.
 *
 * @param[in]  cell        Cell with the vertex coordinates.
 * @param[in]  degenerate  Whether the cell is degenerate.
 * @param[out] key         Key.
 */
static void cellKey(const Cell *cell, PetscBool degenerate, PetscReal key[CELL_KEY_SIZE]) {
  PetscReal centroid[NUM_DIMENSIONS];

  sortedCentroid(cell, centroid);
  key[0] = degenerate ? 1.0 : 0.0;
  for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) key[1 + d] = centroid[NUM_DIMENSIONS - 1 - d];
}

/**
 * @brief Whether key a precedes key b in lexicographic order.
 *
 * @param[in] a  Key.
 * @param[in] b  Key.
 *
 * @return PETSC_TRUE when a < b.
 */
static PetscBool cellKeyLess(const PetscReal a[CELL_KEY_SIZE], const PetscReal b[CELL_KEY_SIZE]) {
  for (PetscInt k = 0; k < CELL_KEY_SIZE; k++)
    if (a[k] != b[k]) return a[k] < b[k] ? PETSC_TRUE : PETSC_FALSE;
  return PETSC_FALSE;
}

/**
 * @brief Configures a DMPlex object with H(curl) and H1 sections.
 *
 * Marks the outer boundary faces (label "Boundary", value 100), attaches the
 * order-p Nedelec section (boundary dofs constrained for PETGEM_BC_PEC), clones
 * the DM for the P_order H1 space used by the discrete gradient, and counts the
 * global mesh entities.
 */
PetscErrorCode setupNedelecGrid(PetscInt order, PetgemBoundaryCondition bc, DM *dm, Grid *grid) {
  PetscFunctionBeginUser;

  DMLabel         labelBoundary;
  IS              boundaryIs, globalNumbering;
  const PetscInt *gidxs;
  PetscInt        pStart, start, end;
  PetscInt        localCounts[4], globalCounts[4];

  traceBeginOperation(TRACE_OP_SECTIONS);
  PetscCall(PetscMemzero(grid, sizeof(*grid)));
  setupFemSpace(order, &grid->fem);
  grid->bc = bc;

  PetscCall(DMViewFromOptions(*dm, NULL, "-dm_view"));

  /* Outer boundary faces */
  PetscCall(DMCreateLabel(*dm, "Boundary"));
  PetscCall(DMGetLabel(*dm, "Boundary", &labelBoundary));
  PetscCall(DMPlexMarkBoundaryFaces(*dm, 100, labelBoundary));
  PetscCall(DMPlexLabelComplete(*dm, labelBoundary));
  PetscCall(DMLabelGetStratumIS(labelBoundary, 100, &boundaryIs));

  /* H(curl) section: dofs per vertex, edge, face, volume */
  {
    const PetscInt numDof[4] = {0, grid->fem.numDofPerEdge, grid->fem.numDofPerFace, grid->fem.numDofPerVolume};
    PetscCall(setLocalSection(*dm, numDof, bc == PETGEM_BC_PEC ? &boundaryIs : NULL));
  }
  PetscCall(ISDestroy(&boundaryIs));

  /* P_order H1 section (nodal + bubbles), so that grad(P_order) lies in Nedelec_order */
  {
    const PetscInt numDof[4] = {1, order - 1, (order - 1) * (order - 2) / 2, (order - 1) * (order - 2) * (order - 3) / 6};
    PetscCall(DMClone(*dm, &grid->H1dm));
    PetscCall(setLocalSection(grid->H1dm, numDof, NULL));
  }

  /* Local cell range and global entity counts */
  PetscCall(DMPlexGetHeightStratum(*dm, 0, &grid->cellStart, &grid->cellEnd));
  PetscCall(DMPlexCreatePointNumbering(*dm, &globalNumbering));
  PetscCall(ISGetIndices(globalNumbering, &gidxs));
  PetscCall(DMPlexGetChart(*dm, &pStart, NULL));
  localCounts[0] = grid->cellEnd - grid->cellStart;
  for (PetscInt depth = 2; depth >= 0; depth--) {
    PetscCall(DMPlexGetDepthStratum(*dm, depth, &start, &end));
    localCounts[3 - depth] = countOwnedPoints(gidxs, pStart, start, end);
  }
  PetscCall(ISRestoreIndices(globalNumbering, &gidxs));
  PetscCall(ISDestroy(&globalNumbering));
  PetscCallMPI(MPI_Allreduce(localCounts, globalCounts, 4, MPIU_INT, MPI_SUM, PetscObjectComm((PetscObject)*dm)));
  grid->numCellsGlobal    = globalCounts[0];
  grid->numFacesGlobal    = globalCounts[1];
  grid->numEdgesGlobal    = globalCounts[2];
  grid->numVerticesGlobal = globalCounts[3];
  traceEndOperation();

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Releases the H1 DM owned by a grid.
 */
PetscErrorCode destroyGrid(Grid *grid) {
  PetscFunctionBeginUser;
  PetscCall(DMDestroy(&grid->H1dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Locates the cell of each point with a rule independent of the partition.
 *
 * Among all cells that contain a point (several when it lies on a face, edge or
 * vertex), the selected one has the lowest centroid, compared by z, then y,
 * then x; degenerate cells are selected only when no other cell contains the
 * point.
 */
PetscErrorCode locatePoints(const DM dm, Vec points, PetscInt cellOf[], PetscMPIInt owner[]) {
  PetscFunctionBeginUser;
  MPI_Comm           comm = PetscObjectComm((PetscObject)dm);
  PetscSF            sf   = NULL;
  PetscInt           size, numPoints, numFound, cStart, cEnd;
  PetscReal         *key, *best;
  PetscMPIInt        rank, nprocs;
  const PetscInt    *found;
  const PetscSFNode *inCell;
  const PetscScalar *coords;

  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  PetscCallMPI(MPI_Comm_size(comm, &nprocs));
  PetscCall(VecGetSize(points, &size));
  numPoints = size / NUM_DIMENSIONS;
  PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
  PetscCall(DMLocatePoints(dm, points, DM_POINTLOCATION_REMOVE, &sf));
  PetscCall(PetscSFGetGraph(sf, NULL, &numFound, &found, &inCell));
  PetscCall(VecGetArrayRead(points, &coords));
  PetscCall(PetscMalloc2(CELL_KEY_SIZE * numPoints, &key, numPoints, &best));
  for (PetscInt i = 0; i < CELL_KEY_SIZE * numPoints; i++) key[i] = PETSC_MAX_REAL;
  for (PetscInt r = 0; r < numPoints; r++) cellOf[r] = -1;

  /* Local candidates: the cells around the vertices of the located cell */
  for (PetscInt i = 0; i < numFound; i++) {
    const PetscInt r = found ? found[i] : i;
    const PetscInt c = inCell[i].index;
    PetscReal      point[NUM_DIMENSIONS];
    PetscInt       closureSize = 0, *closure = NULL;

    if (c < 0 || r < 0 || r >= numPoints) continue;
    for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) point[d] = PetscRealPart(coords[NUM_DIMENSIONS * r + d]);
    PetscCall(DMPlexGetTransitiveClosure(dm, c, PETSC_TRUE, &closureSize, &closure));
    for (PetscInt v = 0; v < 2 * closureSize; v += 2) {
      PetscInt depth, starSize = 0, *star = NULL;

      PetscCall(DMPlexGetPointDepth(dm, closure[v], &depth));
      if (depth != 0) continue;
      PetscCall(DMPlexGetTransitiveClosure(dm, closure[v], PETSC_FALSE, &starSize, &star));
      for (PetscInt s = 0; s < 2 * starSize; s += 2) {
        const PetscInt cc = star[s];
        Cell           cell;
        PetscBool      contains;
        PetscReal      k[CELL_KEY_SIZE];

        if (cc < cStart || cc >= cEnd) continue;
        PetscCall(cellContainsPoint(dm, cc, point, &cell, &contains));
        if (!contains) continue;
        cellKey(&cell, PETSC_FALSE, k);
        if (cellKeyLess(k, &key[CELL_KEY_SIZE * r])) {
          PetscCall(PetscArraycpy(&key[CELL_KEY_SIZE * r], k, CELL_KEY_SIZE));
          cellOf[r] = cc;
        }
      }
      PetscCall(DMPlexRestoreTransitiveClosure(dm, closure[v], PETSC_FALSE, &starSize, &star));
    }
    PetscCall(DMPlexRestoreTransitiveClosure(dm, c, PETSC_TRUE, &closureSize, &closure));
    if (cellOf[r] < 0) {
      Cell      cell;
      PetscReal k[CELL_KEY_SIZE];
      PetscCall(extractCellCoordinates(dm, c, &cell));
      cellKey(&cell, PETSC_TRUE, k);
      if (cellKeyLess(k, &key[CELL_KEY_SIZE * r])) PetscCall(PetscArraycpy(&key[CELL_KEY_SIZE * r], k, CELL_KEY_SIZE));
      cellOf[r] = c;
    }
  }

  /* Global lexicographic minimum of the key, then the lowest rank */
  for (PetscInt k = 0; k < CELL_KEY_SIZE; k++) {
    for (PetscInt r = 0; r < numPoints; r++) best[r] = key[CELL_KEY_SIZE * r + k];
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, best, (PetscMPIInt)numPoints, MPIU_REAL, MPI_MIN, comm));
    for (PetscInt r = 0; r < numPoints; r++) {
      if (key[CELL_KEY_SIZE * r + k] == best[r]) continue;
      for (PetscInt e = 0; e < CELL_KEY_SIZE; e++) key[CELL_KEY_SIZE * r + e] = PETSC_MAX_REAL;
      cellOf[r] = -1;
    }
  }
  for (PetscInt r = 0; r < numPoints; r++) owner[r] = cellOf[r] >= 0 ? rank : nprocs;
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, owner, (PetscMPIInt)numPoints, MPI_INT, MPI_MIN, comm));
  for (PetscInt r = 0; r < numPoints; r++)
    if (owner[r] != rank) cellOf[r] = -1;

  PetscCall(PetscFree2(key, best));
  PetscCall(VecRestoreArrayRead(points, &coords));
  PetscCall(PetscSFDestroy(&sf));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Locates the mesh cell containing a given point (e.g., source or receiver position).
 *
 * @note Collective. A point not located on any process is an error.
 */
PetscErrorCode locatePoint(const DM dm, const PetscReal *position, PetscInt *pointInCell) {
  PetscFunctionBeginUser;
  Vec          point;
  PetscScalar *x;
  PetscMPIInt  owner, size;

  PetscCall(VecCreateSeq(PETSC_COMM_SELF, NUM_DIMENSIONS, &point));
  PetscCall(VecSetBlockSize(point, NUM_DIMENSIONS));
  PetscCall(VecGetArrayWrite(point, &x));
  for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) x[d] = position[d];
  PetscCall(VecRestoreArrayWrite(point, &x));
  PetscCall(locatePoints(dm, point, pointInCell, &owner));
  PetscCall(VecDestroy(&point));
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)dm), &size));
  PetscCheck(owner < size, PetscObjectComm((PetscObject)dm), PETSC_ERR_ARG_WRONG, "Point (%g, %g, %g) is outside the mesh.",
             (double)position[0], (double)position[1], (double)position[2]);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Extracts the coordinates of the vertices of a given cell.
 *
 * Fails unless the cell has NUM_VERTICES_PER_CELL vertices.
 */
PetscErrorCode extractCellCoordinates(const DM dm, const PetscInt cellId, Cell *cell) {
  PetscFunctionBeginUser;

  /* Variables declaration */
  PetscBool          isDg;
  PetscInt           numCoords;
  const PetscScalar *arrayCoords;
  PetscScalar       *cellCoordsScalar = NULL;

  PetscCall(DMPlexGetCellCoordinates(dm, cellId, &isDg, &numCoords, &arrayCoords, &cellCoordsScalar));

  PetscCheck(numCoords == NUM_VERTICES_PER_CELL * NUM_DIMENSIONS, PETSC_COMM_SELF, PETSC_ERR_SUP,
             "Exiting: unexpected number of cell coordinates.\n");

  for (PetscInt i = 0; i < numCoords; ++i) {
    cell->coordinates[i] = PetscRealPart(cellCoordsScalar[i]);
  }

  PetscCall(DMPlexRestoreCellCoordinates(dm, cellId, &isDg, &numCoords, &arrayCoords, &cellCoordsScalar));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Extracts the conductivity components of a given cell.
 *
 * Fails unless the cell has NUM_CONDUCTIVITY_COMPONENTS values.
 */
PetscErrorCode extractCellConductivity(DM dmConductivity, Vec conductivity, PetscInt cellId, Cell *cell) {
  PetscFunctionBeginUser;

  /* Variables declaration */
  PetscInt     numConductivityComponents;
  PetscScalar *conductivityValues = NULL;

  PetscCall(DMPlexVecGetClosure(dmConductivity, NULL, conductivity, cellId, &numConductivityComponents, &conductivityValues));

  PetscCheck(numConductivityComponents == NUM_CONDUCTIVITY_COMPONENTS, PETSC_COMM_SELF, PETSC_ERR_SUP,
             "Exiting: found conductivity components != 3.\n");

  for (PetscInt i = 0; i < NUM_CONDUCTIVITY_COMPONENTS; i++) {
    cell->conductivity[i] = PetscRealPart(conductivityValues[i]);
  }

  PetscCall(DMPlexVecRestoreClosure(dmConductivity, NULL, conductivity, cellId, &numConductivityComponents, &conductivityValues));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Extracts the material ID of a given cell.
 *
 * materialsId is the local material-id Vec of loadModelInputs (1 dof per cell).
 * Fails unless the cell has NUM_MATERIALS_ID_COMPONENTS values.
 */
PetscErrorCode extractCellMaterialId(DM dmMaterialsId, Vec materialsId, PetscInt cellId, Cell *cell) {
  PetscFunctionBeginUser;

  /* Variables declaration */
  PetscInt     numMaterialIdComponents;
  PetscScalar *materialIdValues = NULL;

  PetscCall(DMPlexVecGetClosure(dmMaterialsId, NULL, materialsId, cellId, &numMaterialIdComponents, &materialIdValues));

  PetscCheck(numMaterialIdComponents == NUM_MATERIALS_ID_COMPONENTS, PETSC_COMM_SELF, PETSC_ERR_SUP,
             "Exiting: found materials_id components != 1.\n");

  cell->materialId = (PetscInt)PetscRealPart(materialIdValues[0]);

  PetscCall(DMPlexVecRestoreClosure(dmMaterialsId, NULL, materialsId, cellId, &numMaterialIdComponents, &materialIdValues));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Compute the geometric centroid (vertex barycenter) of a tetrahedral cell.
 *
 * Writes the result into `cell->centroid` (NUM_DIMENSIONS reals).  The
 * input `cell->coordinates` must already be populated by
 * extractCellCoordinates.  Used by the inversion smoother to weight
 * neighbor graph edges by inverse cell-to-cell distance.
 */
PetscErrorCode computeCellCentroid(Cell *cell) {
  PetscFunctionBeginUser;

  /* Initialize centroid */
  for (PetscInt i = 0; i < NUM_DIMENSIONS; i++) {
    cell->centroid[i] = 0.0;
  }

  /* Compute centroid */
  for (PetscInt i = 0; i < NUM_VERTICES_PER_CELL; i++) {
    for (PetscInt j = 0; j < NUM_DIMENSIONS; j++) {
      cell->centroid[j] += cell->coordinates[i * NUM_DIMENSIONS + j];
    }
  }

  /* Average */
  for (PetscInt i = 0; i < NUM_DIMENSIONS; i++) {
    cell->centroid[i] /= NUM_VERTICES_PER_CELL;
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "Mesh" and "FEM space" sections of the run report.
 *
 * The global dof count is the size of a global vector of @p dm.
 */
PetscErrorCode logGridSummary(const DM dm, const Grid *grid, Vec receivers) {
  PetscFunctionBeginUser;

  /* Variables declaration */
  MPI_Comm comm = PetscObjectComm((PetscObject)dm);
  Vec      v;
  PetscInt numDofs;

  PetscCall(DMGetGlobalVector(dm, &v));
  PetscCall(VecGetSize(v, &numDofs));
  PetscCall(DMRestoreGlobalVector(dm, &v));

  PetscCall(logSection(comm, "Mesh"));
  PetscCall(logKvInt(comm, "Number of vertices", grid->numVerticesGlobal));
  PetscCall(logKvInt(comm, "Number of edges", grid->numEdgesGlobal));
  PetscCall(logKvInt(comm, "Number of faces", grid->numFacesGlobal));
  PetscCall(logKvInt(comm, "Number of cells", grid->numCellsGlobal));
  if (receivers) {
    PetscInt n;
    PetscCall(VecGetSize(receivers, &n));
    PetscCall(logKvInt(comm, "Number of receivers", n / 3));
  }

  PetscCall(logSection(comm, "FEM space"));
  PetscCall(logKvInt(comm, "Basis order", grid->fem.order));
  PetscCall(logKvf(comm, "Edge / face / int. dofs",
                   "%" PetscInt_FMT " / %" PetscInt_FMT " / %" PetscInt_FMT " (%" PetscInt_FMT " per cell)", grid->fem.numDofPerEdge,
                   grid->fem.numDofPerFace, grid->fem.numDofPerVolume, grid->fem.numDofInCell));
  PetscCall(logKvInt(comm, "Global dofs", numDofs));
  PetscCall(logKvStr(comm, "Boundary condition", grid->bc == PETGEM_BC_PEC ? "PEC (n x E = 0)" : "natural"));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Returns the local outer-boundary faces of the mesh.
 *
 * This function reads stratum 100 of the "Boundary" label created by
 * setupNedelecGrid and keeps the depth-2 points (faces).
 */
PetscErrorCode getBoundaryFaces(const DM dm, IS *faces) {
  PetscFunctionBeginUser;

  DMLabel         label;
  IS              stratum;
  const PetscInt *points = NULL;
  PetscInt       *faceList;
  PetscInt        numPoints = 0, numFaces = 0, faceStart, faceEnd;

  PetscCall(DMGetLabel(dm, "Boundary", &label));
  PetscCheck(label, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "getBoundaryFaces: no \"Boundary\" label (call setupNedelecGrid first)");

  PetscCall(DMPlexGetDepthStratum(dm, 2, &faceStart, &faceEnd));
  PetscCall(DMLabelGetStratumIS(label, 100, &stratum));
  if (stratum) {
    PetscCall(ISGetLocalSize(stratum, &numPoints));
    PetscCall(ISGetIndices(stratum, &points));
  }

  PetscCall(PetscMalloc1(numPoints, &faceList));
  for (PetscInt i = 0; i < numPoints; i++) {
    if (points[i] >= faceStart && points[i] < faceEnd) faceList[numFaces++] = points[i];
  }

  if (stratum) {
    PetscCall(ISRestoreIndices(stratum, &points));
    PetscCall(ISDestroy(&stratum));
  }

  PetscCall(ISCreateGeneral(PETSC_COMM_SELF, numFaces, faceList, PETSC_OWN_POINTER, faces));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Computes the geometry of an outer-boundary face.
 *
 * This function returns the face's support cell, its vertex coordinates, its
 * area and its unit normal oriented away from the support cell centroid.
 */
PetscErrorCode computeBoundaryFaceGeometry(const DM dm, const PetscInt face, PetscInt *cell,
                                           PetscReal vertices[NUM_VERTICES_PER_FACE][NUM_DIMENSIONS], PetscReal normal[NUM_DIMENSIONS],
                                           PetscReal *area) {
  PetscFunctionBeginUser;

  const PetscInt    *support;
  PetscInt           supportSize, numCoords;
  PetscBool          isDg;
  const PetscScalar *arrayCoords;
  PetscScalar       *coords = NULL;
  Cell               owner;
  PetscReal          e1[NUM_DIMENSIONS], e2[NUM_DIMENSIONS], outward[NUM_DIMENSIONS];
  PetscReal          length, orientation = 0.0;

  PetscCall(DMPlexGetSupportSize(dm, face, &supportSize));
  PetscCheck(supportSize == 1, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG,
             "computeBoundaryFaceGeometry: face %" PetscInt_FMT " has %" PetscInt_FMT " support cells, expected 1", face, supportSize);
  PetscCall(DMPlexGetSupport(dm, face, &support));
  *cell = support[0];

  /* Face vertex coordinates */
  PetscCall(DMPlexGetCellCoordinates(dm, face, &isDg, &numCoords, &arrayCoords, &coords));
  PetscCheck(numCoords == NUM_VERTICES_PER_FACE * NUM_DIMENSIONS, PETSC_COMM_SELF, PETSC_ERR_SUP,
             "computeBoundaryFaceGeometry: unexpected number of face coordinates (%" PetscInt_FMT ")", numCoords);
  for (PetscInt v = 0; v < NUM_VERTICES_PER_FACE; v++) {
    for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) {
      vertices[v][d] = PetscRealPart(coords[v * NUM_DIMENSIONS + d]);
    }
  }
  PetscCall(DMPlexRestoreCellCoordinates(dm, face, &isDg, &numCoords, &arrayCoords, &coords));

  /* Support cell centroid */
  PetscCall(extractCellCoordinates(dm, *cell, &owner));
  PetscCall(computeCellCentroid(&owner));

  /* Normal (v1 - v0) x (v2 - v0), oriented away from the cell centroid */
  for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) {
    e1[d]      = vertices[1][d] - vertices[0][d];
    e2[d]      = vertices[2][d] - vertices[0][d];
    outward[d] = (vertices[0][d] + vertices[1][d] + vertices[2][d]) / 3.0 - owner.centroid[d];
  }
  normal[0] = e1[1] * e2[2] - e1[2] * e2[1];
  normal[1] = e1[2] * e2[0] - e1[0] * e2[2];
  normal[2] = e1[0] * e2[1] - e1[1] * e2[0];

  length = PetscSqrtReal(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
  PetscCheck(length > 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "computeBoundaryFaceGeometry: face %" PetscInt_FMT " is degenerate", face);
  *area = 0.5 * length;

  for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) orientation += normal[d] * outward[d];
  if (orientation < 0.0) length = -length;
  for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) normal[d] /= length;

  PetscFunctionReturn(PETSC_SUCCESS);
}
