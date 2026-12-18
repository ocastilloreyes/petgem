/*
 * Filename: inversion_smoother.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-05-20
 *
 * Description:
 * Cell-graph smoother, fixed-cell mask and model transform for the
 * inverse kernels.
 */

/* PETSc libraries */
#include <petsc.h>
#include <petscdmplex.h>

/* PETGEM functions */
#include "constants.h"
#include "fem.h"
#include "grid.h"
#include "inversion.h"
#include "inversion_internal.h"
#include "trace.h"

/**
 * @brief Appends a value to a growable array.
 *
 * @param[in,out] a    Array; reallocated when full.
 * @param[in,out] n    Number of entries.
 * @param[in,out] cap  Capacity.
 * @param[in]     v    Value.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode appendInt(PetscInt **a, PetscInt *n, PetscInt *cap, PetscInt v) {
  PetscFunctionBeginUser;
  if (*n == *cap) {
    *cap = PetscMax(2 * *cap, 64);
    PetscCall(PetscRealloc((size_t)*cap * sizeof(PetscInt), a));
  }
  (*a)[(*n)++] = v;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Cells in [cStart, cEnd), other than a given cell, that share a vertex
 *        with it.
 *
 * First-seen order, without duplicates.
 *
 * @param[in]     dm      DMPlex mesh.
 * @param[in]     cell    Cell.
 * @param[in]     cStart  First cell.
 * @param[in]     cEnd    End of the cell range (exclusive).
 * @param[in,out] nb      Neighbor array (appendInt).
 * @param[out]    n       Number of neighbors.
 * @param[in,out] cap     Capacity of nb.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode vertexNeighbors(DM dm, PetscInt cell, PetscInt cStart, PetscInt cEnd, PetscInt **nb, PetscInt *n, PetscInt *cap) {
  PetscFunctionBeginUser;
  PetscInt closureSize = 0, *closure = NULL;

  *n = 0;
  PetscCall(DMPlexGetTransitiveClosure(dm, cell, PETSC_TRUE, &closureSize, &closure));
  for (PetscInt ci = 0; ci < closureSize * 2; ci += 2) {
    PetscInt depth, starSize = 0, *star = NULL;
    PetscCall(DMPlexGetPointDepth(dm, closure[ci], &depth));
    if (depth != 0) continue;
    PetscCall(DMPlexGetTransitiveClosure(dm, closure[ci], PETSC_FALSE, &starSize, &star));
    for (PetscInt s = 0; s < starSize * 2; s += 2) {
      const PetscInt c    = star[s];
      PetscBool      seen = PETSC_FALSE;
      if (c == cell || c < cStart || c >= cEnd) continue;
      for (PetscInt k = 0; k < *n && !seen; k++) seen = (PetscBool)((*nb)[k] == c - cStart);
      if (!seen) PetscCall(appendInt(nb, n, cap, c - cStart));
    }
    PetscCall(DMPlexRestoreTransitiveClosure(dm, closure[ci], PETSC_FALSE, &starSize, &star));
  }
  PetscCall(DMPlexRestoreTransitiveClosure(dm, cell, PETSC_TRUE, &closureSize, &closure));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief CSR graph of vertex neighbors with normalized 1/dist weights.
 *
 * Rows are the first numLocalCells cells of [cStart, cEnd) in dm. A row
 * without neighbors references only itself.
 *
 * @param[in]     dm      DMPlex mesh.
 * @param[in]     cStart  First cell.
 * @param[in]     cEnd    End of the cell range (exclusive).
 * @param[in,out] graph   Neighbor graph; numLocalCells is set by the caller.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode buildCsr(DM dm, PetscInt cStart, PetscInt cEnd, NeighborGraph *graph) {
  PetscFunctionBeginUser;
  const PetscInt numCells = cEnd - cStart;
  PetscReal     *centroid;
  PetscInt      *nb = NULL, n, nbCap = 0, *list = NULL, listLen = 0, listCap = 0;

  PetscCall(PetscMalloc1(numCells * NUM_DIMENSIONS, &centroid));
  for (PetscInt c = cStart; c < cEnd; c++) {
    Cell cell;
    PetscCall(extractCellCoordinates(dm, c, &cell));
    PetscCall(computeCellCentroid(&cell));
    for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) centroid[(c - cStart) * NUM_DIMENSIONS + d] = cell.centroid[d];
  }

  PetscCall(PetscMalloc1(graph->numLocalCells + 1, &graph->neighborStart));
  graph->neighborStart[0] = 0;
  for (PetscInt i = 0; i < graph->numLocalCells; i++) {
    n = 0;
    if (!graph->isFixed[i]) PetscCall(vertexNeighbors(dm, cStart + i, cStart, cEnd, &nb, &n, &nbCap));
    if (n == 0) PetscCall(appendInt(&list, &listLen, &listCap, i));
    for (PetscInt j = 0; j < n; j++) PetscCall(appendInt(&list, &listLen, &listCap, nb[j]));
    graph->neighborStart[i + 1] = listLen;
  }
  graph->neighborList = list;

  PetscCall(PetscMalloc1(listLen, &graph->neighborWeights));
  PetscCall(PetscMalloc1(graph->numLocalCells, &graph->rowWeightSum));
  for (PetscInt i = 0; i < graph->numLocalCells; i++) {
    const PetscInt   start = graph->neighborStart[i], end = graph->neighborStart[i + 1];
    const PetscReal *ci   = &centroid[i * NUM_DIMENSIONS];
    PetscReal        wsum = 0.0;

    graph->rowWeightSum[i] = 1.0;
    if (end - start == 1 && list[start] == i) {
      graph->neighborWeights[start] = 1.0;
      continue;
    }
    for (PetscInt j = start; j < end; j++) {
      const PetscReal *cj = &centroid[list[j] * NUM_DIMENSIONS];
      const PetscReal  d =
          PetscSqrtReal((cj[0] - ci[0]) * (cj[0] - ci[0]) + (cj[1] - ci[1]) * (cj[1] - ci[1]) + (cj[2] - ci[2]) * (cj[2] - ci[2]));
      graph->neighborWeights[j] = (d > 0.0) ? 1.0 / d : 0.0;
      wsum += graph->neighborWeights[j];
    }
    if (wsum > 0.0) {
      for (PetscInt j = start; j < end; j++) graph->neighborWeights[j] /= wsum;
      graph->rowWeightSum[i] = wsum;
    }
  }

  PetscCall(PetscFree(nb));
  PetscCall(PetscFree(centroid));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Copy of dm with one layer of overlap under vertex adjacency.
 *
 * @param[in]  dm      DMPlex mesh.
 * @param[out] dmOver  Overlapping DM, or NULL when dm is not distributed.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode createVertexOverlapDm(DM dm, DM *dmOver) {
  PetscFunctionBeginUser;
  PetscBool useCone, useClosure;
  PetscSF   sf;

  /* Smoothing neighbors share a vertex: distribute the overlap with closure adjacency, then restore dm */
  PetscCall(DMGetBasicAdjacency(dm, &useCone, &useClosure));
  PetscCall(DMSetBasicAdjacency(dm, PETSC_FALSE, PETSC_TRUE));
  PetscCall(DMPlexDistributeOverlap(dm, 1, &sf, dmOver));
  PetscCall(PetscSFDestroy(&sf));
  PetscCall(DMSetBasicAdjacency(dm, useCone, useClosure));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief One Jacobi sweep over the non-fixed owned cells.
 *
 * out[i] = sum_j w_ij in[j].
 *
 * @param[in]  graph  Neighbor graph of the owned cells.
 * @param[in]  in     Input values.
 * @param[out] out    Output values.
 */
static void jacobiSweep(const NeighborGraph *graph, const PetscScalar *in, PetscScalar *out) {
  for (PetscInt i = 0; i < graph->numLocalCells; i++) {
    PetscScalar v;
    if (graph->isFixed[i]) continue;
    v = 0.0;
    for (PetscInt j = graph->neighborStart[i]; j < graph->neighborStart[i + 1]; j++) {
      v += graph->neighborWeights[j] * in[graph->neighborList[j]];
    }
    out[i] = v;
  }
}

/**
 * @brief Copies the owned cells between a one-dof-per-cell Vec and the overlap
 *        work Vec.
 *
 * @param[in]  graph  Neighbor graph of the owned cells.
 * @param[in]  from   Source Vec.
 * @param[out] to     Destination Vec.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode copyOwned(const NeighborGraph *graph, Vec from, Vec to) {
  PetscFunctionBeginUser;
  const PetscScalar *src;
  PetscScalar       *dst;
  PetscCall(VecGetArrayRead(from, &src));
  PetscCall(VecGetArray(to, &dst));
  PetscCall(PetscArraycpy(dst, src, graph->numLocalCells));
  PetscCall(VecRestoreArray(to, &dst));
  PetscCall(VecRestoreArrayRead(from, &src));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Clones the topology of @p dm with @p numComponents dofs per cell.
 */
PetscErrorCode createCellDm(DM dm, PetscInt numComponents, DM *cellDm) {
  PetscFunctionBeginUser;
  MPI_Comm     comm = PetscObjectComm((PetscObject)dm);
  PetscFV      fvm;
  PetscSection sec;
  PetscInt     pStart, pEnd, cStart, cEnd;

  PetscCall(DMClone(dm, cellDm));
  PetscCall(PetscFVCreate(comm, &fvm));
  PetscCall(PetscFVSetNumComponents(fvm, numComponents));
  PetscCall(PetscObjectSetName((PetscObject)fvm, "scalar"));
  PetscCall(DMAddField(*cellDm, NULL, (PetscObject)fvm));
  PetscCall(PetscFVDestroy(&fvm));

  PetscCall(DMPlexGetChart(dm, &pStart, &pEnd));
  PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
  PetscCall(PetscSectionCreate(comm, &sec));
  PetscCall(PetscSectionSetNumFields(sec, 1));
  PetscCall(PetscSectionSetFieldComponents(sec, 0, numComponents));
  PetscCall(PetscSectionSetChart(sec, pStart, pEnd));
  for (PetscInt c = cStart; c < cEnd; c++) {
    PetscCall(PetscSectionSetDof(sec, c, numComponents));
    PetscCall(PetscSectionSetFieldDof(sec, c, 0, numComponents));
  }
  PetscCall(PetscSectionSetUp(sec));
  PetscCall(DMSetLocalSection(*cellDm, sec));
  PetscCall(PetscSectionDestroy(&sec));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Clones the topology of @p dm with one scalar dof per cell.
 */
PetscErrorCode createCellScalarDm(DM dm, DM *cellDm) {
  PetscFunctionBeginUser;
  PetscCall(createCellDm(dm, 1, cellDm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Builds the CSR neighbor smoothing graph from DMPlex topology.
 *
 * Fixed cells (materialId in imParams->fixedMaterials, or flagged in
 * fixedCells) keep only a self-reference. Other cells link to every cell
 * sharing a vertex with weights 1/dist(centroids), normalized. On more than
 * one rank the graph is built on an overlap=1 DM, so cross-rank neighbors are
 * included and the smoothed result does not depend on the partition.
 */
PetscErrorCode buildNeighborSmoothingGraph(const DM dm, const Grid *grid, const ImParams *imParams, Vec materialsId,
                                           const PetscBool fixedCells[], NeighborGraph *graph) {
  PetscFunctionBeginUser;
  PetscMPIInt size;
  DM          dmMaterialsId, dmOver = NULL;

  PetscCall(PetscMemzero(graph, sizeof(*graph)));
  graph->numLocalCells = grid->cellEnd - grid->cellStart;
  PetscCall(PetscCalloc1(graph->numLocalCells, &graph->isFixed));
  PetscCall(VecGetDM(materialsId, &dmMaterialsId));
  for (PetscInt i = 0; i < graph->numLocalCells; i++) {
    Cell cell;
    PetscCall(extractCellMaterialId(dmMaterialsId, materialsId, grid->cellStart + i, &cell));
    for (PetscInt j = 0; j < imParams->numFixedMaterials; j++) {
      if (cell.materialId == imParams->fixedMaterials[j]) graph->isFixed[i] = PETSC_TRUE;
    }
    if (fixedCells && fixedCells[i]) graph->isFixed[i] = PETSC_TRUE;
  }

  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)dm), &size));
  if (size > 1) PetscCall(createVertexOverlapDm(dm, &dmOver));
  if (dmOver) {
    PetscInt cStart, cEnd;
    PetscCall(createCellScalarDm(dmOver, &graph->dmOverlap));
    PetscCall(DMDestroy(&dmOver));
    PetscCall(DMCreateLocalVector(graph->dmOverlap, &graph->overlapLocal));
    PetscCall(DMCreateGlobalVector(graph->dmOverlap, &graph->overlapGlobal));
    /* Owned cells come first in the overlap DM */
    PetscCall(DMPlexGetHeightStratum(graph->dmOverlap, 0, &cStart, &cEnd));
    PetscCall(buildCsr(graph->dmOverlap, cStart, cEnd, graph));
  } else {
    PetscCall(buildCsr(dm, grid->cellStart, grid->cellEnd, graph));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Applies two Jacobi smoothing sweeps to a 1-dof/cell local
 *        vector.
 *
 * @param[in]     graph  Neighbor smoothing graph.
 * @param[in,out] v      Local vector of one value per cell.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode smoothScalar(const NeighborGraph *graph, Vec v) {
  PetscFunctionBeginUser;
  Vec          work = graph->dmOverlap ? graph->overlapLocal : v;
  PetscScalar *arr, *snap;
  PetscInt     n;

  PetscCall(VecGetLocalSize(work, &n));
  PetscCall(PetscMalloc1(n, &snap));
  if (graph->dmOverlap) PetscCall(copyOwned(graph, v, work));
  for (PetscInt sweep = 0; sweep < 2; sweep++) {
    if (graph->dmOverlap) {
      PetscCall(DMLocalToGlobal(graph->dmOverlap, work, INSERT_VALUES, graph->overlapGlobal));
      PetscCall(DMGlobalToLocal(graph->dmOverlap, graph->overlapGlobal, INSERT_VALUES, work));
    }
    PetscCall(VecGetArray(work, &arr));
    PetscCall(PetscArraycpy(snap, arr, n));
    jacobiSweep(graph, snap, arr);
    PetscCall(VecRestoreArray(work, &arr));
  }
  if (graph->dmOverlap) PetscCall(copyOwned(graph, work, v));
  PetscCall(PetscFree(snap));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Values per cell of a per-cell local vector.
 *
 * @param[in]  graph  Neighbor smoothing graph.
 * @param[in]  v      Per-cell local vector.
 * @param[out] bs     Values per cell.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode valuesPerCell(const NeighborGraph *graph, Vec v, PetscInt *bs) {
  PetscFunctionBeginUser;
  PetscInt n;

  PetscCall(VecGetLocalSize(v, &n));
  *bs = (graph->numLocalCells > 0) ? n / graph->numLocalCells : 1;
  PetscCheck(*bs >= 1 && *bs * graph->numLocalCells == n, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ,
             "Per-cell vector of %" PetscInt_FMT " values for %" PetscInt_FMT " cells", n, graph->numLocalCells);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Applies two Jacobi smoothing sweeps to every component of a
 *        per-cell local vector.
 */
PetscErrorCode applyGraphSmoothing(const NeighborGraph *graph, Vec v) {
  PetscFunctionBeginUser;
  PetscInt     bs;
  Vec          comp;
  PetscScalar *arr, *c;

  PetscCall(valuesPerCell(graph, v, &bs));
  if (bs == 1) {
    PetscCall(smoothScalar(graph, v));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(VecCreateSeq(PETSC_COMM_SELF, graph->numLocalCells, &comp));
  for (PetscInt k = 0; k < bs; k++) {
    PetscCall(VecGetArray(v, &arr));
    PetscCall(VecGetArray(comp, &c));
    for (PetscInt i = 0; i < graph->numLocalCells; i++) c[i] = arr[bs * i + k];
    PetscCall(VecRestoreArray(comp, &c));
    PetscCall(smoothScalar(graph, comp));
    PetscCall(VecGetArray(comp, &c));
    for (PetscInt i = 0; i < graph->numLocalCells; i++) arr[bs * i + k] = c[i];
    PetscCall(VecRestoreArray(comp, &c));
    PetscCall(VecRestoreArray(v, &arr));
  }
  PetscCall(VecDestroy(&comp));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Applies the transpose of applyGraphSmoothing to a per-cell local
 *        vector.
 */
PetscErrorCode applyGraphSmoothingTranspose(const NeighborGraph *graph, Vec v) {
  PetscFunctionBeginUser;
  PetscScalar *arr;
  PetscInt     bs;

  PetscCall(valuesPerCell(graph, v, &bs));
  PetscCall(VecGetArray(v, &arr));
  for (PetscInt i = 0; i < graph->numLocalCells; i++)
    for (PetscInt k = 0; k < bs; k++) arr[bs * i + k] /= graph->rowWeightSum[i];
  PetscCall(VecRestoreArray(v, &arr));
  PetscCall(applyGraphSmoothing(graph, v));
  PetscCall(VecGetArray(v, &arr));
  for (PetscInt i = 0; i < graph->numLocalCells; i++)
    for (PetscInt k = 0; k < bs; k++) arr[bs * i + k] *= graph->rowWeightSum[i];
  PetscCall(VecRestoreArray(v, &arr));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Matrix of applyGraphSmoothing on one value per cell: S^2, with S one sweep.
 */
PetscErrorCode createSmoothingMatrix(MPI_Comm comm, const NeighborGraph *graph, Mat *S2) {
  PetscFunctionBeginUser;
  const PetscInt n     = graph->numLocalCells;
  PetscSection   gsec  = NULL;
  PetscInt       start = 0, cStart = 0, *nnz;
  Mat            S;

  if (graph->dmOverlap) {
    PetscCall(DMGetGlobalSection(graph->dmOverlap, &gsec));
    PetscCall(DMPlexGetHeightStratum(graph->dmOverlap, 0, &cStart, NULL));
  }
  PetscCallMPI(MPI_Exscan(&n, &start, 1, MPIU_INT, MPI_SUM, comm));
  {
    PetscMPIInt rank;
    PetscCallMPI(MPI_Comm_rank(comm, &rank));
    if (rank == 0) start = 0;
  }

  PetscCall(PetscMalloc1(n, &nnz));
  for (PetscInt i = 0; i < n; i++) nnz[i] = graph->isFixed[i] ? 1 : graph->neighborStart[i + 1] - graph->neighborStart[i];
  PetscCall(MatCreateAIJ(comm, n, n, PETSC_DETERMINE, PETSC_DETERMINE, 0, nnz, 0, nnz, &S));
  PetscCall(PetscFree(nnz));
  for (PetscInt i = 0; i < n; i++) {
    const PetscInt row = start + i;
    if (graph->isFixed[i]) {
      PetscCall(MatSetValue(S, row, row, 1.0, ADD_VALUES));
      continue;
    }
    for (PetscInt j = graph->neighborStart[i]; j < graph->neighborStart[i + 1]; j++) {
      const PetscInt k = graph->neighborList[j];
      PetscInt       col;
      if (gsec) {
        PetscCall(PetscSectionGetOffset(gsec, cStart + k, &col));
        if (col < 0) col = -(col + 1);
      } else {
        col = start + k;
      }
      PetscCall(MatSetValue(S, row, col, graph->neighborWeights[j], ADD_VALUES));
    }
  }
  PetscCall(MatAssemblyBegin(S, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(S, MAT_FINAL_ASSEMBLY));
  PetscCall(MatMatMult(S, S, MAT_INITIAL_MATRIX, PETSC_DETERMINE, S2));
  PetscCall(MatDestroy(&S));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Builds a 0/1 mask vector that freezes fixed cells.
 *
 * mask = 0 on every value of the fixed cells and 1 elsewhere, on dmInversion.
 */
PetscErrorCode buildNotFixedMask(const NeighborGraph *graph, DM dmInversion, const Grid *grid, Vec *maskGlobal, Vec *maskLocal) {
  PetscFunctionBeginUser;
  PetscSection sec;
  PetscScalar *arr;
  PetscInt     nc;

  PetscCall(DMCreateLocalVector(dmInversion, maskLocal));
  PetscCall(VecSet(*maskLocal, 1.0));
  PetscCall(DMGetLocalSection(dmInversion, &sec));
  PetscCall(PetscSectionGetFieldComponents(sec, 0, &nc));
  PetscCall(VecGetArray(*maskLocal, &arr));
  for (PetscInt i = 0; i < graph->numLocalCells; i++) {
    PetscInt off;
    if (!graph->isFixed[i]) continue;
    PetscCall(PetscSectionGetOffset(sec, grid->cellStart + i, &off));
    for (PetscInt k = 0; k < nc; k++) arr[off + k] = 0.0;
  }
  PetscCall(VecRestoreArray(*maskLocal, &arr));

  PetscCall(DMCreateGlobalVector(dmInversion, maskGlobal));
  PetscCall(VecSet(*maskGlobal, 0.0));
  PetscCall(DMLocalToGlobal(dmInversion, *maskLocal, INSERT_VALUES, *maskGlobal));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Recovers conductivity sigma = 1 / exp(smooth(X) + X0).
 *
 * One value per cell: sigma_x = sigma_y = sigma_z. Two: sigma_x = sigma_y from
 * the first and sigma_z from the second. X and X0 are global Vecs on
 * dmInversion; sigmaModel is the local 3-dof/cell conductivity Vec. X itself
 * is not modified.
 */
PetscErrorCode applyLogToSigma(DM dmInversion, DM dmConductivity, const Vec X, const Vec X0, Vec sigmaModel, const Grid *grid,
                               const NeighborGraph *graph) {
  PetscFunctionBeginUser;
  traceBeginOperation(TRACE_OP_MODEL_UPDATE);
  PetscSection       sec, secInv;
  Vec                xLocal, x0Local;
  const PetscScalar *x, *x0;
  PetscScalar       *s;
  PetscInt           nc;

  PetscCall(DMGetLocalVector(dmInversion, &xLocal));
  PetscCall(DMGetLocalVector(dmInversion, &x0Local));
  PetscCall(DMGlobalToLocal(dmInversion, X, INSERT_VALUES, xLocal));
  PetscCall(DMGlobalToLocal(dmInversion, X0, INSERT_VALUES, x0Local));
  PetscCall(applyGraphSmoothing(graph, xLocal));

  PetscCall(DMGetLocalSection(dmConductivity, &sec));
  PetscCall(DMGetLocalSection(dmInversion, &secInv));
  PetscCall(PetscSectionGetFieldComponents(secInv, 0, &nc));
  PetscCall(VecGetArrayRead(xLocal, &x));
  PetscCall(VecGetArrayRead(x0Local, &x0));
  PetscCall(VecGetArray(sigmaModel, &s));
  for (PetscInt i = grid->cellStart; i < grid->cellEnd; i++) {
    const PetscInt li = nc * (i - grid->cellStart);
    PetscInt       off;
    PetscCall(PetscSectionGetOffset(sec, i, &off));
    if (nc == 1) {
      const PetscScalar sigma = 1.0 / PetscExpScalar(PetscRealPart(x[li] + x0[li]));
      for (PetscInt comp = 0; comp < NUM_CONDUCTIVITY_COMPONENTS; comp++) s[off + comp] = sigma;
    } else {
      s[off] = s[off + 1] = 1.0 / PetscExpScalar(PetscRealPart(x[li] + x0[li]));
      s[off + 2]          = 1.0 / PetscExpScalar(PetscRealPart(x[li + 1] + x0[li + 1]));
    }
  }
  PetscCall(VecRestoreArray(sigmaModel, &s));
  PetscCall(VecRestoreArrayRead(x0Local, &x0));
  PetscCall(VecRestoreArrayRead(xLocal, &x));
  PetscCall(DMRestoreLocalVector(dmInversion, &xLocal));
  PetscCall(DMRestoreLocalVector(dmInversion, &x0Local));
  traceEndOperation();
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Frees the NeighborGraph memory.
 */
PetscErrorCode destroyNeighborGraph(NeighborGraph *graph) {
  PetscFunctionBeginUser;
  PetscCall(PetscFree(graph->isFixed));
  PetscCall(PetscFree(graph->neighborStart));
  PetscCall(PetscFree(graph->neighborList));
  PetscCall(PetscFree(graph->neighborWeights));
  PetscCall(PetscFree(graph->rowWeightSum));
  PetscCall(VecDestroy(&graph->overlapLocal));
  PetscCall(VecDestroy(&graph->overlapGlobal));
  PetscCall(DMDestroy(&graph->dmOverlap));
  PetscFunctionReturn(PETSC_SUCCESS);
}
