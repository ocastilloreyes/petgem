/*
 * Filename: csem_source.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-11-28
 *
 * Description:
 * CSEM source records: moments, wire segments, their location in the mesh
 * and the right-hand side of electric dipoles, magnetic dipoles and wires.
 */

/* PETSc libraries */
#include <petsc.h>
#include <petscdmplex.h>
#include <petscdt.h>

/* PETGEM functions */
#include "assembly.h"
#include "constants.h"
#include "csem.h"
#include "fem.h"
#include "grid.h"
#include "trace.h"

/** @brief Barycentric tolerance of a segment parallel to a face plane of a cell. */
#define CSEM_WIRE_BARY_TOL 1.0e-10
/** @brief Change of a barycentric coordinate along a segment below which the segment is parallel to the face. */
#define CSEM_WIRE_SLOPE_TOL 1.0e-8
/** @brief Merge tolerance of the breakpoints along a segment, as a fraction of its length. */
#define CSEM_WIRE_PARAM_TOL 1.0e-12
/** @brief Relative padding of the cell bounding boxes. */
#define CSEM_WIRE_BOX_TOL 1.0e-8

/** @brief Cell contributions to the columns of the right-hand side matrix. */
typedef struct {
  PetscInt     nE;     /**< Values per contribution (dofs per cell). */
  PetscInt     num;    /**< Number of contributions. */
  PetscInt     cap;    /**< Allocated contributions. */
  PetscInt    *column; /**< Column of each contribution. */
  PetscInt    *cell;   /**< Local cell of each contribution. */
  PetscScalar *values; /**< nE values per contribution, in closure order. */
} RhsContributions;

/**
 * @brief Appends one cell contribution.
 *
 * @param[in,out] rc      Contributions.
 * @param[in]     column  Column of B.
 * @param[in]     cell    Local cell.
 * @param[in]     values  rc->nE values in closure order.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode appendContribution(RhsContributions *rc, PetscInt column, PetscInt cell, const PetscScalar values[]) {
  PetscFunctionBeginUser;
  if (rc->num == rc->cap) {
    const PetscInt cap = PetscMax(16, 2 * rc->cap);
    PetscInt      *col, *cel;
    PetscScalar   *val;
    PetscCall(PetscMalloc3(cap, &col, cap, &cel, cap * rc->nE, &val));
    if (rc->num) {
      PetscCall(PetscArraycpy(col, rc->column, rc->num));
      PetscCall(PetscArraycpy(cel, rc->cell, rc->num));
      PetscCall(PetscArraycpy(val, rc->values, rc->num * rc->nE));
    }
    PetscCall(PetscFree3(rc->column, rc->cell, rc->values));
    rc->column = col;
    rc->cell   = cel;
    rc->values = val;
    rc->cap    = cap;
  }
  rc->column[rc->num] = column;
  rc->cell[rc->num]   = cell;
  PetscCall(PetscArraycpy(&rc->values[rc->num * rc->nE], values, rc->nE));
  rc->num++;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Clips a segment to a tetrahedron.
 *
 * The segment is P(s) = start + s (end - start), s in [0, 1]. A barycentric
 * coordinate that changes by more than CSEM_WIRE_SLOPE_TOL along the segment
 * bounds s where it vanishes; otherwise the segment is parallel to that face
 * and lies in the cell only if the coordinate is >= -CSEM_WIRE_BARY_TOL.
 *
 * @param[in]  coordinates  Cell vertex coordinates (4 vertices x 3 dims).
 * @param[in]  start        Segment start.
 * @param[in]  end          Segment end.
 * @param[out] s0           First parameter inside the cell.
 * @param[out] s1           Last parameter inside the cell; s1 < s0 when the segment misses the cell.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode clipSegmentToCell(const PetscReal coordinates[NUM_VERTICES_PER_CELL * NUM_DIMENSIONS],
                                        const PetscReal start[NUM_DIMENSIONS], const PetscReal end[NUM_DIMENSIONS], PetscReal *s0,
                                        PetscReal *s1) {
  PetscFunctionBeginUser;
  PetscReal ra[NUM_DIMENSIONS], rb[NUM_DIMENSIONS], la[4], lb[4];

  PetscCall(tetrahedronXyzToReference(coordinates, start, ra));
  PetscCall(tetrahedronXyzToReference(coordinates, end, rb));
  la[0] = 1.0 - ra[0] - ra[1] - ra[2];
  lb[0] = 1.0 - rb[0] - rb[1] - rb[2];
  for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) {
    la[d + 1] = ra[d];
    lb[d + 1] = rb[d];
  }
  *s0 = 0.0;
  *s1 = 1.0;
  for (PetscInt i = 0; i < 4; i++) {
    const PetscReal slope = lb[i] - la[i];
    if (PetscAbsReal(slope) < CSEM_WIRE_SLOPE_TOL) {
      if (PetscMin(la[i], lb[i]) < -CSEM_WIRE_BARY_TOL) {
        *s0 = 1.0;
        *s1 = 0.0;
        break;
      }
      continue;
    }
    const PetscReal s = -la[i] / slope;
    if (slope > 0.0)
      *s0 = PetscMax(*s0, s);
    else
      *s1 = PetscMin(*s1, s);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Tests whether a segment crosses an axis-aligned box (slab test).
 *
 * @param[in] box    Box bounds (lo x, lo y, lo z, hi x, hi y, hi z).
 * @param[in] start  Segment start.
 * @param[in] end    Segment end.
 *
 * @return PetscBool PETSC_TRUE if the segment crosses the box.
 */
static PetscBool segmentCrossesBox(const PetscReal box[2 * NUM_DIMENSIONS], const PetscReal start[NUM_DIMENSIONS],
                                   const PetscReal end[NUM_DIMENSIONS]) {
  PetscReal lo = 0.0, hi = 1.0;
  for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) {
    const PetscReal delta = end[d] - start[d];
    if (delta == 0.0) {
      if (start[d] < box[d] || start[d] > box[NUM_DIMENSIONS + d]) return PETSC_FALSE;
      continue;
    }
    PetscReal t0 = (box[d] - start[d]) / delta, t1 = (box[NUM_DIMENSIONS + d] - start[d]) / delta;
    if (t0 > t1) {
      const PetscReal t = t0;
      t0                = t1;
      t1                = t;
    }
    lo = PetscMax(lo, t0);
    hi = PetscMin(hi, t1);
    if (lo > hi) return PETSC_FALSE;
  }
  return PETSC_TRUE;
}

/**
 * @brief Padded bounding boxes of the local cells.
 *
 * @param[in]  dm     DMPlex mesh.
 * @param[in]  grid   Grid (local cell range).
 * @param[in]  cells  Flag per local cell, or NULL for every cell; unflagged cells get an empty box.
 * @param[out] boxes  2 x NUM_DIMENSIONS bounds per local cell; free with PetscFree().
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode computeCellBoxes(const DM dm, const Grid *grid, const PetscBool cells[], PetscReal **boxes) {
  PetscFunctionBeginUser;
  const PetscInt numCells = grid->cellEnd - grid->cellStart;

  PetscCall(PetscMalloc1(2 * NUM_DIMENSIONS * numCells, boxes));
  for (PetscInt c = 0; c < numCells; c++) {
    PetscReal *box = &(*boxes)[2 * NUM_DIMENSIONS * c];
    Cell       cell;

    if (cells && !cells[c]) {
      for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) {
        box[d]                  = PETSC_MAX_REAL;
        box[NUM_DIMENSIONS + d] = -PETSC_MAX_REAL;
      }
      continue;
    }
    PetscCall(extractCellCoordinates(dm, grid->cellStart + c, &cell));
    for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) {
      PetscReal lo = cell.coordinates[d], hi = cell.coordinates[d], pad;
      for (PetscInt v = 1; v < NUM_VERTICES_PER_CELL; v++) {
        lo = PetscMin(lo, cell.coordinates[NUM_DIMENSIONS * v + d]);
        hi = PetscMax(hi, cell.coordinates[NUM_DIMENSIONS * v + d]);
      }
      pad                     = CSEM_WIRE_BOX_TOL * (hi - lo) + PETSC_SMALL * PetscMax(PetscAbsReal(lo), PetscAbsReal(hi));
      box[d]                  = lo - pad;
      box[NUM_DIMENSIONS + d] = hi + pad;
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Pieces of a segment inside the local cells.
 *
 * @param[in]  dm         DMPlex mesh.
 * @param[in]  grid       Grid (local cell range).
 * @param[in]  boxes      Cell boxes from computeCellBoxes().
 * @param[in]  start      Segment start.
 * @param[in]  end        Segment end.
 * @param[out] numPieces  Number of local cells crossed over a positive length.
 * @param[out] cells      Local cell of each piece (cell - cellStart); free with PetscFree().
 * @param[out] params     Parameters [s0, s1] of each piece; free with PetscFree().
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode findWirePieces(const DM dm, const Grid *grid, const PetscReal boxes[], const PetscReal start[NUM_DIMENSIONS],
                                     const PetscReal end[NUM_DIMENSIONS], PetscInt *numPieces, PetscInt **cells, PetscReal **params) {
  PetscFunctionBeginUser;
  const PetscInt numCells = grid->cellEnd - grid->cellStart;
  PetscInt       cap = 8, n = 0;

  PetscCall(PetscMalloc2(cap, cells, 2 * cap, params));
  for (PetscInt c = 0; c < numCells; c++) {
    Cell      cell;
    PetscReal s0 = 1.0, s1 = 0.0;

    if (!segmentCrossesBox(&boxes[2 * NUM_DIMENSIONS * c], start, end)) continue;
    PetscCall(extractCellCoordinates(dm, grid->cellStart + c, &cell));
    PetscCall(clipSegmentToCell(cell.coordinates, start, end, &s0, &s1));
    if (s1 - s0 <= CSEM_WIRE_PARAM_TOL) continue;
    if (n == cap) {
      PetscInt  *nc;
      PetscReal *np;
      PetscCall(PetscMalloc2(2 * cap, &nc, 4 * cap, &np));
      PetscCall(PetscArraycpy(nc, *cells, n));
      PetscCall(PetscArraycpy(np, *params, 2 * n));
      PetscCall(PetscFree2(*cells, *params));
      *cells  = nc;
      *params = np;
      cap *= 2;
    }
    (*cells)[n]          = c;
    (*params)[2 * n]     = s0;
    (*params)[2 * n + 1] = s1;
    n++;
  }
  *numPieces = n;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adds the contributions of a wire segment, I int N_j . d dl.
 *
 * The piece ends of every rank split [0, 1] into intervals; each interval is
 * integrated with Gauss-Legendre quadrature of order + 1 points in every cell
 * that holds it, weighted by the inverse of the number of such cells.
 * Collective.
 *
 * @param[in]     dm      DMPlex mesh.
 * @param[in]     grid    Grid (FE space and local cell range).
 * @param[in]     boxes   Cell boxes from computeCellBoxes().
 * @param[in]     src     Wire record.
 * @param[in]     index   Record index, for error messages.
 * @param[in]     column  Column of B.
 * @param[in]     Ni      Basis-value buffer (createBasisValues).
 * @param[in,out] rc      Contributions.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode addWireContributions(const DM dm, const Grid *grid, const PetscReal boxes[], const CsemSource *src, PetscInt index,
                                           PetscInt column, PetscReal **Ni, RhsContributions *rc) {
  PetscFunctionBeginUser;
  MPI_Comm       comm = PetscObjectComm((PetscObject)dm);
  const PetscInt nE   = grid->fem.numDofInCell;
  const PetscInt nq   = grid->fem.order + 1;
  PetscReal      start[NUM_DIMENSIONS], end[NUM_DIMENSIONS], tangent[NUM_DIMENSIONS], length = 0.0;
  PetscReal     *params, *breaks, *qx, *qw;
  PetscInt      *cells, *mult, numPieces, numBreaks, numIntervals;
  PetscMPIInt    size, nLocal, *counts, *displs;
  PetscScalar   *values;

  PetscCall(computeCsemWireEnds(src, start, end));
  for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) length += (end[d] - start[d]) * (end[d] - start[d]);
  length = PetscSqrtReal(length);
  PetscCheck(length > 0.0, comm, PETSC_ERR_ARG_WRONG, "assembleCsemRhs: wire record %" PetscInt_FMT " has zero length", index + 1);
  for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) tangent[d] = (end[d] - start[d]) / length;

  PetscCall(findWirePieces(dm, grid, boxes, start, end, &numPieces, &cells, &params));

  /* Piece ends of every rank, with 0 and 1 */
  PetscCallMPI(MPI_Comm_size(comm, &size));
  PetscCall(PetscMPIIntCast(2 * numPieces, &nLocal));
  PetscCall(PetscMalloc2(size, &counts, size + 1, &displs));
  PetscCallMPI(MPI_Allgather(&nLocal, 1, MPI_INT, counts, 1, MPI_INT, comm));
  displs[0] = 0;
  for (PetscMPIInt r = 0; r < size; r++) displs[r + 1] = displs[r] + counts[r];
  PetscCall(PetscMalloc1(displs[size] + 2, &breaks));
  PetscCallMPI(MPI_Allgatherv(params, nLocal, MPIU_REAL, breaks, counts, displs, MPIU_REAL, comm));
  numBreaks           = displs[size];
  breaks[numBreaks++] = 0.0;
  breaks[numBreaks++] = 1.0;
  for (PetscInt i = 0; i < numBreaks; i++) breaks[i] = PetscMin(1.0, PetscMax(0.0, breaks[i]));
  PetscCall(PetscSortReal(numBreaks, breaks));
  {
    PetscInt m = 1;
    for (PetscInt i = 1; i < numBreaks; i++)
      if (breaks[i] - breaks[m - 1] > CSEM_WIRE_PARAM_TOL) breaks[m++] = breaks[i];
    breaks[m - 1] = 1.0;
    numBreaks     = m;
  }
  numIntervals = numBreaks - 1;
  PetscCall(PetscFree2(counts, displs));

  /* Number of cells on all ranks that hold each interval */
  PetscCall(PetscCalloc1(numIntervals, &mult));
  for (PetscInt k = 0; k < numIntervals; k++) {
    const PetscReal mid = 0.5 * (breaks[k] + breaks[k + 1]);
    for (PetscInt i = 0; i < numPieces; i++)
      if (params[2 * i] - CSEM_WIRE_PARAM_TOL <= mid && mid <= params[2 * i + 1] + CSEM_WIRE_PARAM_TOL) mult[k]++;
  }
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, mult, (PetscMPIInt)numIntervals, MPIU_INT, MPI_SUM, comm));
  for (PetscInt k = 0; k < numIntervals; k++) {
    PetscCheck(mult[k] > 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
               "assembleCsemRhs: wire record %" PetscInt_FMT
               " from (%g, %g, %g) to (%g, %g, %g) leaves the mesh at s = %g .. %g of its length",
               index + 1, (double)start[0], (double)start[1], (double)start[2], (double)end[0], (double)end[1], (double)end[2],
               (double)breaks[k], (double)breaks[k + 1]);
  }

  /* Gauss-Legendre quadrature of every interval in every cell that holds it */
  PetscCall(PetscMalloc3(nq, &qx, nq, &qw, nE, &values));
  PetscCall(PetscDTGaussQuadrature(nq, 0.0, 1.0, qx, qw));
  for (PetscInt i = 0; i < numPieces; i++) {
    Cell cell;

    PetscCall(extractCellCoordinates(dm, grid->cellStart + cells[i], &cell));
    for (PetscInt j = 0; j < nE; j++) values[j] = 0.0;
    for (PetscInt k = 0; k < numIntervals; k++) {
      const PetscReal mid = 0.5 * (breaks[k] + breaks[k + 1]);
      const PetscReal ds  = breaks[k + 1] - breaks[k];
      const PetscReal wk  = src->current * length * ds / (PetscReal)mult[k];

      if (mid < params[2 * i] - CSEM_WIRE_PARAM_TOL || mid > params[2 * i + 1] + CSEM_WIRE_PARAM_TOL) continue;
      for (PetscInt q = 0; q < nq; q++) {
        const PetscReal s = breaks[k] + qx[q] * ds;
        PetscReal       x[NUM_DIMENSIONS], ref[NUM_DIMENSIONS];

        for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) x[d] = start[d] + s * (end[d] - start[d]);
        PetscCall(tetrahedronXyzToReference(cell.coordinates, x, ref));
        PetscCall(evaluateNedelecBasis(&grid->fem, &cell, ref, Ni, NULL));
        for (PetscInt j = 0; j < nE; j++) {
          PetscReal t = 0.0;
          for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) t += Ni[d][j] * tangent[d];
          values[j] += wk * qw[q] * t;
        }
      }
    }
    PetscCall(appendContribution(rc, column, grid->cellStart + cells[i], values));
  }

  PetscCall(PetscFree3(qx, qw, values));
  PetscCall(PetscFree(mult));
  PetscCall(PetscFree(breaks));
  PetscCall(PetscFree2(cells, params));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Adds the contribution of a point dipole.
 *
 * Electric: <N_j, m>. Magnetic: m . curl N_j. Both at the dipole position, in
 * the cell returned by locatePoint(). Collective.
 *
 * @param[in]     dm      DMPlex mesh.
 * @param[in]     grid    Grid (FE space).
 * @param[in]     src     Dipole record.
 * @param[in]     column  Column of B.
 * @param[in]     Ni      Basis-value buffer (createBasisValues).
 * @param[in]     NiCurl  Basis-curl buffer (createBasisValues).
 * @param[in,out] rc      Contributions.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode addDipoleContribution(const DM dm, const Grid *grid, const CsemSource *src, PetscInt column, PetscReal **Ni,
                                            PetscReal **NiCurl, RhsContributions *rc) {
  PetscFunctionBeginUser;
  const PetscInt nE                     = grid->fem.numDofInCell;
  PetscReal      moment[NUM_DIMENSIONS] = {0.0, 0.0, 0.0}, ref[NUM_DIMENSIONS];
  PetscInt       cellId;

  PetscCall(computeCsemSourceMoment(src, moment));
  PetscCall(locatePoint(dm, src->position, &cellId));
  if (cellId >= 0) {
    const PetscBool magnetic = (PetscBool)(src->type == CSEM_SOURCE_MAGNETIC);
    PetscReal     **basis    = magnetic ? NiCurl : Ni;
    PetscScalar    *values;
    Cell            cell;

    PetscCall(PetscMalloc1(nE, &values));
    PetscCall(extractCellCoordinates(dm, cellId, &cell));
    PetscCall(tetrahedronXyzToReference(cell.coordinates, src->position, ref));
    PetscCall(evaluateNedelecBasis(&grid->fem, &cell, ref, Ni, magnetic ? NiCurl : NULL));
    for (PetscInt j = 0; j < nE; j++) {
      values[j] = 0.0;
      for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) values[j] += basis[d][j] * moment[d];
    }
    PetscCall(appendContribution(rc, column, cellId, values));
    PetscCall(PetscFree(values));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

const char *const csemSourceTypeNames[CSEM_NUM_SOURCE_TYPES] = {"electric dipole", "magnetic dipole", "wire"};

/**
 * @brief Moment of a dipole record.
 */
PetscErrorCode computeCsemSourceMoment(const CsemSource *src, PetscReal moment[NUM_DIMENSIONS]) {
  PetscFunctionBeginUser;
  PetscReal direction[NUM_DIMENSIONS];
  PetscCall(computeVectorRotation(src->azimuthAngle, src->dipAngle, direction));
  for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) moment[d] = direction[d] * (src->current * src->length);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief End points of a wire segment.
 */
PetscErrorCode computeCsemWireEnds(const CsemSource *src, PetscReal start[NUM_DIMENSIONS], PetscReal end[NUM_DIMENSIONS]) {
  PetscFunctionBeginUser;
  PetscReal direction[NUM_DIMENSIONS];
  PetscCall(computeVectorRotation(src->azimuthAngle, src->dipAngle, direction));
  for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) {
    start[d] = src->position[d] - 0.5 * src->length * direction[d];
    end[d]   = src->position[d] + 0.5 * src->length * direction[d];
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Tests whether a source touches flagged cells on any rank.
 */
PetscErrorCode csemSourceInCells(const DM dm, const Grid *grid, const PetscBool cells[], const CsemSource *src, PetscBool *inCells) {
  PetscFunctionBeginUser;
  PetscMPIInt flag = 0;

  if (src->type == CSEM_SOURCE_WIRE) {
    PetscReal start[NUM_DIMENSIONS], end[NUM_DIMENSIONS], *boxes, *params;
    PetscInt  numPieces, *pieceCells;
    PetscCall(computeCsemWireEnds(src, start, end));
    PetscCall(computeCellBoxes(dm, grid, cells, &boxes));
    PetscCall(findWirePieces(dm, grid, boxes, start, end, &numPieces, &pieceCells, &params));
    if (numPieces > 0) flag = 1;
    PetscCall(PetscFree2(pieceCells, params));
    PetscCall(PetscFree(boxes));
  } else {
    Vec                point;
    PetscSF            sf = NULL;
    PetscInt           n;
    const PetscSFNode *found;
    PetscScalar       *a;

    PetscCall(VecCreateSeq(PETSC_COMM_SELF, NUM_DIMENSIONS, &point));
    PetscCall(VecSetBlockSize(point, NUM_DIMENSIONS));
    PetscCall(VecGetArrayWrite(point, &a));
    for (PetscInt d = 0; d < NUM_DIMENSIONS; d++) a[d] = src->position[d];
    PetscCall(VecRestoreArrayWrite(point, &a));
    PetscCall(DMLocatePoints(dm, point, DM_POINTLOCATION_NONE, &sf));
    PetscCall(PetscSFGetGraph(sf, NULL, &n, NULL, &found));
    for (PetscInt i = 0; i < n; i++) {
      const PetscInt c = found[i].index;
      if (c >= grid->cellStart && c < grid->cellEnd && cells[c - grid->cellStart]) flag = 1;
    }
    PetscCall(PetscSFDestroy(&sf));
    PetscCall(VecDestroy(&point));
  }
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_MAX, PetscObjectComm((PetscObject)dm)));
  *inCells = flag ? PETSC_TRUE : PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Assembles the CSEM right-hand side matrix.
 *
 * One pass over the records collects the cell contributions; each column is
 * then assembled from its own contributions.
 */
PetscErrorCode assembleCsemRhs(const CsemSourceSet sources, const DM dm, const Grid *grid, const PetscScalar constFactor, Mat *B) {
  PetscFunctionBeginUser;

  const PetscInt   nE         = grid->fem.numDofInCell;
  const PetscInt   numRecords = csemNumDipoles(&sources);
  RhsContributions rc         = {nE, 0, 0, NULL, NULL, NULL};
  PetscReal      **Ni, **NiCurl, *boxes = NULL;
  PetscInt        *first, *order, numDofIndices, *dofIndices;
  PetscSection     section;
  Vec              b, bcol;

  traceBeginOperation(TRACE_OP_RHS);
  PetscCall(createRhsVector(dm, &b));
  PetscCall(createRhsMatrix(b, sources.numSources, B));
  PetscCall(DMGetLocalSection(dm, &section));
  PetscCall(createBasisValues(nE, &Ni));
  PetscCall(createBasisValues(nE, &NiCurl));

  for (PetscInt k = 0; k < numRecords; k++)
    if (sources.sourceArray[k].type == CSEM_SOURCE_WIRE) {
      PetscCall(computeCellBoxes(dm, grid, NULL, &boxes));
      break;
    }

  /* Cell contributions of every record */
  for (PetscInt k = 0; k < numRecords; k++) {
    const CsemSource *src    = &sources.sourceArray[k];
    const PetscInt    column = csemDipoleTransmitter(&sources, k);
    if (src->type == CSEM_SOURCE_WIRE)
      PetscCall(addWireContributions(dm, grid, boxes, src, k, column, Ni, &rc));
    else
      PetscCall(addDipoleContribution(dm, grid, src, column, Ni, NiCurl, &rc));
  }

  /* Contributions sorted by column */
  PetscCall(PetscCalloc2(sources.numSources + 1, &first, PetscMax(rc.num, 1), &order));
  for (PetscInt i = 0; i < rc.num; i++) first[rc.column[i] + 1]++;
  for (PetscInt t = 0; t < sources.numSources; t++) first[t + 1] += first[t];
  {
    PetscInt *next;
    PetscCall(PetscMalloc1(sources.numSources, &next));
    PetscCall(PetscArraycpy(next, first, sources.numSources));
    for (PetscInt i = 0; i < rc.num; i++) order[next[rc.column[i]]++] = i;
    PetscCall(PetscFree(next));
  }

  for (PetscInt t = 0; t < sources.numSources; t++) {
    PetscCall(VecZeroEntries(b));
    for (PetscInt i = first[t]; i < first[t + 1]; i++) {
      const PetscInt c = rc.cell[order[i]];
      PetscCall(DMPlexGetClosureIndices(dm, section, section, c, PETSC_TRUE, &numDofIndices, &dofIndices, NULL, NULL));
      PetscCall(VecSetValuesLocal(b, numDofIndices, dofIndices, &rc.values[order[i] * nE], ADD_VALUES));
      PetscCall(DMPlexRestoreClosureIndices(dm, section, section, c, PETSC_TRUE, &numDofIndices, &dofIndices, NULL, NULL));
    }
    PetscCall(VecAssemblyBegin(b));
    PetscCall(VecAssemblyEnd(b));
    PetscCall(MatDenseGetColumnVecWrite(*B, t, &bcol));
    PetscCall(VecCopy(b, bcol));
    PetscCall(MatDenseRestoreColumnVecWrite(*B, t, &bcol));
  }
  PetscCall(MatScale(*B, constFactor));

  PetscCall(PetscFree2(first, order));
  PetscCall(PetscFree3(rc.column, rc.cell, rc.values));
  PetscCall(PetscFree(boxes));
  PetscCall(destroyBasisValues(&NiCurl));
  PetscCall(destroyBasisValues(&Ni));
  PetscCall(VecDestroy(&b));
  traceEndOperation();
  PetscFunctionReturn(PETSC_SUCCESS);
}
