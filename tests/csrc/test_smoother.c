/*
 * Filename: test_smoother.c
 * Author: PETGEM test suite
 * Date: 2026-11-27
 *
 * Description:
 * Neighbor smoother of the inverse kernels (buildNeighborSmoothingGraph,
 * applyGraphSmoothing, applyGraphSmoothingTranspose) on a box mesh with fixed
 * cells by material (top layer) and by flag (cells with centroid x < 0.5):
 *   - <S^2 a, b> = <a, T b>, T = applyGraphSmoothingTranspose, for vectors a, b
 *     that vanish on the fixed cells;
 *   - <S^2 a, b> != <a, S^2 b> (S^2 is not symmetric);
 *   - fixed cells are left unchanged by S^2;
 *   - for an input equal to 1 on the free cells and 0 on the fixed cells,
 *     S^2 is at most 1 and falls below 1 on the free cells next to fixed cells.
 *
 * Usage: [mpirun -n N] test_smoother <order>   (order unused).  Exit 0 iff all checks pass.
 */
/* PETSc libraries */
#include <petsc.h>
#include <petscdmplex.h>

/* PETGEM functions */
#include "box_mesh.h"
#include "grid.h"
#include "inversion.h"
#include "inversion_internal.h"
#include "petgem_test.h"

static const PetscInt  boxFaces[3] = {5, 4, 4};
static const PetscReal boxLower[3] = {0.0, 0.0, -2.0};
static const PetscReal boxUpper[3] = {3.0, 2.0, 0.5};

/**
 * @brief Pseudo-random value in [-0.5, 0.5) from a point and a seed.
 *
 * @param[in] x     Point.
 * @param[in] seed  Seed.
 *
 * @return The value.
 */
static PetscReal hashValue(const PetscReal x[3], PetscReal seed) {
  const PetscReal s = PetscSinReal(12.9898 * x[0] + 78.233 * x[1] + 37.719 * x[2] + seed) * 43758.5453;
  return s - PetscFloorReal(s) - 0.5;
}

/**
 * @brief Global sum over the owned cells of a[i] b[i].
 *
 * @param[in] n  Number of owned cells.
 * @param[in] a  First vector.
 * @param[in] b  Second vector.
 *
 * @return The sum.
 */
static PetscReal dotOwned(PetscInt n, const PetscScalar *a, const PetscScalar *b) {
  PetscReal local = 0.0, global = 0.0;
  for (PetscInt i = 0; i < n; i++) local += PetscRealPart(a[i] * b[i]);
  PetscCallMPIAbort(PETSC_COMM_WORLD, MPI_Allreduce(&local, &global, 1, MPIU_REAL, MPI_SUM, PETSC_COMM_WORLD));
  return global;
}

/**
 * @brief Runs the checks of the smoother.
 *
 * @param[in] dm           Distributed mesh.
 * @param[in] grid         Grid (local cell range).
 * @param[in] materialsId  Per-cell material ids.
 * @param[in] flagged      Cells fixed by flag.
 */
static void checkSmoother(DM dm, const Grid *grid, Vec materialsId, const PetscBool flagged[]) {
  const PetscInt n = grid->cellEnd - grid->cellStart;
  ImParams       imParams;
  NeighborGraph  graph;
  DM             dmCell;
  Vec            a, b, sa, tb, sb, ones;
  PetscScalar   *pa, *pb, *psa, *ptb, *psb, *po;
  PetscReal      lhs, rhs, sym, minFree = PETSC_MAX_REAL, maxFree = -PETSC_MAX_REAL, fixedChange = 0.0, minTouching = PETSC_MAX_REAL;
  PetscInt       numFixed = 0, numFixedGlobal = 0;
  const char    *mode = "smoother";

  PetscCallAbort(PETSC_COMM_WORLD, PetscMemzero(&imParams, sizeof(imParams)));
  imParams.numFixedMaterials = 1;
  imParams.fixedMaterials[0] = 1;
  PetscCallAbort(PETSC_COMM_WORLD, buildNeighborSmoothingGraph(dm, grid, &imParams, materialsId, flagged, &graph));
  for (PetscInt i = 0; i < n; i++) numFixed += graph.isFixed[i] ? 1 : 0;
  PetscCallMPIAbort(PETSC_COMM_WORLD, MPI_Allreduce(&numFixed, &numFixedGlobal, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
  PT_CHECK(numFixedGlobal > 0, "%s: no fixed cells", mode);

  PetscCallAbort(PETSC_COMM_WORLD, createCellScalarDm(dm, &dmCell));
  PetscCallAbort(PETSC_COMM_WORLD, DMCreateLocalVector(dmCell, &a));
  PetscCallAbort(PETSC_COMM_WORLD, VecDuplicate(a, &b));
  PetscCallAbort(PETSC_COMM_WORLD, VecDuplicate(a, &sa));
  PetscCallAbort(PETSC_COMM_WORLD, VecDuplicate(a, &tb));
  PetscCallAbort(PETSC_COMM_WORLD, VecDuplicate(a, &sb));
  PetscCallAbort(PETSC_COMM_WORLD, VecDuplicate(a, &ones));

  PetscCallAbort(PETSC_COMM_WORLD, VecGetArray(a, &pa));
  PetscCallAbort(PETSC_COMM_WORLD, VecGetArray(b, &pb));
  PetscCallAbort(PETSC_COMM_WORLD, VecGetArray(ones, &po));
  for (PetscInt i = 0; i < n; i++) {
    Cell cell;
    PetscCallAbort(PETSC_COMM_WORLD, extractCellCoordinates(dm, grid->cellStart + i, &cell));
    PetscCallAbort(PETSC_COMM_WORLD, computeCellCentroid(&cell));
    pa[i] = graph.isFixed[i] ? 0.0 : hashValue(cell.centroid, 0.0);
    pb[i] = graph.isFixed[i] ? 0.0 : hashValue(cell.centroid, 1.7);
    po[i] = graph.isFixed[i] ? 0.0 : 1.0;
  }
  PetscCallAbort(PETSC_COMM_WORLD, VecRestoreArray(ones, &po));
  PetscCallAbort(PETSC_COMM_WORLD, VecRestoreArray(b, &pb));
  PetscCallAbort(PETSC_COMM_WORLD, VecRestoreArray(a, &pa));

  PetscCallAbort(PETSC_COMM_WORLD, VecCopy(a, sa));
  PetscCallAbort(PETSC_COMM_WORLD, applyGraphSmoothing(&graph, sa));
  PetscCallAbort(PETSC_COMM_WORLD, VecCopy(b, sb));
  PetscCallAbort(PETSC_COMM_WORLD, applyGraphSmoothing(&graph, sb));
  PetscCallAbort(PETSC_COMM_WORLD, VecCopy(b, tb));
  PetscCallAbort(PETSC_COMM_WORLD, applyGraphSmoothingTranspose(&graph, tb));
  PetscCallAbort(PETSC_COMM_WORLD, applyGraphSmoothing(&graph, ones));

  PetscCallAbort(PETSC_COMM_WORLD, VecGetArray(a, &pa));
  PetscCallAbort(PETSC_COMM_WORLD, VecGetArray(b, &pb));
  PetscCallAbort(PETSC_COMM_WORLD, VecGetArray(sa, &psa));
  PetscCallAbort(PETSC_COMM_WORLD, VecGetArray(tb, &ptb));
  PetscCallAbort(PETSC_COMM_WORLD, VecGetArray(sb, &psb));
  PetscCallAbort(PETSC_COMM_WORLD, VecGetArray(ones, &po));
  lhs = dotOwned(n, psa, pb);
  rhs = dotOwned(n, pa, ptb);
  sym = dotOwned(n, pa, psb);
  PT_CHECK(PetscAbsReal(lhs - rhs) <= 1e-12 * (PetscAbsReal(lhs) + PetscAbsReal(rhs)), "%s: <S^2 a, b> = %.15e, <a, T b> = %.15e", mode,
           (double)lhs, (double)rhs);
  PT_CHECK(PetscAbsReal(lhs - sym) > 1e-6 * PetscAbsReal(lhs), "%s: <S^2 a, b> = <a, S^2 b> = %.15e", mode, (double)lhs);
  for (PetscInt i = 0; i < n; i++) {
    if (graph.isFixed[i]) {
      fixedChange = PetscMax(fixedChange, PetscAbsReal(PetscRealPart(psa[i] - pa[i])));
      continue;
    }
    minFree = PetscMin(minFree, PetscRealPart(po[i]));
    maxFree = PetscMax(maxFree, PetscRealPart(po[i]));
  }
  for (PetscInt i = 0; i < n; i++) {
    if (graph.isFixed[i]) continue;
    for (PetscInt j = graph.neighborStart[i]; j < graph.neighborStart[i + 1]; j++) {
      const PetscInt k = graph.neighborList[j];
      if (k < n && graph.isFixed[k]) minTouching = PetscMin(minTouching, PetscRealPart(po[i]));
    }
  }
  {
    PetscReal in[3] = {-minFree, maxFree, fixedChange}, out[3], touch;
    PetscCallMPIAbort(PETSC_COMM_WORLD, MPI_Allreduce(in, out, 3, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD));
    PetscCallMPIAbort(PETSC_COMM_WORLD, MPI_Allreduce(&minTouching, &touch, 1, MPIU_REAL, MPI_MIN, PETSC_COMM_WORLD));
    PT_CHECK(out[2] == 0.0, "%s: a fixed cell changed by %.3e", mode, (double)out[2]);
    PT_CHECK(out[1] <= 1.0 + 1e-12, "%s: S^2 1 on the free cells reaches %.15f", mode, (double)out[1]);
    PT_CHECK(touch < 1.0 - 1e-3, "%s: S^2 1 next to the fixed cells is %.6f", mode, (double)touch);
  }
  PetscCallAbort(PETSC_COMM_WORLD, VecRestoreArray(ones, &po));
  PetscCallAbort(PETSC_COMM_WORLD, VecRestoreArray(sb, &psb));
  PetscCallAbort(PETSC_COMM_WORLD, VecRestoreArray(tb, &ptb));
  PetscCallAbort(PETSC_COMM_WORLD, VecRestoreArray(sa, &psa));
  PetscCallAbort(PETSC_COMM_WORLD, VecRestoreArray(b, &pb));
  PetscCallAbort(PETSC_COMM_WORLD, VecRestoreArray(a, &pa));

  PetscCallAbort(PETSC_COMM_WORLD, VecDestroy(&a));
  PetscCallAbort(PETSC_COMM_WORLD, VecDestroy(&b));
  PetscCallAbort(PETSC_COMM_WORLD, VecDestroy(&sa));
  PetscCallAbort(PETSC_COMM_WORLD, VecDestroy(&tb));
  PetscCallAbort(PETSC_COMM_WORLD, VecDestroy(&sb));
  PetscCallAbort(PETSC_COMM_WORLD, VecDestroy(&ones));
  PetscCallAbort(PETSC_COMM_WORLD, DMDestroy(&dmCell));
  PetscCallAbort(PETSC_COMM_WORLD, destroyNeighborGraph(&graph));
}

int main(int argc, char **argv) {
  DM           dm, dmMat;
  Vec          materialsId;
  Grid         grid;
  PetscBool   *flagged;
  PetscScalar *pm;
  int          status;

  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  create_box_mesh(boxFaces, boxLower, boxUpper, 0.0, &dm);
  PetscCall(PetscMemzero(&grid, sizeof(grid)));
  PetscCall(DMPlexGetHeightStratum(dm, 0, &grid.cellStart, &grid.cellEnd));

  PetscCall(createCellScalarDm(dm, &dmMat));
  PetscCall(DMCreateLocalVector(dmMat, &materialsId));
  PetscCall(PetscMalloc1(grid.cellEnd - grid.cellStart, &flagged));
  PetscCall(VecGetArray(materialsId, &pm));
  for (PetscInt c = grid.cellStart; c < grid.cellEnd; c++) {
    Cell cell;
    PetscCall(extractCellCoordinates(dm, c, &cell));
    PetscCall(computeCellCentroid(&cell));
    pm[c - grid.cellStart]      = (cell.centroid[2] > 0.0) ? 1.0 : 2.0;
    flagged[c - grid.cellStart] = (PetscBool)(cell.centroid[0] < 0.5);
  }
  PetscCall(VecRestoreArray(materialsId, &pm));

  checkSmoother(dm, &grid, materialsId, flagged);

  status = pt_report("test_smoother");
  PetscCall(PetscFree(flagged));
  PetscCall(VecDestroy(&materialsId));
  PetscCall(DMDestroy(&dmMat));
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return status;
}
