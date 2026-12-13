/*
 * Filename: grid.h
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-02-03
 *
 * Description:
 * Prototypes for the grid-handling routines used throughout PETGEM,
 * built on PETSc's DMPlex.
 */

#ifndef GRID_H
#define GRID_H

#include <petsc.h>

#include "constants.h"

/**
 * @brief Finite-element space descriptor.
 *
 * Layout of the dof classes inside the per-cell H(curl) vector (length numDofInCell)
 * matches PETSc DMPlex's closure-traversal order (cell -> faces -> edges
 * -> vertices), which is also the order the reference Nedelec basis
 * (femOrient in src/fem.c) emits its per-cell dofs in:
 *   order=1: edges only         [edges 0..5]                       (6)
 *   order=2: faces-then-edges   [faces 0..7, edges 8..19]           (20)
 *   order=3: volume-faces-edges [volume 0..2, faces 3..26,
 *                               edges 27..44]                     (45)
 *   order=k (>=3) generally: [volume 0..nVol-1, faces nVol..nVol+nFace-1,
 *                            edges nVol+nFace..numDofInCell-1].
 * The *Offset fields mark the first index of each class (numDofInCell when
 * the class is empty).
 */
typedef struct {
  PetscInt order;          /**< Basis order (1, 2, 3, ...). */
  PetscInt numDofInCell;   /**< Total H(curl) dofs per cell. */
  PetscInt numH1DofInCell; /**< P_order H1 dofs per cell; column count of the G discrete gradient. */

  /* Per-entity dof counts */
  PetscInt numDofPerEdge;   /**< H(curl) dofs per edge. */
  PetscInt numDofPerFace;   /**< H(curl) dofs per face. */
  PetscInt numDofPerVolume; /**< H(curl) dofs in the volume (interior). */

  /* Per-class totals (per cell) */
  PetscInt numEdgeDof;   /**< = NUM_EDGES_PER_CELL * numDofPerEdge. */
  PetscInt numFaceDof;   /**< = NUM_FACES_PER_CELL * numDofPerFace. */
  PetscInt numVolumeDof; /**< = numDofPerVolume. */

  /* Offsets into the faces-first layout above */
  PetscInt faceDofOffset;   /**< First index of the face-dof class. */
  PetscInt edgeDofOffset;   /**< First index of the edge-dof class. */
  PetscInt volumeDofOffset; /**< First index of the volume-dof class. */
} FemSpace;

/**
 * @brief Boundary condition applied to the H(curl) space on the outer boundary.
 */
typedef enum {
  PETGEM_BC_PEC,    /**< n x E = 0: boundary dofs constrained (homogeneous Dirichlet). */
  PETGEM_BC_NATURAL /**< No constraint: boundary data enter through the right-hand side. */
} PetgemBoundaryCondition;

/**
 * @brief Mesh statistics, local cell range and FE spaces of a Nedelec grid.
 */
typedef struct {
  PetscInt                numCellsGlobal;    /**< Number of global cells. */
  PetscInt                numFacesGlobal;    /**< Number of global faces. */
  PetscInt                numEdgesGlobal;    /**< Number of global edges. */
  PetscInt                numVerticesGlobal; /**< Number of global vertices. */
  PetscInt                cellStart;         /**< First local cell. */
  PetscInt                cellEnd;           /**< One past the last local cell. */
  DM                      H1dm;              /**< P_order H1 DM: column space of the discrete gradient G. */
  FemSpace                fem;               /**< H(curl) space descriptor. */
  PetgemBoundaryCondition bc;                /**< Boundary condition of the H(curl) section. */
} Grid;

/**
 * @brief Per-cell geometry, material, and topology working data.
 */
typedef struct {
  PetscReal coordinates[NUM_VERTICES_PER_CELL * NUM_DIMENSIONS]; /**< Vertex coords (4×3). */
  PetscReal conductivity[NUM_CONDUCTIVITY_COMPONENTS];           /**< Cell conductivity (σx, σy, σz). */
  PetscInt  materialId;                                          /**< Material id of the cell. */
  PetscReal jacobian[NUM_DIMENSIONS][NUM_DIMENSIONS];            /**< Geometric Jacobian. */
  PetscReal invJacobian[NUM_DIMENSIONS][NUM_DIMENSIONS];         /**< Inverse Jacobian. */
  PetscReal detJacobian;                                         /**< Jacobian determinant. */
  PetscReal centroid[NUM_DIMENSIONS];                            /**< Cell centroid (vertex barycenter). */
} Cell;

/**
 * @brief Configures a DMPlex object with H(curl) and H1 sections.
 *
 * Marks the outer boundary faces in the "Boundary" label (value 100) for every
 * boundary condition; only PETGEM_BC_PEC constrains their dofs.
 *
 * @param[in]     order   Basis order.
 * @param[in]     bc      Boundary condition of the H(curl) section.
 * @param[in,out] dm      DMPlex mesh configured with the FE sections.
 * @param[out]    grid    Grid struct filled with mesh statistics and FemSpace.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode setupNedelecGrid(PetscInt order, PetgemBoundaryCondition bc, DM *dm, Grid *grid);

/**
 * @brief Releases the H1 DM owned by a grid.
 *
 * @param[in,out] grid  Grid filled by setupNedelecGrid().
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode destroyGrid(Grid *grid);

/**
 * @brief Prints the "Mesh" and "FEM space" sections of the run report.
 *
 * @param[in] dm         DMPlex carrying the H(curl) section.
 * @param[in] grid       Grid filled by setupNedelecGrid().
 * @param[in] receivers  Serial Vec of 3·N_recv receiver coordinates, or NULL
 *                       (the receiver count is then not printed).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logGridSummary(const DM dm, const Grid *grid, Vec receivers);

/**
 * @brief Locates the mesh cell of each point, independently of the partition.
 *
 * Among the cells that contain a point (several when it lies on a face, edge or
 * vertex), the selected cell has the lowest centroid, compared by z, then y,
 * then x. A degenerate cell (|detJ| <= PETSC_SMALL) is selected only when no
 * other cell contains the point. Collective.
 *
 * @param[in]  dm      DMPlex mesh.
 * @param[in]  points  Serial Vec (PETSC_COMM_SELF) of 3 N reals [x0 y0 z0 x1 ...],
 *                     the same on every process.
 * @param[out] cellOf  Local cell of each point on its owner process, -1 elsewhere
 *                     (N entries).
 * @param[out] owner   Process that owns the cell of each point; the communicator
 *                     size when the point is outside the mesh (N entries).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode locatePoints(const DM dm, Vec points, PetscInt cellOf[], PetscMPIInt owner[]);

/**
 * @brief Locates the mesh cell containing a given point.
 *
 * Applies the rule of locatePoints(); a point outside the mesh is an error.
 *
 * @param[in]  dm           DMPlex mesh.
 * @param[in]  position     Query point coordinates (x, y, z).
 * @param[out] pointInCell  Index of the selected cell on its owner process, -1 elsewhere.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode locatePoint(const DM dm, const PetscReal *position, PetscInt *pointInCell);

/**
 * @brief Extracts the vertex coordinates of a given cell.
 *
 * @param[in]     dm      DMPlex mesh.
 * @param[in]     cellId  Cell index.
 * @param[in,out] cell    Cell whose coordinates field is filled.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode extractCellCoordinates(const DM dm, const PetscInt cellId, Cell *cell);

/**
 * @brief Extracts the conductivity components of a given cell.
 *
 * @param[in]     dmConductivity  DM carrying the conductivity field.
 * @param[in]     conductivity    Per-cell conductivity Vec.
 * @param[in]     cellId          Cell index.
 * @param[in,out] cell            Cell whose conductivity field is filled.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode extractCellConductivity(DM dmConductivity, Vec conductivity, PetscInt cellId, Cell *cell);

/**
 * @brief Extracts the material id of a given cell.
 *
 * @param[in]     dmMaterialsId  DM carrying the material-id field.
 * @param[in]     materialsId    Per-cell material-id Vec.
 * @param[in]     cellId         Cell index.
 * @param[in,out] cell           Cell whose materialId field is filled.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode extractCellMaterialId(DM dmMaterialsId, Vec materialsId, PetscInt cellId, Cell *cell);

/**
 * @brief Computes the geometric centroid (vertex barycenter) of a cell.
 *
 * @param[in,out] cell  Cell whose centroid field is filled.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode computeCellCentroid(Cell *cell);

/**
 * @brief Returns the local outer-boundary faces of the mesh.
 *
 * Faces (depth 2) in stratum 100 of the "Boundary" label created by
 * setupNedelecGrid.
 *
 * @param[in]  dm     DMPlex mesh configured by setupNedelecGrid.
 * @param[out] faces  Local boundary face points (caller destroys).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode getBoundaryFaces(const DM dm, IS *faces);

/**
 * @brief Computes the geometry of an outer-boundary face.
 *
 * @param[in]  dm        DMPlex mesh.
 * @param[in]  face      Boundary face point.
 * @param[out] cell      Cell that owns the face (its single support point).
 * @param[out] vertices  Face vertex coordinates, in face-closure order.
 * @param[out] normal    Outward unit normal.
 * @param[out] area      Face area.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode computeBoundaryFaceGeometry(const DM dm, const PetscInt face, PetscInt *cell,
                                           PetscReal vertices[NUM_VERTICES_PER_FACE][NUM_DIMENSIONS], PetscReal normal[NUM_DIMENSIONS],
                                           PetscReal *area);

#endif
