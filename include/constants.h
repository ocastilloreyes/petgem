/*
 * Filename: constants.h
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-03-04
 *
 * Description:
 * Constants used throughout the PETGEM project.
 */

#ifndef CONSTANTS_H
#define CONSTANTS_H

#include <petsc.h>

/** @brief Magnetic permeability of free space μ₀ (H/m). */
#define MU (4.0 * PETSC_PI * 1.0e-7)

/** @brief Angular frequency 2 pi f (rad/s) of a frequency in Hz. */
static inline PetscReal angularFrequency(PetscReal freq) {
  return freq * 2.0 * PETSC_PI;
}

/** @brief i omega mu of a frequency in Hz. */
static inline PetscScalar iOmegaMu(PetscReal freq) {
  return PETSC_i * (angularFrequency(freq) * MU);
}

/** @brief Reference tetrahedral-cell topology counts and fixed array sizes. */
#define NUM_FACES_PER_CELL          4  /**< Faces per tetrahedron. */
#define NUM_EDGES_PER_CELL          6  /**< Edges per tetrahedron. */
#define NUM_VERTICES_PER_CELL       4  /**< Vertices per tetrahedron. */
#define NUM_VERTICES_PER_EDGE       2  /**< Vertices per edge. */
#define NUM_VERTICES_PER_FACE       3  /**< Vertices per triangular face. */
#define NUM_DIMENSIONS              3  /**< Spatial dimensions. */
#define NUM_CONDUCTIVITY_COMPONENTS 3  /**< Conductivity components (σx, σy, σz). */
#define NUM_MATERIALS_ID_COMPONENTS 1  /**< Material-id components per cell. */
#define FE_NODAL_MAX_ORDER          64 /**< Highest supported order; sizes the 1D factor tables. */

/**
 * @brief Largest DOF counts per cell over the input orders (1 to 6).
 *
 * They size the per-DOF work arrays on the stack; the O(dof^2) gradient work
 * arrays are allocated on the heap to the actual DOF count.
 */
#define FEM_MAX_ND_DOF 216 /**< Nédélec DOFs at order 6: order (order + 2) (order + 3) / 2. */
#define FEM_MAX_H1_DOF 84  /**< Nodal (H1) DOFs at order 6: (order + 1) (order + 2) (order + 3) / 6. */

/**
 * @brief Inversion-kernel array caps (compile-time constants).
 *
 * Sized at struct-definition time so they must be compile-time constants.
 * Bump and recompile if a use case exceeds these; setupInversionSources
 * errors when exceeded, and the fixed-materials option array is sized to
 * the cap on read.
 */
#define IM_MAX_FIXED_MATERIALS 8  /**< Max number of held-fixed materials. */
#define IM_MAX_FREQUENCIES     64 /**< Max number of inversion frequencies. */

/** @brief Reference-cell local edge-to-vertex table (defined in constants.c). */
extern const PetscInt EDGE_VERTICES[NUM_EDGES_PER_CELL][NUM_VERTICES_PER_EDGE];

#endif
