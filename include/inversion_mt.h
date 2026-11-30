/*
 * Filename: inversion_mt.h
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-11-26
 *
 * Description:
 * MT inversion problem of the im.mt kernel: options, frequencies, observed
 * impedance and tipper with their standard errors, the geometric mask of the
 * cells held fixed and the inversion driver.
 */

#ifndef INVERSION_MT_H
#define INVERSION_MT_H

#include <petsc.h>

#include "constants.h"
#include "grid.h"
#include "inversion.h"
#include "io.h"
#include "mt.h"
#include "mt_transfer.h"

/** @brief simulation_type tag of im.mt products. */
#define PETGEM_SIM_IM_MT "im.mt"

/**
 * @brief MT inversion options (read from the PETSc options database).
 */
typedef struct {
  MtParams   mt;                              /**< 1D boundary options (-mt_1d_refine, -mt_1d_equation); frequency set per frequency. */
  PetscInt   numComponents;                   /**< Number of fitted components. */
  MtTransfer components[MT_NUM_TRANSFER];     /**< Fitted components, -im_mt_components (default Zxx, Zxy, Zyx, Zyy). */
  PetscReal  errorFloorZ;                     /**< Relative impedance floor on sqrt(|Zxy Zyx|), -im_mt_error_floor_z. */
  PetscReal  errorFloorT;                     /**< Absolute tipper floor, -im_mt_error_floor_t. */
  PetscBool  coreBoxSet;                      /**< PETSC_TRUE when -im_mt_core_box is given. */
  PetscReal  coreBox[2 * NUM_DIMENSIONS];     /**< xmin, xmax, ymin, ymax, zmin, zmax of the free cell centroids. */
  PetscReal  frequencies[IM_MAX_FREQUENCIES]; /**< Frequencies (Hz) from /mt/freq. */
} ImMtParams;

/**
 * @brief Reads the MT inversion options and the 1D boundary options.
 *
 * -im_mt_components, -im_mt_error_floor_z, -im_mt_error_floor_t,
 * -im_mt_core_box, and -mt_1d_refine and -mt_1d_equation (readMtParams).
 *
 * @param[out] imMtParams  MT inversion options.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode readImMtParams(ImMtParams *imMtParams);

/**
 * @brief Reads the inversion frequencies from the bundle's /mt/freq dataset.
 *
 * Fails if /mt/freq is empty, holds more than IM_MAX_FREQUENCIES entries or
 * a frequency that is not positive.
 *
 * @param[in,out] imParams    Inversion parameters; numFreqs is set here.
 * @param[in,out] imMtParams  MT inversion options; frequencies is set here.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode loadImMtFrequencies(ImParams *imParams, ImMtParams *imMtParams);

/**
 * @brief Prints the "MT frequencies" and "Inversion parameters"
 *        sections of the im.mt run report.
 *
 * @param[in] imParams    Inversion parameters.
 * @param[in] imMtParams  MT inversion options.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logImMtSummary(const ImParams *imParams, const ImMtParams *imMtParams);

/**
 * @brief Reads the observed transfer functions and their standard errors.
 *
 * For every fitted component, /observed/\<name\> (complex, numFreqs x
 * numReceivers, NaN marking a missing datum) and, when present,
 * /observed/\<name\>_error (float64 standard errors). The standard error of
 * each datum is mtStandardError with the observed Zxy and Zyx of the same
 * receiver and frequency. Every rank receives the full arrays.
 *
 * @param[in]  imParams      Inversion parameters (observed file, numFreqs).
 * @param[in]  imMtParams    MT inversion options (components, floors).
 * @param[in]  numReceivers  Number of receivers.
 * @param[out] dObs          Observed data, component-major numComponents x numFreqs x numReceivers (caller frees).
 * @param[out] stdError      Standard errors, same layout (caller frees).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode loadMtObservedData(const ImParams *imParams, const ImMtParams *imMtParams, PetscInt numReceivers, PetscScalar **dObs,
                                  PetscReal **stdError);

/**
 * @brief Flags the cells held fixed by the MT inversion.
 *
 * Cells with a face on Gamma_2..Gamma_6 (lateral and bottom faces) and, with
 * imMtParams->coreBoxSet, the cells whose centroid lies outside the core box
 * (padding).
 *
 * @note The boundary right-hand side depends on the conductivity of the cells
 *       on Gamma_2..Gamma_5 through the 1D profile (buildMt1DProfile), a
 *       dependence the adjoint gradient does not include; those cells must
 *       stay fixed for the gradient to be exact.
 *
 * @param[in]  dm          DMPlex mesh.
 * @param[in]  grid        Finite-element grid descriptor (local cell range).
 * @param[in]  faces       Local boundary faces (getBoundaryFaces).
 * @param[in]  tags        Box face of each entry of faces (classifyMtBoxFaces).
 * @param[in]  imMtParams  MT inversion options (core box).
 * @param[out] fixedCells  PETSC_TRUE for a fixed cell, per local cell (caller frees).
 * @param[out] numFixed    Global number of cells fixed by the boundary faces and by the core box.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode buildMtFixedCells(const DM dm, const Grid *grid, IS faces, const MtBoxFace *tags, const ImMtParams *imMtParams,
                                 PetscBool **fixedCells, PetscInt numFixed[2]);

/**
 * @brief MT inversion driver (im.mt).
 *
 * Two right-hand sides per frequency, the x and y polarizations of the
 * boundary field (assembleMtBoundaryRhs), assembled once for the 1D profile
 * of the starting model; the cells of buildMtFixedCells and the fixed
 * materials are held fixed. The data functional fits the impedance and
 * tipper components of imMtParams with the standard errors of
 * loadMtObservedData. Requires a grid set up with PETGEM_BC_NATURAL.
 *
 * @param[in]     imParams      Inversion parameters (numFreqs frequencies).
 * @param[in]     imMtParams    MT inversion options and frequencies.
 * @param[in]     dm            H(curl) DM.
 * @param[in]     grid          Finite-element grid descriptor.
 * @param[in]     conductivity  Initial per-cell conductivity Vec.
 * @param[in]     materialsId   Per-cell material-id Vec.
 * @param[in]     receivers     Serial Vec of 3·N_recv receiver coordinates.
 * @param[out]    stats         Wall times and counters for the run report.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode runMtInversion(const ImParams *imParams, const ImMtParams *imMtParams, const DM dm, const Grid *grid, Vec conductivity,
                              Vec materialsId, Vec receivers, InversionStats *stats);

#endif /* INVERSION_MT_H */
