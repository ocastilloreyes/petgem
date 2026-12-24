/*
 * Filename: mt_transfer.h
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-11-26
 *
 * Description:
 * MT transfer functions at a receiver: the impedance Z = [E1 E2][H1 H2]^-1
 * and the tipper T = [Hz1 Hz2][H1 H2]^-1 of the two polarizations, their
 * derivatives with respect to the fields, and the standard error of a
 * transfer-function datum with error floors.
 */

#ifndef MT_TRANSFER_H
#define MT_TRANSFER_H

#include <petsc.h>

#include "mt.h"
#include "receiver_interp.h"

/** @brief Number of impedance components (Zxx, Zxy, Zyx, Zyy). */
#define MT_NUM_IMPEDANCE 4

/** @brief Number of tipper components (Tzx, Tzy). */
#define MT_NUM_TIPPER 2

/**
 * @brief MT transfer-function component; mtTransferNames[] holds the names.
 */
typedef enum {
  MT_ZXX,         /**< Impedance Zxx. */
  MT_ZXY,         /**< Impedance Zxy. */
  MT_ZYX,         /**< Impedance Zyx. */
  MT_ZYY,         /**< Impedance Zyy. */
  MT_TZX,         /**< Tipper Tzx. */
  MT_TZY,         /**< Tipper Tzy. */
  MT_NUM_TRANSFER /**< Number of components. */
} MtTransfer;

/** @brief Names of the components, indexed by MtTransfer: Zxx, Zxy, Zyx, Zyy, Tzx, Tzy. */
extern const char *const mtTransferNames[MT_NUM_TRANSFER];

/**
 * @brief Fields of both polarizations at one receiver.
 */
typedef struct {
  PetscScalar field[MT_NUM_POLARIZATIONS][NUM_RECEIVER_FIELDS]; /**< field[p][RECV_*]: E and H of polarization p. */
} MtReceiverFields;

/**
 * @brief Impedance and tipper at one receiver.
 *
 * Z = [E1 E2][H1 H2]^-1 and T = [Hz1 Hz2][H1 H2]^-1 (Castillo-Reyes et al.
 * (2022), Eq. A.3), with polarization 1 the x-polarization.
 *
 * @param[in]  f  Fields of both polarizations.
 * @param[out] Z  Zxx, Zxy, Zyx, Zyy.
 * @param[out] T  Tzx, Tzy.
 */
void evalMtTransfer(const MtReceiverFields *f, PetscScalar Z[MT_NUM_IMPEDANCE], PetscScalar T[MT_NUM_TIPPER]);

/**
 * @brief Derivative of one transfer-function component with respect to the
 *        fields of both polarizations at one receiver.
 *
 * With Hinv = [H1 H2]^-1, dZ = (dE - Z dH) Hinv and dT = (dHz - T dH) Hinv:
 *
 *   dZij/dEk,p = delta_ik Hinv_pj,   dZij/dHk,p = -Zik Hinv_pj,
 *   dTj/dHz,p  = Hinv_pj,            dTj/dHk,p  = -Tk Hinv_pj,
 *
 * for i, j, k in {x, y} and p the polarization. The derivatives with respect
 * to the other fields are zero.
 *
 * @note Every component depends on the fields of both polarizations, so its
 *       adjoint source has a part in each polarization.
 *
 * @param[in]  f     Fields of both polarizations.
 * @param[in]  comp  Component.
 * @param[out] d     d->field[p][RECV_*]: derivative of comp with respect to that field.
 */
void evalMtTransferDerivative(const MtReceiverFields *f, MtTransfer comp, MtReceiverFields *d);

/**
 * @brief Tells whether a transfer-function component depends on a receiver field.
 *
 * Zx* depends on Ex, Hx and Hy, Zy* on Ey, Hx and Hy, and T on Hx, Hy and Hz.
 *
 * @param[in] comp  Component.
 * @param[in] fld   Receiver field.
 *
 * @return PetscBool PETSC_TRUE when comp depends on fld.
 */
PetscBool mtTransferUsesField(MtTransfer comp, ReceiverField fld);

/**
 * @brief Standard error of a transfer-function datum with error floors.
 *
 * Impedance: max(error, floorZ sqrt(|Zxy Zyx|)), with the observed Zxy and Zyx
 * of the same receiver and frequency, or max(error, floorZ |value|) when Zxy
 * or Zyx is missing (NaN). Tipper: max(error, floorT).
 *
 * @param[in] comp    Component.
 * @param[in] value   Observed value of comp.
 * @param[in] zxy     Observed Zxy (NaN when missing).
 * @param[in] zyx     Observed Zyx (NaN when missing).
 * @param[in] error   Observed standard error of value (NaN or 0 when absent).
 * @param[in] floorZ  Relative error floor of the impedance.
 * @param[in] floorT  Absolute error floor of the tipper.
 *
 * @return PetscReal Standard error of the datum.
 */
PetscReal mtStandardError(MtTransfer comp, PetscScalar value, PetscScalar zxy, PetscScalar zyx, PetscReal error, PetscReal floorZ,
                          PetscReal floorT);

#endif /* MT_TRANSFER_H */
