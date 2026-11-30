/*
 * Filename: mt_transfer.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-11-26
 *
 * Description:
 * MT transfer functions at a receiver: impedance, tipper, their derivatives
 * with respect to the fields of both polarizations, and the standard error
 * of a datum with error floors.
 */

/* PETSc libraries */
#include <petsc.h>

/* PETGEM functions */
#include "mt.h"
#include "mt_transfer.h"
#include "receiver_interp.h"

/**
 * @brief Inverse of the 2x2 matrix [H1 H2] of the horizontal magnetic fields.
 *
 * Hinv[p][j], p the polarization and j the horizontal component;
 * Z = E Hinv with E = [E1 E2].
 *
 * @param[in]  f     Fields of both polarizations.
 * @param[out] Hinv  [H1 H2]^-1.
 */
static void invertHorizontalH(const MtReceiverFields *f, PetscScalar Hinv[MT_NUM_POLARIZATIONS][2]) {
  const PetscScalar H1x = f->field[0][RECV_HX], H1y = f->field[0][RECV_HY];
  const PetscScalar H2x = f->field[1][RECV_HX], H2y = f->field[1][RECV_HY];
  const PetscScalar det = H1x * H2y - H2x * H1y;

  Hinv[0][0] = H2y / det;
  Hinv[0][1] = -H2x / det;
  Hinv[1][0] = -H1y / det;
  Hinv[1][1] = H1x / det;
}

const char *const mtTransferNames[MT_NUM_TRANSFER] = {"Zxx", "Zxy", "Zyx", "Zyy", "Tzx", "Tzy"};

/**
 * @brief Impedance and tipper at one receiver.
 *
 * [H1 H2]^-1 = [H2y -H2x; -H1y H1x] / det.
 */
void evalMtTransfer(const MtReceiverFields *f, PetscScalar Z[MT_NUM_IMPEDANCE], PetscScalar T[MT_NUM_TIPPER]) {
  const PetscScalar E1x = f->field[0][RECV_EX], E1y = f->field[0][RECV_EY];
  const PetscScalar H1x = f->field[0][RECV_HX], H1y = f->field[0][RECV_HY], H1z = f->field[0][RECV_HZ];
  const PetscScalar E2x = f->field[1][RECV_EX], E2y = f->field[1][RECV_EY];
  const PetscScalar H2x = f->field[1][RECV_HX], H2y = f->field[1][RECV_HY], H2z = f->field[1][RECV_HZ];
  const PetscScalar det = H1x * H2y - H2x * H1y;

  Z[0] = (E1x * H2y - E2x * H1y) / det;
  Z[1] = (E2x * H1x - E1x * H2x) / det;
  Z[2] = (E1y * H2y - E2y * H1y) / det;
  Z[3] = (E2y * H1x - E1y * H2x) / det;
  T[0] = (H1z * H2y - H2z * H1y) / det;
  T[1] = (H2z * H1x - H1z * H2x) / det;
}

/**
 * @brief Derivative of one transfer-function component with respect to the
 *        fields of both polarizations at one receiver.
 *
 * Row i and column j of Z (comp = 2 i + j) or column j of T; the coefficient
 * of the horizontal magnetic field k is -Z_ik or -T_k.
 */
void evalMtTransferDerivative(const MtReceiverFields *f, MtTransfer comp, MtReceiverFields *d) {
  PetscScalar Hinv[MT_NUM_POLARIZATIONS][2], Z[MT_NUM_IMPEDANCE], T[MT_NUM_TIPPER], row[2];
  PetscInt    j;

  invertHorizontalH(f, Hinv);
  evalMtTransfer(f, Z, T);
  for (PetscInt p = 0; p < MT_NUM_POLARIZATIONS; p++)
    for (PetscInt fld = 0; fld < NUM_RECEIVER_FIELDS; fld++) d->field[p][fld] = 0.0;

  if (comp < MT_TZX) {
    const PetscInt i = comp / 2;
    j                = comp % 2;
    row[0]           = Z[2 * i];
    row[1]           = Z[2 * i + 1];
    for (PetscInt p = 0; p < MT_NUM_POLARIZATIONS; p++) d->field[p][RECV_EX + i] = Hinv[p][j];
  } else {
    j      = comp - MT_TZX;
    row[0] = T[0];
    row[1] = T[1];
    for (PetscInt p = 0; p < MT_NUM_POLARIZATIONS; p++) d->field[p][RECV_HZ] = Hinv[p][j];
  }
  for (PetscInt p = 0; p < MT_NUM_POLARIZATIONS; p++) {
    d->field[p][RECV_HX] = -row[0] * Hinv[p][j];
    d->field[p][RECV_HY] = -row[1] * Hinv[p][j];
  }
}

/**
 * @brief Tells whether a transfer-function component depends on a receiver field.
 */
PetscBool mtTransferUsesField(MtTransfer comp, ReceiverField fld) {
  if (fld == RECV_HX || fld == RECV_HY) return PETSC_TRUE;
  if (comp == MT_ZXX || comp == MT_ZXY) return (PetscBool)(fld == RECV_EX);
  if (comp == MT_ZYX || comp == MT_ZYY) return (PetscBool)(fld == RECV_EY);
  return (PetscBool)(fld == RECV_HZ);
}

/**
 * @brief Standard error of a transfer-function datum with error floors.
 */
PetscReal mtStandardError(MtTransfer comp, PetscScalar value, PetscScalar zxy, PetscScalar zyx, PetscReal error, PetscReal floorZ,
                          PetscReal floorT) {
  const PetscReal err = PetscIsNanReal(error) ? 0.0 : error;
  PetscReal       ref;

  if (comp >= MT_TZX) return PetscMax(err, floorT);
  if (PetscIsNanReal(PetscRealPart(zxy)) || PetscIsNanReal(PetscImaginaryPart(zxy)) || PetscIsNanReal(PetscRealPart(zyx)) ||
      PetscIsNanReal(PetscImaginaryPart(zyx)))
    ref = PetscAbsScalar(value);
  else
    ref = PetscSqrtReal(PetscAbsScalar(zxy) * PetscAbsScalar(zyx));
  return PetscMax(err, floorZ * ref);
}
