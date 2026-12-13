/*
 * Filename: inversion_internal.h
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-05-20
 *
 * Description:
 * Cross-file prototypes for the inversion kernel that are not part of
 * the public API exposed via include/inversion.h.
 */

/*
 * Notes:
 * Prototypes shared by the inversion translation units only
 * (inversion.c, inversion_csem.c, inversion_mt.c, inversion_io.c,
 * inversion_jacobian.c, inversion_posterior.c, inversion_smoother.c).
 */

#ifndef INVERSION_INTERNAL_H
#define INVERSION_INTERNAL_H

#include <petsc.h>

#include "inversion.h"

/**
 * @brief Builds the persistent 0/1 mask used to freeze fixed cells.
 *
 * Defined in src/inversion_smoother.c. The mask Vec is consumed by
 * inversionObjGrad to zero gradient entries at fixed (held-constant) cells;
 * every value of a fixed cell is 0.
 *
 * @param[in]  graph               Neighbor graph describing cell adjacency.
 * @param[in]  dmInversion         DM for the inversion (per-cell) field.
 * @param[in]  grid                Finite-element grid descriptor.
 * @param[out] maskGlobal          Global 0/1 mask Vec.
 * @param[out] maskLocal           Ghosted local counterpart of the mask.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode buildNotFixedMask(const NeighborGraph *graph, DM dmInversion, const Grid *grid, Vec *maskGlobal, Vec *maskLocal);

/**
 * @brief Clones the topology of @p dm with one scalar dof per cell.
 *
 * Registers a 1-component PetscFV as field 0 so cell data can be written to VTU.
 *
 * @param[in]  dm     DMPlex whose topology is cloned.
 * @param[out] cellDm 1-dof/cell DM.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode createCellScalarDm(DM dm, DM *cellDm);

/**
 * @brief Clones the topology of @p dm with @p numComponents dofs per cell.
 *
 * @param[in]  dm             DMPlex whose topology is cloned.
 * @param[in]  numComponents  Values per cell.
 * @param[out] cellDm         numComponents-dof/cell DM.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode createCellDm(DM dm, PetscInt numComponents, DM *cellDm);

/** @brief Relative tolerance of sigma_x = sigma_y (= sigma_z) in the starting model. */
#define IM_ISOTROPY_RTOL 1e-12

/** @brief Model parameters per cell: 1, or 2 with IM_VTI. */
static inline PetscInt imModelComponents(const ImParams *p) {
  return (p->anisotropy == IM_VTI) ? 2 : 1;
}

/**
 * @brief Writes the final inversion results to HDF5.
 *
 * Defined in src/inversion_io.c. Dumps the recovered model, the per-iteration RMS
 * history, and provenance attributes. Called once at the end of
 * runInversion.
 *
 * @param[in] imParams       Inversion parameters / provenance.
 * @param[in] problem        Inversion problem (simulation type, data component names).
 * @param[in] dmConductivity  DM for the per-cell conductivity field.
 * @param[in] conductivity    Recovered conductivity Vec.
 * @param[in] X               Recovered log-perturbation / model Vec.
 * @param[in] cellIndex       Bundle cell index of every local cell; conductivity
 *                            and log_perturbation are written in the bundle cell order.
 * @param[in] allRms          Array of per-evaluation RMS values.
 * @param[in] numIters        Accepted L-BFGS steps (the "iteration" count a
 *                            user sees in the optimizer table).
 * @param[in] numEvals        Objective-gradient evaluations, i.e. the number of
 *                            entries in @p allRms. Exceeds @p numIters by the
 *                            line-search trials that were rejected, so the RMS
 *                            history it indexes is not monotone.
 * @param[in] reasonStr       Human-readable convergence/stop reason.
 * @param[in] gradNorms       ||g|| per accepted iteration (entry 0 = starting model).
 * @param[in] numGradNorms    Entries in @p gradNorms: accepted steps + 1.
 * @param[in] dPre            Predicted data of the recovered model, component-major
 *                            numComponents x numFreqs x numReceivers (read on rank 0 only).
 * @param[in] numReceivers    Number of receivers.
 * @param[in] rmsPre          Data RMS of @p dPre.
 * @param[in] hessDiag        Gauss-Newton diagonal of the L-BFGS preconditioner, written as
 *                            hessian_diagonal in the bundle cell order; NULL for none.
 *                            With -im_anisotropy vti, log_perturbation and hessian_diagonal
 *                            hold 2 values per cell (block size 2).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode writeInversionResults(const ImParams *imParams, const InversionProblem *problem, DM dmConductivity, Vec conductivity, Vec X,
                                     IS cellIndex, const PetscReal *allRms, PetscInt numIters, PetscInt numEvals, const char *reasonStr,
                                     const PetscReal *gradNorms, PetscInt numGradNorms, const PetscScalar *dPre, PetscInt numReceivers,
                                     PetscReal rmsPre, Vec hessDiag);

/**
 * @brief Loads /log_perturbation of a previous inversion output into X.
 *
 * The output holds bs values per cell in the bundle cell order
 * (writeInversionResults); the run that wrote it used the same bundle and
 * the same -im_anisotropy.
 *
 * @param[in]     file       Inversion output (HDF5).
 * @param[in]     cellIndex  Bundle cell index of every local cell.
 * @param[in]     bs         Values per cell (imModelComponents).
 * @param[in,out] X          Global Vec of the inversion DM, bs values per owned cell.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode loadRestartModel(const char *file, IS cellIndex, PetscInt bs, Vec X);

/**
 * @brief Writes the gradient check to {output_dir}/{output_filename}.h5.
 *
 * Datasets gradient_check_eps, gradient_check_fd (central difference of the
 * data misfit), gradient_check_adjoint (adjoint directional derivative),
 * gradient_check_objective_fd (central difference of the objective in X) and
 * gradient_check_objective_gradient (directional derivative of the gradient
 * passed to L-BFGS).
 *
 * @param[in] imParams       Inversion parameters (output path).
 * @param[in] problem        Inversion problem (simulation type, data component names).
 * @param[in] comm           Communicator.
 * @param[in] eps            Step sizes (rank 0).
 * @param[in] fd             Central differences of the data misfit (rank 0).
 * @param[in] adjoint        Adjoint directional derivative, repeated per step (rank 0).
 * @param[in] fdObjective    Central differences of the objective in X (rank 0).
 * @param[in] gradObjective  Directional derivative of the L-BFGS gradient, repeated per step (rank 0).
 * @param[in] n              Number of steps.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode writeGradientCheck(const ImParams *imParams, const InversionProblem *problem, MPI_Comm comm, const PetscReal *eps,
                                  const PetscReal *fd, const PetscReal *adjoint, const PetscReal *fdObjective,
                                  const PetscReal *gradObjective, PetscInt n);

/**
 * @brief Reads the /observed dataset name of numFreqs x numReceivers when it exists.
 *
 * Complex values are the {r, i} compound of float64; real values are float64.
 * Read on rank 0 and broadcast. Fails if the shape is not numFreqs x
 * numReceivers.
 *
 * @param[in]  file          Observed data file.
 * @param[in]  name          Dataset name under /observed.
 * @param[in]  numFreqs      Number of frequencies (rows).
 * @param[in]  numReceivers  Number of receivers (columns).
 * @param[in]  isComplex     PETSC_TRUE for PetscScalar values, PETSC_FALSE for PetscReal values.
 * @param[out] values        numFreqs x numReceivers values; unchanged when the dataset is absent.
 * @param[out] found         PETSC_TRUE when the dataset exists, on every rank.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode readObservedDataset(const char *file, const char *name, PetscInt numFreqs, PetscInt numReceivers, PetscBool isComplex,
                                   void *values, PetscBool *found);

/**
 * @brief Misfit term of one weighted complex residual and its adjoint factor.
 *
 * With t = |W (dObs - d)|: rho = t^2 for c <= 0 or t <= c, and
 * rho = 2 c t - c^2 for t > c (Huber). psi = rho'(t) / (2 t) multiplies the
 * L2 adjoint source W^2 conj(dObs - d).
 *
 * @param[in]  t2   t^2.
 * @param[in]  c    Huber threshold (0 = L2).
 * @param[out] psi  Adjoint factor.
 *
 * @return rho.
 */
static inline PetscReal imMisfitTerm(PetscReal t2, PetscReal c, PetscReal *psi) {
  if (c <= 0.0 || t2 <= c * c) {
    *psi = 1.0;
    return t2;
  } else {
    const PetscReal t = PetscSqrtReal(t2);
    *psi              = c / t;
    return 2.0 * c * t - c * c;
  }
}

/**
 * @brief Probe sign of index n of frequency k: (-1)^popcount(p & n) times a
 *        fixed pseudo-random sign of (k, n).
 *
 * The probes p = 0..K-1 are rows of the Sylvester-Hadamard matrix of order K
 * with randomly signed columns; two indices have orthogonal probe sequences
 * when they differ modulo K and K is a power of two.
 *
 * @param[in] p  Probe.
 * @param[in] k  Frequency index.
 * @param[in] n  Index of a real datum in frequency k.
 *
 * @return +1 or -1.
 */
static inline PetscReal imProbeSign(PetscInt p, PetscInt k, PetscInt n) {
  uint64_t z    = (((uint64_t)k << 32) ^ (uint64_t)n) + 0x9E3779B97F4A7C15ULL;
  unsigned bits = 0;

  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z ^= z >> 31;
  bits = (unsigned)(z >> 63);
  for (uint64_t m = (uint64_t)(p & n); m; m &= m - 1) bits ^= 1u;
  return bits ? -1.0 : 1.0;
}

/**
 * @brief Adjoint-source factor a of one datum.
 *
 * a = psi W^2 conj(dObs - d); under probe c->probe > 0, a = W z with
 * z = s(2 j) + i s(2 j + 1), s = imProbeSign(c->probe - 1, k, .).
 *
 * @param[in] c      Inversion context.
 * @param[in] k      Frequency index.
 * @param[in] j      Index of the datum in frequency k (component x receivers + receiver).
 * @param[in] w      Weight W.
 * @param[in] psi    Misfit factor (imMisfitTerm).
 * @param[in] resid  dObs - d.
 *
 * @return a.
 */
static inline PetscScalar imAdjointFactor(const InversionContext *c, PetscInt k, PetscInt j, PetscReal w, PetscReal psi,
                                          PetscScalar resid) {
  if (c->probe > 0) return w * (imProbeSign(c->probe - 1, k, 2 * j) + PETSC_i * imProbeSign(c->probe - 1, k, 2 * j + 1));
  return psi * w * w * PetscConj(resid);
}

/** @brief Relative tolerance of the receiver basis of the adjoint sources (computeJacobian). */
#define IM_JACOBIAN_BASIS_RTOL 1e-8

/**
 * @brief Jacobian of the data with respect to the model parameters.
 *
 * T[m][j] = W_j d d_j / d m with m the log(rho) of a cell (or its log(rho_h)
 * and log(rho_v) with IM_VTI) and j = (i numFreqs + k) numReceivers + r the
 * complex datum of component i, frequency k and receiver r, the layout of
 * predicted_<component>. Rows of fixed cells and columns of missing data are
 * 0. The weighted residuals W Re(dObs - d) and W Im(dObs - d) have the real
 * Jacobian rows Re(T[:][j])^T and Im(T[:][j])^T.
 */
typedef struct {
  Mat            T;            /**< numParams x numData (MATDENSE), rows distributed as the global Vec of dmInversion. */
  PetscInt       numData;      /**< Complex data: components x frequencies x receivers. */
  PetscReal     *W;            /**< Weight W_j of every column, on every rank (0 for missing data). */
  PetscInt       numSolves;    /**< Adjoint solves: basis vectors summed over receivers and frequencies. */
  PetscInt       maxBasis;     /**< Most basis vectors of one receiver and frequency. */
  PetscReal      memory;       /**< Estimated memory per rank, max over ranks (bytes). */
  PetscLogDouble tSensitivity; /**< Products of the adjoint solutions with the forward solutions (s). */
} ImJacobian;

/**
 * @brief Memory of computeJacobian on the largest rank.
 *
 * Defined in src/inversion_jacobian.c. T (local parameters x complex data),
 * M_e x of the largest frequency, the closure indices, the adjoint sources and
 * their coefficients, two blocks of -im_jacobian_batch solutions and, with
 * -im_jacobian_write, two copies of T. Fails when it exceeds
 * -im_jacobian_memory.
 *
 * @param[in]  c        Inversion context.
 * @param[out] numData  Complex data (columns of T).
 * @param[out] bytes    Largest memory of a rank.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode checkJacobianMemory(InversionContext *c, PetscInt *numData, PetscReal *bytes);

/**
 * @brief Jacobian of the data at the conductivity of the context.
 *
 * Defined in src/inversion_jacobian.c. Per frequency, the forward solutions
 * of every entry, the derivatives of the data functional at the receivers and
 * M_e x per cell; per receiver, an orthonormal basis g_b of the adjoint
 * sources of its data (IM_JACOBIAN_BASIS_RTOL) and the adjoint solutions
 * lambda_b = A^-1 Q^T g_b, -im_jacobian_batch per solve. Then
 * d d_j / d sigma_e = i omega mu sum_col sum_b c_jb lambda_b^T M_e x_col,
 * with c_jb the coefficients of the adjoint source of datum j in the basis,
 * and d / d log(rho) = -sigma d / d sigma. Fails before the solves when the
 * estimated memory of a rank exceeds -im_jacobian_memory (checkJacobianMemory).
 * The forward solutions also give the predicted data and their RMS. With
 * teams, each team computes the columns of its tasks and the columns
 * of every team are added to T and the predicted data of team 0.
 *
 * @param[in,out] c     Inversion context (conductivity holds the model).
 * @param[out]    J     The Jacobian (destroyJacobian frees it); complete in team 0.
 * @param[out]    dPre  Predicted data, numComponents x numFreqs x numReceivers, on rank 0 (NULL elsewhere; caller frees).
 * @param[out]    rms   Data RMS of dPre.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode computeJacobian(InversionContext *c, ImJacobian *J, PetscScalar **dPre, PetscReal *rms);

/**
 * @brief Exact sensitivity s_m = sum_j |T[m][j]|^2, the diagonal of the Gauss-Newton Hessian of the weighted data.
 *
 * Defined in src/inversion_jacobian.c.
 *
 * @param[in]  J  Jacobian.
 * @param[out] s  Global Vec of dmInversion.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode jacobianSensitivity(const ImJacobian *J, Vec s);

/**
 * @brief Frees the Jacobian.
 *
 * Defined in src/inversion_jacobian.c.
 *
 * @param[in,out] J  Jacobian.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode destroyJacobian(ImJacobian *J);

/**
 * @brief Prints the "Jacobian" section of the run report.
 *
 * Defined in src/inversion_jacobian.c.
 *
 * @param[in] c  Inversion context.
 * @param[in] J  Jacobian.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logJacobian(const InversionContext *c, const ImJacobian *J);

/**
 * @brief In-place sum over the ranks with the same result on every rank (reduce on rank 0, then broadcast).
 *
 * Defined in src/inversion_jacobian.c.
 *
 * @param[in,out] buf    Values.
 * @param[in]     count  Number of values.
 * @param[in]     type   MPI type (MPIU_REAL or MPIU_SCALAR).
 * @param[in]     comm   Communicator.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode allreduceIdentical(void *buf, PetscInt count, MPI_Datatype type, MPI_Comm comm);

/**
 * @brief Sums real values over the teams (peers communicator of teams.h); no-op with one team.
 *
 * Defined in src/inversion.c. Collective on the peers communicator.
 *
 * @param[in,out] v  Values of this team on input, sums over the teams on output.
 * @param[in]     n  Number of values.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode sumOverTeams(PetscReal v[], PetscInt n);

/**
 * @brief Sums the predicted data of every team into rank 0 of team 0 (leaders communicator); no-op with one team.
 *
 * Defined in src/inversion.c.
 *
 * @param[in]     c     Inversion context.
 * @param[in,out] dPre  Predicted data, numComponents x numFreqs x numReceivers, zero outside the entries of the team
 *                      (rank 0 of every team; NULL elsewhere); the sum in team 0 on output.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode reducePrediction(const InversionContext *c, PetscScalar *dPre);

/**
 * @brief Starts a round over the tasks: every task is run once by one team.
 *
 * Defined in src/inversion.c. PETGEM_SCHEDULE_STATIC: the tasks owned by the
 * team, in index order. PETGEM_SCHEDULE_DYNAMIC: the tasks in decreasing
 * cost, each taken by the next team that asks the shared counter; the round
 * starts with a barrier of the team leaders. Every rank of every team calls
 * it, then nextTask until it returns -1.
 *
 * @param[in,out] c  Inversion context; taskTime is zeroed.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode beginTaskRound(InversionContext *c);

/**
 * @brief Next task of the round for this team, the same on every rank of the team.
 *
 * Defined in src/inversion.c.
 *
 * @param[in,out] c  Inversion context.
 * @param[out]    t  Task index, -1 at the end of the round.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode nextTask(InversionContext *c, PetscInt *t);

/** @brief Bytes per GiB. */
#define IM_GIB 1073741824.0

/** @brief Columns per block of the randomized eigendecomposition of the posterior. */
#define IM_POSTERIOR_BLOCK 32
/** @brief Ritz values below -im_posterior_tol that stop the eigendecomposition. */
#define IM_POSTERIOR_OVERSAMPLE 10
/** @brief Power iterations per block. */
#define IM_POSTERIOR_POWER 1
/** @brief Norm, relative to the norm before orthogonalization, below which a new basis vector is dropped. */
#define IM_POSTERIOR_DROP_RTOL 1e-10
/** @brief Seed of the random blocks. */
#define IM_POSTERIOR_SEED 20261209

/**
 * @brief Linearized posterior of the regularized problem (-im_posterior).
 */
typedef struct {
  PetscInt       numData;      /**< Real data rows n (2 x complex data). */
  PetscReal      precision;    /**< N_d / N: C_X^-1 = precision (lambda I + lambda_a A) per cell. */
  PetscInt       rank;         /**< Eigenpairs kept. */
  PetscReal     *eigenvalues;  /**< Eigenvalues of K = J C_m J^T, descending. */
  PetscInt       numInformed;  /**< Eigenvalues above 1. */
  PetscInt       numProducts;  /**< Products with K of the eigendecomposition. */
  PetscInt       rankLimit;    /**< Largest basis: -im_posterior_rank, or with 0 the largest that fits -im_jacobian_memory on rank 0. */
  PetscBool      converged;    /**< IM_POSTERIOR_OVERSAMPLE Ritz values below -im_posterior_tol, or the range of K exhausted. */
  PetscReal      memory;       /**< Estimated memory per rank, max over ranks (bytes). */
  Vec            priorStd;     /**< Prior standard deviation of log10(rho) (global Vec of dmInversion). */
  Vec            posteriorStd; /**< Posterior standard deviation of log10(rho). */
  Mat            modes;        /**< w_i / sqrt(theta_i) in log10(rho), numParams x -im_posterior_modes (MATDENSE), or NULL. */
  Mat            psf;          /**< Point-spread functions, numParams x numPsfPoints nc (MATDENSE), or NULL. */
  PetscInt       psfCells[IM_MAX_PSF_POINTS]; /**< Bundle cell index of every -im_posterior_psf point. */
  PetscReal      checkEigen;                  /**< -im_posterior_check: max |error| of the eigenvalues / the largest; -1 without. */
  PetscReal      checkStd;                    /**< -im_posterior_check: max |error| of the posterior std / max prior std. */
  PetscReal      checkPsf;                    /**< -im_posterior_check: max |error| of the PSFs / their largest value; -1 without PSFs. */
  PetscLogDouble tEigen;                      /**< Eigendecomposition (s). */
  PetscLogDouble tProducts;                   /**< Posterior products (s). */
  PetscLogDouble tCheck;                      /**< Dense check (s). */
} ImPosterior;

/**
 * @brief Linearized posterior of the regularized problem at the model of the Jacobian.
 *
 * Defined in src/inversion_posterior.c. The prior is the regularization of the
 * objective, C_X^-1 = (N_d / N)(lambda I + lambda_a A), mapped to log(rho) by
 * L = S^2 M: C_m = L C_X L^T. K = J C_m J^T is decomposed in data space by
 * randomized subspace iteration (IM_POSTERIOR_BLOCK columns per block,
 * IM_POSTERIOR_POWER power iterations) until IM_POSTERIOR_OVERSAMPLE Ritz
 * values fall below -im_posterior_tol or the rank limit is reached. With
 * g_i = J^T u_i and w_i = C_m g_i, the posterior covariance is
 * C_m - sum w_i w_i^T / (1 + theta_i) and the point-spread function of value a
 * of cell c is column (c, a) of the resolution C_m J^T (I + K)^-1 J =
 * sum w_i g_i^T / (1 + theta_i). Fails when the estimated memory of a rank,
 * with the Jacobian, exceeds -im_jacobian_memory or a PSF point lies in a
 * fixed cell; runJacobian runs the same checks before the forward solves
 * (checkPosteriorInputs).
 *
 * @param[in,out] c  Inversion context.
 * @param[in]     J  Jacobian.
 * @param[out]    P  Posterior (destroyPosterior frees it).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode computePosterior(InversionContext *c, const ImJacobian *J, ImPosterior *P);

/**
 * @brief Checks the inputs of computePosterior before the Jacobian is computed.
 *
 * Defined in src/inversion_posterior.c. Locates the -im_posterior_psf points
 * (a point in a fixed cell fails) and checks the memory of the posterior with
 * the Jacobian against -im_jacobian_memory, as computePosterior does.
 *
 * @param[in] c               Inversion context.
 * @param[in] numData         Complex data of the Jacobian (checkJacobianMemory).
 * @param[in] jacobianMemory  Memory of the Jacobian on the largest rank (checkJacobianMemory).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode checkPosteriorInputs(InversionContext *c, PetscInt numData, PetscReal jacobianMemory);

/**
 * @brief Prints the "Posterior" section of the run report.
 *
 * Defined in src/inversion_posterior.c.
 *
 * @param[in] c  Inversion context.
 * @param[in] J  Jacobian.
 * @param[in] P  Posterior.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logPosterior(const InversionContext *c, const ImJacobian *J, const ImPosterior *P);

/**
 * @brief Frees the posterior.
 *
 * Defined in src/inversion_posterior.c.
 *
 * @param[in,out] P  Posterior.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode destroyPosterior(ImPosterior *P);

/**
 * @brief Refills Ms and, with a provider refill, the right-hand sides for c->conductivity.
 *
 * Defined in src/inversion.c.
 *
 * @param[in,out] c  Inversion context.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode refillOperatorData(InversionContext *c);

/**
 * @brief Forward solutions of frequency entry k into c->X and their fields at the receivers into c->recv.
 *
 * Defined in src/inversion.c.
 *
 * @param[in,out] c  Inversion context.
 * @param[in]     k  Frequency index.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode forwardFrequency(InversionContext *c, PetscInt k);

/**
 * @brief Misfit and predicted data of frequency entry k at the fields of forwardFrequency.
 *
 * Defined in src/inversion.c. Adds the sum of the squared weighted residuals
 * of the entry to chi2 and copies its predicted components to dPre on rank 0.
 *
 * @param[in,out] c       Inversion context (c->dPre holds the last component).
 * @param[in]     k       Frequency index.
 * @param[in]     toZero  Scatter of c->dPre to rank 0 (VecScatterCreateToZero).
 * @param[in]     preAll  Target of toZero.
 * @param[in,out] dPre    Predicted data, numComponents x numFreqs x numReceivers, on rank 0 (NULL elsewhere).
 * @param[in,out] chi2    Running sum of the squared weighted residuals.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode collectPrediction(InversionContext *c, PetscInt k, VecScatter toZero, Vec preAll, PetscScalar *dPre, PetscReal *chi2);

/**
 * @brief Solves a block of right-hand sides with ksp and records its time, iterations and failure reason.
 *
 * Defined in src/inversion.c.
 *
 * @param[in,out] c    Inversion context.
 * @param[in]     ksp  Solver.
 * @param[in]     rhs  Right-hand sides, one per column.
 * @param[out]    sol  Solutions.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode solveRhsBlock(InversionContext *c, KSP ksp, Mat rhs, Mat sol);

/**
 * @brief Writes one VTU piece per rank and the master .pvtu of per-cell fields of the owned cells.
 *
 * Defined in src/inversion_io.c. Files {dir}/{stem}_rRRRR.vtu and {dir}/{stem}.pvtu.
 *
 * @param[in] ctx        Inversion context (DM and owned cells).
 * @param[in] dir        Output directory (exists).
 * @param[in] stem       File stem.
 * @param[in] numFields  Number of fields.
 * @param[in] names      Field names.
 * @param[in] values     Field values per owned cell.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode writeCellFieldsVtu(const InversionContext *ctx, const char *dir, const char *stem, PetscInt numFields,
                                  const char *const names[], const PetscReal *const values[]);

/**
 * @brief Writes the Jacobian products to {output_dir}/{output_filename}.h5.
 *
 * Defined in src/inversion_io.c. conductivity, log_perturbation and
 * sensitivity (jacobianSensitivity) in the bundle cell order, predicted_<component>,
 * jacobian (numCells x bs numData complex values in the bundle cell order, bs values per cell)
 * with -im_jacobian_write, the check of -im_jacobian_check, and the posterior products.
 *
 * @param[in] c              Inversion context.
 * @param[in] J              Jacobian.
 * @param[in] X              Model.
 * @param[in] sensitivity    Sensitivity (global Vec of dmInversion).
 * @param[in] dPre           Predicted data of the model (rank 0), as in writeInversionResults.
 * @param[in] rmsPre         Data RMS of dPre.
 * @param[in] adjointError   Relative error of J against the adjoint gradient (check); negative without check.
 * @param[in] eps            Step sizes of the check (rank 0).
 * @param[in] fdError        Relative error of J v against central differences per step (rank 0).
 * @param[in] numSteps       Number of steps; 0 without check.
 * @param[in] post           Posterior, or NULL.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode writeJacobianResults(const InversionContext *c, const ImJacobian *J, Vec X, Vec sensitivity, const PetscScalar *dPre,
                                    PetscReal rmsPre, PetscReal adjointError, const PetscReal *eps, const PetscReal *fdError,
                                    PetscInt numSteps, const ImPosterior *post);

/**
 * @brief Prints the "Inversion parameters" section of the run report.
 *
 * L-BFGS settings, stopping criteria, data components, data errors, fixed
 * materials, snapshot interval and gradient check.
 *
 * @param[in] imParams    Inversion parameters.
 * @param[in] components  Fitted data components, comma-separated.
 * @param[in] errorKey    Label of the data-error row.
 * @param[in] errorValue  Value of the data-error row.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logInversionParameters(const ImParams *imParams, const char *components, const char *errorKey, const char *errorValue);

#endif /* INVERSION_INTERNAL_H */
