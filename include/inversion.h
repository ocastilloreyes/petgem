/*
 * Filename: inversion.h
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-05-20
 *
 * Description:
 * Data structures and function prototypes of the inversion core: the
 * L-BFGS driver with its extension points (right-hand-side provider and data
 * functional), the smoothing graph, and the CSEM inverse kernel (im.csem).
 */

#ifndef INVERSION_H
#define INVERSION_H

#include <petsc.h>
#include <petscdmplex.h>
#include <petscksp.h>

#include "constants.h"
#include "csem.h"
#include "csem_primary.h"
#include "fem.h"
#include "grid.h"
#include "teams.h"
#include "io.h"
#include "receiver_interp.h"
#include "tasks.h"

/** @brief simulation_type tag of im.csem products. */
#define PETGEM_SIM_IM "im.csem"

/** @brief Max number of step sizes of the gradient check. */
#define IM_MAX_GRADIENT_CHECK_STEPS 8

/** @brief Max number of points of -im_posterior_psf. */
#define IM_MAX_PSF_POINTS 16

/**
 * @brief Inversion source: one transmitter at one frequency.
 *
 * set holds the records of the transmitter (one right-hand side); entries of
 * the same transmitter at different frequencies share its geometry.
 */
typedef struct {
  PetscReal     freq;        /**< Frequency (Hz). */
  PetscInt      transmitter; /**< 0-based transmitter id of the bundle rows. */
  CsemSourceSet set;         /**< The transmitter: numSources = 1, one or more records. */
} ImCsemSource;

/**
 * @brief Data component fitted by the inversion.
 *
 * Ex..Hz are field components at the receivers; Zij = Ei / Hj is the ratio
 * of two of them for the same source. Names (imDataComponentNames) are the
 * dataset suffixes of /observed/\<name\> and predicted_\<name\>.
 */
typedef enum {
  IM_DATA_EX,
  IM_DATA_EY,
  IM_DATA_EZ,
  IM_DATA_HX,
  IM_DATA_HY,
  IM_DATA_HZ,
  IM_DATA_ZXX,
  IM_DATA_ZXY,
  IM_DATA_ZYX,
  IM_DATA_ZYY,
  IM_NUM_DATA_COMPONENTS
} ImDataComponent;

/** @brief Dataset names of the data components, indexed by ImDataComponent. */
extern const char *const imDataComponentNames[IM_NUM_DATA_COMPONENTS];

/**
 * @brief Receiver fields of a data component.
 *
 * @param[in]  comp         Data component.
 * @param[out] numerator    Field of a linear component, or Ei of Zij.
 * @param[out] denominator  Hj of Zij, or NUM_RECEIVER_FIELDS for a linear component.
 */
void imDataComponentFields(ImDataComponent comp, ReceiverField *numerator, ReceiverField *denominator);

/**
 * @brief Observed-data source mode for the inverse kernel.
 *
 * Selects which schema loadObservedDataset() reads the [numFreqs x
 * numReceivers] data of each component from:
 *
 *  - OBS_EXTERNAL : the bundle's /observed/\<component\> compound-complex
 *                   datasets (the post-noise external observed data; default).
 *  - OBS_FM_NATIVE: an fm.csem responses HDF5 file's native per-source
 *                   /sources/src{k}/fields/{Ex..Hz} Vecs (source k -> frequency
 *                   row k), from which ratio components are formed.
 */
typedef enum { OBS_EXTERNAL = 0, OBS_FM_NATIVE = 1 } ObservedDataMode;

/**
 * @brief Model parameters per cell.
 *
 *  - IM_ISOTROPIC: log(rho), with sigma_x = sigma_y = sigma_z.
 *  - IM_VTI      : log(rho_h) and log(rho_v), with sigma_x = sigma_y = 1 / rho_h
 *                  and sigma_z = 1 / rho_v.
 */
typedef enum { IM_ISOTROPIC = 0, IM_VTI = 1 } ImAnisotropy;

/**
 * @brief Inversion parameters (read from the PETSc options database).
 */
typedef struct {
  /** Common parameters (input bundle, output paths, basis order), parsed by readPetgemParams(). */
  PetgemParams common;

  PetscInt  maxIter;     /**< Max L-BFGS iterations. */
  PetscInt  lbfgsMemory; /**< L-BFGS M parameter. */
  PetscReal lambda;      /**< Tikhonov factor. */

  /** Model parameters per cell (ImAnisotropy) and, with IM_VTI, the weight of lambda_a ||X_h - X_v||^2 / N. */
  ImAnisotropy anisotropy;       /**< -im_anisotropy. */
  PetscReal    lambdaAnisotropy; /**< -im_lambda_anisotropy (lambda_a). */

  PetscReal errorLevel; /**< Relative data error. */
  PetscReal huber;      /**< Huber threshold of the weighted residual modulus (0 = L2 misfit). */
  PetscReal gtol;       /**< Gradient convergence tolerance. */
  PetscReal rmsTol;     /**< RMS early-stop (<=0 off). */

  /** RMS-plateau early stop (src/lbfgs.c). */
  PetscReal rmsRelTol;      /**< Relative RMS-improvement threshold (0 = off). */
  PetscInt  rmsStallWindow; /**< Consecutive stalled iterations before stopping. */

  /** L-BFGS preconditioner H0 = gamma (D + 2 lambda / N)^-p, D the probe estimate of the Gauss-Newton
   *  diagonal of the data term; IM_VTI: 2x2 cell blocks (B + 2 (lambda I + lambda_a A) / N)^-p. */
  PetscInt  precondProbes;  /**< Probes per estimate (0 = no preconditioner). */
  PetscReal precondPower;   /**< Exponent p. */
  PetscInt  precondRefresh; /**< L-BFGS iterations between estimates (0 = one estimate at the starting model). */

  /** Fixed material IDs: cells whose materialId matches one of these values
   *  are excluded from gradient smoothing (treated as self-referencing).
   *  Defaults come from the bundle's /im_meta/fixed_materials dataset
   *  (written by the preprocess from sigmas.txt's `fixed` column);
   *  -im_fixed_materials on the CLI is an override. */
  PetscInt numFixedMaterials;                      /**< Number of fixed IDs. */
  PetscInt fixedMaterials[IM_MAX_FIXED_MATERIALS]; /**< Fixed material ID list. */

  /** @{ Provenance flags: PETSC_TRUE iff the field was set on the CLI, so the
   *  bundle reader keeps it. */
  PetscBool   errorLevelFromCli;     /**< Error level came from CLI. */
  PetscBool   fixedMaterialsFromCli; /**< Fixed materials came from CLI. */
  const char *errorLevelOrigin;      /**< "CLI", "bundle" or "default". */
  const char *fixedMaterialsOrigin;  /**< "CLI", "bundle" or "default". */
  /** @} */

  /** (frequency, transmitter) entries of the unified bundle's /sources group,
   *  in order of first appearance. Populated by setupInversionSources and
   *  freed by destroyInversionSources. */
  PetscInt      numFreqs;  /**< Number of entries. */
  ImCsemSource *imSources; /**< One source record per entry (numFreqs). */

  /** Starting model: /log_perturbation of a previous inversion output with the same bundle; empty for X = 0. */
  char restartFile[PETSC_MAX_PATH_LEN]; /**< -im_restart file (empty = none). */

  /** VTU snapshot: write the conductivity model every N accepted L-BFGS steps.
   *  0 (default) disables snapshots. Output dir is taken from -output_dir. */
  PetscInt snapshotInterval; /**< Snapshot interval (0 = disabled). */

  /** Observed-data mode, -im_observed_mode. */
  ObservedDataMode observedMode; /**< External vs fm-native source. */

  /** Path to the observed-data file. For OBS_EXTERNAL an empty string means
   *  the input bundle (common.inputFile); for OBS_FM_NATIVE it is the
   *  fm.csem responses HDF5 file. Set by -im_observed_file. */
  char observedFile[PETSC_MAX_PATH_LEN]; /**< Observed-data file (empty = bundle). */

  /** Fitted data components, from -im_data_components (default Ex). */
  PetscInt        numComponents;                      /**< Number of components. */
  ImDataComponent components[IM_NUM_DATA_COMPONENTS]; /**< Component list, no repeats. */

  /** -im_gradient_check: compare the adjoint gradient with central differences and stop. */
  PetscBool gradientCheck;                           /**< Run the gradient check instead of the inversion. */
  PetscInt  numCheckSteps;                           /**< Number of step sizes. */
  PetscReal checkSteps[IM_MAX_GRADIENT_CHECK_STEPS]; /**< Step sizes in log(rho), -im_gradient_check_eps. */

  /** -im_jacobian: Jacobian of the data at the starting (or -im_restart) model and its sensitivity, instead of the inversion. */
  PetscBool jacobian;       /**< Compute the Jacobian and stop. */
  PetscBool jacobianCheck;  /**< -im_jacobian_check: compare J with the adjoint gradient and with central differences. */
  PetscBool jacobianWrite;  /**< -im_jacobian_write: write J. */
  PetscInt  jacobianBatch;  /**< -im_jacobian_batch: adjoint right-hand sides per solve. */
  PetscReal jacobianMemory; /**< -im_jacobian_memory: memory limit per rank (GiB). */

  /** -im_posterior: linearized posterior of the regularized problem from the Jacobian. */
  PetscBool posterior;                        /**< Compute the posterior after the Jacobian. */
  PetscBool posteriorCheck;                   /**< -im_posterior_check: compare with the dense eigendecomposition. */
  PetscInt  posteriorRank;                    /**< -im_posterior_rank: most eigenpairs. */
  PetscReal posteriorTol;                     /**< -im_posterior_tol: eigenvalue below which the eigendecomposition stops. */
  PetscInt  posteriorModes;                   /**< -im_posterior_modes: leading eigenvectors written. */
  PetscInt  numPsfPoints;                     /**< Points of -im_posterior_psf. */
  PetscReal psfPoints[3 * IM_MAX_PSF_POINTS]; /**< -im_posterior_psf: x,y,z of every point. */
} ImParams;

/**
 * @brief Cell-neighbor smoothing graph in CSR format.
 *
 * Row i is owned cell i; neighbors share a vertex with it and are indexed in
 * the smoothing work vector: the overlap=1 local vector on more than one rank,
 * the owned-cell vector otherwise. Fixed cells (materialId in
 * fixedMaterials) reference only themselves and are never updated.
 */
typedef struct {
  PetscInt   numLocalCells;   /**< Number of locally owned cells. */
  PetscBool *isFixed;         /**< PETSC_TRUE for fixed-material cells. */
  PetscInt  *neighborStart;   /**< CSR row pointer, size numLocalCells+1. */
  PetscInt  *neighborList;    /**< Neighbor indices in the work vector. */
  PetscReal *neighborWeights; /**< Normalized 1/dist weights. */
  PetscReal *rowWeightSum;    /**< Sum of the 1/dist weights of each row before normalization; 1 for self-only rows. */
  DM         dmOverlap;       /**< overlap=1 1-dof/cell DM; NULL when not distributed. */
  Vec        overlapLocal;    /**< Local work vector on dmOverlap. */
  Vec        overlapGlobal;   /**< Global vector on dmOverlap (ghost exchange). */
} NeighborGraph;

/** @brief Max number of right-hand sides per frequency (the two MT polarizations). */
#define IM_MAX_RHS_COLUMNS 2

/** @brief State of an inversion run (struct InversionContext). */
typedef struct InversionContext InversionContext;

/**
 * @brief Right-hand-side provider of an inversion problem.
 *
 * setup creates c->B[k], numColumns columns per frequency, once; the core
 * destroys them. refill reassembles them for c->conductivity at every model.
 * addReceiverPrimary and addPrimaryField add a primary field to the fields at
 * the receivers and to a local solution. Optional callbacks are NULL.
 */
typedef struct {
  PetscInt numColumns;                                      /**< Right-hand sides per frequency, at most IM_MAX_RHS_COLUMNS. */
  void    *ctx;                                             /**< Provider data, passed to every callback. */
  PetscErrorCode (*setup)(void *ctx, InversionContext *c);  /**< Creates c->B[k] for every frequency. */
  PetscErrorCode (*refill)(void *ctx, InversionContext *c); /**< Reassembles c->B for c->conductivity (optional). */
  PetscErrorCode (*addReceiverPrimary)(void *ctx, InversionContext *c,
                                       PetscInt k); /**< Adds the primary field of frequency k to c->recv (optional). */
  PetscErrorCode (*addPrimaryField)(void *ctx, InversionContext *c, PetscInt k, PetscInt col,
                                    Vec xLocal); /**< Adds the primary field of frequency k, column col, to a local solution (optional). */
  PetscErrorCode (*log)(void *ctx, InversionContext *c); /**< Prints the provider section of the run report (optional). */
} InversionRhsProvider;

/**
 * @brief Data functional of an inversion problem and its adjoint source.
 *
 * phi_k = sum rho(|W (dObs - d)|) over the data of frequency k (imMisfitTerm),
 * with d a function of the fields at the receivers c->recv[col][fld] (H
 * divided by i omega mu). With adjoint, misfit adds J^T a to
 * c->adjSrc[col][fld], J the derivative of d with respect to Q_fld x_col and
 * a = psi W^2 conj(dObs - d), or the probe source of c->probe
 * (imAdjointFactor). derivative gives J itself, per datum (-im_jacobian).
 */
typedef struct {
  PetscInt           numComponents;               /**< Fitted data components. */
  const char *const *componentNames;              /**< Component names, the suffixes of predicted_<name>. */
  PetscBool          fields[NUM_RECEIVER_FIELDS]; /**< Receiver fields the data depend on. */
  void              *ctx;                         /**< Functional data, passed to every callback. */
  PetscErrorCode (*setup)(void *ctx, InversionContext *c,
                          PetscInt *numData); /**< Loads the observed data and weights; numData = 2 x the values that are not missing. */
  PetscErrorCode (*misfit)(
      void *ctx, InversionContext *c, PetscInt k, PetscBool adjoint, PetscReal *misfit,
      PetscReal
          *chi2); /**< Misfit phi_k and sum |W (dObs - d)|^2 of frequency k (summed over ranks) and, with adjoint, the adjoint source. */
  PetscErrorCode (*predicted)(void *ctx, InversionContext *c, PetscInt k, PetscInt i); /**< Component i of frequency k into c->dPre. */
  /** Derivatives d[((i n + r) numColumns + col) NUM_RECEIVER_FIELDS + fld] of datum (i, r) of frequency k with respect to
   *  c->recv[col][fld] at receiver r, and weights w[i n + r] (0 for missing data); i the component, r the local receiver
   *  (ownership of c->dPre), n the local receivers. */
  PetscErrorCode (*derivative)(void *ctx, InversionContext *c, PetscInt k, PetscScalar *d, PetscReal *w);
  PetscErrorCode (*writeAttributes)(void *ctx, PetscViewer viewer); /**< Writes the error-model attributes of the inversion output. */
} InversionDataFunctional;

/**
 * @brief Inversion problem: the physics-specific parts of an inversion run.
 */
typedef struct {
  const char             *simulationType; /**< simulation_type tag of the products. */
  const PetscReal        *frequencies;    /**< Frequencies (Hz), imParams->numFreqs entries. */
  const PetscBool        *fixedCells;     /**< Cells fixed besides the fixed materials, per local cell; NULL for none. */
  InversionRhsProvider    rhs;            /**< Right-hand-side provider. */
  InversionDataFunctional data;           /**< Data functional. */
} InversionProblem;

/**
 * @brief State of an inversion run, shared by the objective/gradient and the L-BFGS monitor.
 *
 * The workspace block is built by setupInversionWorkspace before the
 * optimization and does not depend on the iterate.
 */
struct InversionContext {
  const ImParams                      *imParams;           /**< Inversion parameters. */
  const InversionProblem              *problem;            /**< Right-hand-side provider and data functional. */
  DM                                   dm;                 /**< H(curl) DM. */
  DM                                   dmConductivity;     /**< Conductivity DM (3 dof/cell). */
  DM                                   dmInversion;        /**< Inversion DM (1 dof/cell, 2 with IM_VTI). */
  Grid                                 grid;               /**< Finite-element grid descriptor. */
  Vec                                  conductivity;       /**< Current sigma model (local). */
  Vec                                  X0;                 /**< Starting log(rho), or log(rho_h) and log(rho_v) (global). */
  Vec                                  DfDm;               /**< Gradient accumulator (local). */
  Vec                                  receivers;          /**< Serial Vec of 3·N_recv receiver coordinates. */
  const ReceiverInterpolationMatrices *Q;                  /**< Receiver-interpolation operators. */
  const NeighborGraph                 *graph;              /**< Neighbor smoothing graph. */
  IS                                   cellIndex;          /**< Bundle cell index of every local cell (PETGEM_CELL_INDEX of dm). */
  Vec                                  notFixedMaskGlobal; /**< 0 at fixed cells, 1 elsewhere (global). */
  Vec                                  notFixedMaskLocal;  /**< Same mask, local. */

  PetscReal         *allRms;       /**< RMS per evaluation. */
  PetscReal         *gradNorms;    /**< ||g|| per accepted iteration (0 = starting model). */
  PetscReal          lastRms;      /**< RMS of the last evaluation. */
  PetscReal          lastRegTerm;  /**< Tikhonov term of the last evaluation. */
  PetscInt           numEvals;     /**< Objective-gradient evaluations. */
  PetscInt           acceptedIter; /**< Accepted L-BFGS steps. */
  PetscLogDouble     tAssembly;    /**< Ms refill + A_f = K - i omega mu Ms (s). */
  PetscLogDouble     tSolver;      /**< Forward + adjoint solves (s). */
  PetscLogDouble     tTeamWait;    /**< Reductions between teams and the start of dynamic rounds (s), team 0. */
  PetscLogDouble     tOutput;      /**< VTU snapshots (s). */
  PetscLogDouble     tRow;         /**< Time of the last L-BFGS table row. */
  PetscInt           numSolves;    /**< Forward + adjoint solves, one per right-hand side. */
  PetscInt           numOperators; /**< Operators A_f formed, one preconditioner setup each. */
  KSPConvergedReason failReason;   /**< First negative converged reason, 0 if none. */
  PetscInt           kspItsMinRow; /**< Fewest KSP iterations since the last row. */
  PetscInt           kspItsMaxRow; /**< Most KSP iterations since the last row. */
  PetscInt           numSnapshots; /**< VTU snapshots written. */
  PetscInt           probe;        /**< Probe index + 1 of the adjoint sources; 0 for the data residuals. */
  Vec                hessDiag;     /**< Gauss-Newton diagonal D of the data term, last estimate (global); NULL without preconditioner. */
  Vec      h0Cross;    /**< IM_VTI: off-diagonal of the 2x2 cell blocks of H0 / gamma in value 0 of each cell (global); NULL otherwise. */
  PetscInt numPrecond; /**< Estimates of D. */
  PetscInt numPrecondSolves; /**< Forward and adjoint solves of the estimates. */

  /* Workspace */
  Quadrature3D quad3d;     /**< 3D quadrature rule. */
  PetscReal  **Me, **Ke;   /**< Elemental matrices (numDofInCell^2). */
  PetscReal  **Mv;         /**< Elemental mass matrix of sigma = diag(0, 0, 1) (IM_VTI; NULL otherwise). */
  PetscInt     numColumns; /**< Right-hand sides per frequency. */
  Mat          X, NB, NX;  /**< Forward solutions, adjoint right-hand sides, adjoint solutions, one column per right-hand side (on dm). */
  Vec          recv[IM_MAX_RHS_COLUMNS]
          [NUM_RECEIVER_FIELDS]; /**< Fields at the receivers per column, H divided by i omega mu; NULL if unused (parallel). */
  Vec          adjSrc[IM_MAX_RHS_COLUMNS][NUM_RECEIVER_FIELDS]; /**< Adjoint source per column and field (parallel, like recv). */
  Vec          dPre;                                            /**< Predicted data of one component (parallel, like recv). */
  PetscInt     numData;                                         /**< Real data count: 2 x observed values that are not missing. */
  PetscScalar *dPreEval;     /**< Predicted data of the last evaluation, layout of predictData (rank 0; NULL elsewhere). */
  PetscScalar *dPreAccepted; /**< Predicted data of the last accepted model (rank 0; NULL elsewhere). */
  PetscReal    rmsAccepted;  /**< Data RMS of the last accepted model. */
  VecScatter   toZero;       /**< c->dPre to preAll on rank 0. */
  Vec          preAll;       /**< Sequential copy of c->dPre on rank 0. */
  Mat          K;            /**< Curl-curl stiffness (sigma-independent). */
  Mat          Ms;           /**< Sigma-weighted mass matrix, refilled every evaluation. */
  Mat          G;            /**< Discrete gradient for PCBDDC. */
  Mat          A;            /**< A_f = K - i omega mu Ms, refilled for every frequency. */
  PetscReal    operatorFreq; /**< Frequency held by A for the current Ms; 0 if none. */
  PetscInt    *order;        /**< Entries in evaluation order, grouped by frequency. */
  KSP          ksp;          /**< Solver bound to A (forward and adjoint solves of every frequency). */
  PetscInt     numFreqs;     /**< Number of frequencies. */
  PetscScalar *iwmu;         /**< i omega mu per frequency. */
  Mat         *B;            /**< Right-hand sides per frequency, numColumns columns (on dm). */

  /* Teams (teams.h) */
  PetgemTask        *tasks;     /**< Tasks of c->order, one per frequency. */
  PetscInt           numTasks;  /**< Number of tasks. */
  PetscLogDouble    *taskTime;  /**< Wall time of every task in the last evaluation, 0 for the tasks of other teams (s). */
  PetscLogDouble     tBusy;     /**< Wall time of the tasks of this team (s). */
  PetgemTasksBalance balance;   /**< Reassignments of PETGEM_SCHEDULE_STATIC (petgemTasksUpdate). */
  PetscSF            cellSF;    /**< Cells of team 0 to the other teams (petgemTeamsCreateCellSf); NULL with one team. */
  PetgemCounter      counter;   /**< Shared task counter of PETGEM_SCHEDULE_DYNAMIC (win MPI_WIN_NULL otherwise). */
  PetscInt          *taskOrder; /**< PETGEM_SCHEDULE_DYNAMIC: tasks of the round in decreasing cost. */
  PetscInt           taskPos;   /**< PETGEM_SCHEDULE_STATIC: next task to scan in the round. */
  long long          roundBase; /**< PETGEM_SCHEDULE_DYNAMIC: counter value at the start of the round. */
};

/* ------------------------------------------------------------------ */
/* Function prototypes                                                 */
/* ------------------------------------------------------------------ */

/**
 * @brief Reads inversion parameters from the PETSc options database.
 *
 * @param[out] imParams  Struct receiving the parsed inversion parameters.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode readImParams(ImParams *imParams);

/**
 * @brief Applies case-property defaults from the bundle to imParams.
 *
 * Reads the error_level attribute on /observed and the fixed_materials array
 * under /im_meta when present and not set on the command line (see the
 * *FromCli flags).
 *
 * @param[in]     bundleFile  Path to the unified PETGEM HDF5 bundle.
 * @param[in,out] imParams   Inversion parameters updated in place.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode loadInversionMetaFromBundle(const char *bundleFile, ImParams *imParams);

/**
 * @brief Loads multi-frequency inversion sources from the unified bundle.
 *
 * Reads the bundle's /sources team and populates imParams->numFreqs and
 * imSources[]: one entry per (frequency, transmitter) pair of the rows, in
 * order of first appearance, holding the rows of that pair. Row k of the
 * observed data belongs to entry k.
 *
 * @param[in]     bundleFile  Path to the unified PETGEM HDF5 bundle.
 * @param[in,out] imParams   Inversion parameters whose sources are filled.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode setupInversionSources(const char *bundleFile, ImParams *imParams);

/**
 * @brief Frees the source records of the inversion entries.
 *
 * @param[in,out] imParams  Inversion parameters; numFreqs is reset.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode destroyInversionSources(ImParams *imParams);

/**
 * @brief Prints the "CSEM sources" and "Inversion parameters" sections
 *        of the im.csem run report.
 *
 * @param[in] imParams  Inversion parameters, after setupInversionSources()
 *                       and loadInversionMetaFromBundle().
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode logInversionSummary(const ImParams *imParams);

/**
 * @brief Observed-data abstraction entry point used by the inverse kernel.
 *
 * Reads /observed/\<component\> of the bundle (OBS_EXTERNAL) or the per-source
 * /sources/src{k}/fields of an fm.csem responses file (OBS_FM_NATIVE) for every
 * fitted component, NaN marking missing data,
 * from imParams->observedFile or, when empty, imParams->common.inputFile. Every
 * rank receives the full array.
 *
 * @param[in]  imParams       Inversion parameters (mode, file, numFreqs, components, bundle).
 * @param[in]  numReceivers  Number of receivers (columns).
 * @param[out] dObs          Observed data, component-major numComponents x numFreqs x numReceivers (caller frees).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode loadObservedDataset(const ImParams *imParams, PetscInt numReceivers, PetscScalar **dObs);

/**
 * @brief Builds the CSR neighbor smoothing graph from DMPlex topology.
 *
 * Cells whose materialId matches any entry in imParams->fixedMaterials, and
 * the cells flagged in fixedCells, are treated as fixed (self-referencing
 * only, excluded from smoothing). On more than one rank the graph spans one
 * layer of ghost cells (vertex adjacency).
 *
 * @param[in]  dm           DMPlex mesh.
 * @param[in]  grid         Finite-element grid descriptor.
 * @param[in]  imParams      Inversion parameters (fixed-material list).
 * @param[in]  materialsId  Per-cell material-id Vec.
 * @param[in]  fixedCells   Further fixed cells, per local cell, or NULL.
 * @param[out] graph        Neighbor graph to populate.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode buildNeighborSmoothingGraph(const DM dm, const Grid *grid, const ImParams *imParams, Vec materialsId,
                                           const PetscBool fixedCells[], NeighborGraph *graph);

/**
 * @brief Applies two Jacobi smoothing sweeps to a per-cell local vector.
 *
 * Each sweep reads a frozen copy, with a ghost exchange before each sweep on
 * more than one rank, so the result does not depend on the partition. With
 * more than one value per cell, every component is smoothed on its own.
 *
 * @param[in]     graph  Neighbor smoothing graph.
 * @param[in,out] v      Vector smoothed in place.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode applyGraphSmoothing(const NeighborGraph *graph, Vec v);

/**
 * @brief Applies the transpose of applyGraphSmoothing to a per-cell local vector.
 *
 * With S = D^-1 W on the free rows, W the symmetric 1/dist weights and D
 * their row sums, the transpose of the two sweeps is D S^2 D^-1. The input
 * must be zero on the fixed cells; the result is meaningful on the free cells.
 *
 * @param[in]     graph  Neighbor smoothing graph.
 * @param[in,out] v      Vector transformed in place.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode applyGraphSmoothingTranspose(const NeighborGraph *graph, Vec v);

/**
 * @brief Matrix of applyGraphSmoothing on one value per cell: S^2, with S one sweep.
 *
 * Rows and columns follow the global Vec of a one-value-per-cell DM of the
 * mesh (owned cells in order). Fixed cells have identity rows.
 *
 * @param[in]  comm   Communicator of the mesh.
 * @param[in]  graph  Neighbor smoothing graph.
 * @param[out] S2     MPIAIJ matrix (cells x cells).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode createSmoothingMatrix(MPI_Comm comm, const NeighborGraph *graph, Mat *S2);

/**
 * @brief Recovers conductivity from a log-conductivity perturbation.
 *
 * With one value per cell, sigma = 1 / exp(X_smooth + X0) in components 0-2.
 * With two (IM_VTI), sigma_x = sigma_y from the first and sigma_z from the
 * second. X and X0 are global Vecs on dmInversion; sigmaModel is a local Vec
 * on dmConductivity. Graph smoothing is applied to a local copy of X (zero
 * self-weight) before exp; X is not modified.
 *
 * @param[in]  dmInversion     DM for the inversion field (1 or 2 dof/cell).
 * @param[in]  dmConductivity  DM for the conductivity field.
 * @param[in]  X               Log-perturbation iterate (global).
 * @param[in]  X0              Starting log(rho), or log(rho_h) and log(rho_v) (global).
 * @param[out] sigmaModel      Recovered conductivity (local).
 * @param[in]  grid            Finite-element grid descriptor.
 * @param[in]  graph           Neighbor smoothing graph.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode applyLogToSigma(DM dmInversion, DM dmConductivity, const Vec X, const Vec X0, Vec sigmaModel, const Grid *grid,
                               const NeighborGraph *graph);

/**
 * @brief Writes a VTU snapshot of the current conductivity model (rho = 1/sigma).
 *
 * Called after accepted L-BFGS steps when snapshotInterval > 0. Writes
 * {output_dir}/snapshots/iterNNNN.pvtu and one iterNNNN_rRRRR.vtu piece per rank.
 *
 * @param[in] ctx           Inversion context.
 * @param[in] acceptedIter  Index of the accepted iteration (used in filename).
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode writeInversionSnapshotVtu(const InversionContext *ctx, PetscInt acceptedIter);

/**
 * @brief Wall times and counters of an inversion run, for the run report.
 */
typedef struct {
  PetscLogDouble     tSetup;           /**< Operators, RHS, receivers, observed data, KSPs. */
  PetscLogDouble     tAssembly;        /**< Ms refill + A_f = K - i omega mu Ms. */
  PetscLogDouble     tSolver;          /**< Forward + adjoint solves. */
  PetscLogDouble     tGradient;        /**< Rest of the L-BFGS loop (gradient, smoothing, updates). */
  PetscLogDouble     tTeamWait;        /**< Reductions between teams and the start of dynamic rounds. */
  PetscLogDouble     tOutput;          /**< VTU snapshots + HDF5 results. */
  PetscInt           numSolves;        /**< Forward + adjoint solves. */
  PetscInt           numOperators;     /**< Operators A_f formed (preconditioner setups). */
  KSPConvergedReason failReason;       /**< First negative converged reason, 0 if none. */
  char               solver[64];       /**< Solver name (getSolverName). */
  PetscInt           numRhs;           /**< Right-hand sides (frequencies x columns). */
  PetscInt           numSnapshots;     /**< VTU snapshots written. */
  PetscInt           numPrecond;       /**< Estimates of the L-BFGS diagonal. */
  PetscInt           numPrecondSolves; /**< Linear solves of those estimates (included in numSolves). */
} InversionStats;

/**
 * @brief Inversion driver shared by the inverse kernels.
 *
 * Builds the smoothing graph (fixed materials and problem->fixedCells), the
 * receiver operators, the observed data (problem->data.setup), the inversion
 * DM and the workspace with the right-hand sides (problem->rhs.setup); then
 * runs L-BFGS from X = 0 (or the -im_restart model) and writes the HDF5 results, or with
 * -im_gradient_check compares the adjoint gradient with central differences, or
 * with -im_jacobian computes the Jacobian of the data at that model.
 * Per frequency, the problem->rhs.numColumns right-hand sides are solved
 * together (KSPMatSolve) and the gradient sums Re(-2 i omega mu lambda^T M_e x)
 * over them.
 *
 * @param[in]     imParams      Inversion parameters (numFreqs frequencies).
 * @param[in]     problem       Right-hand-side provider, data functional and fixed cells.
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
PetscErrorCode runInversion(const ImParams *imParams, const InversionProblem *problem, const DM dm, const Grid *grid, Vec conductivity,
                            Vec materialsId, Vec receivers, InversionStats *stats);

/**
 * @brief CSEM inversion driver (im.csem).
 *
 * `receivers` is the serial Vec (PETSC_COMM_SELF, length 3·N_recv) loaded by
 * loadModelInputs from /receivers in the unified PETGEM input HDF5. The
 * caller destroys it.
 *
 * With background, the forward problems are solved for the secondary field:
 * sigma_b is compared with the starting model (X = 0), E_p,h is computed on
 * the free cells and the cells with sigma != sigma_b, the right-hand sides are
 * reassembled for every model, the predicted data are the total fields and
 * the gradient uses x_s + E_p,h.
 *
 * @param[in]     imParams      Inversion parameters.
 * @param[in]     dm            H(curl) DM.
 * @param[in]     grid          Finite-element grid descriptor.
 * @param[in]     conductivity  Initial per-cell conductivity Vec.
 * @param[in]     materialsId   Per-cell material-id Vec.
 * @param[in]     receivers     Serial Vec of 3·N_recv receiver coordinates.
 * @param[in]     background    Background model of the secondary formulation (loadCsemBackground), or NULL for the total field.
 * @param[out]    stats         Wall times and counters for the run report.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode runCsemInversion(const ImParams *imParams, const DM dm, const Grid *grid, Vec conductivity, Vec materialsId, Vec receivers,
                                const CsemBackground *background, InversionStats *stats);

/**
 * @brief Frees the NeighborGraph memory.
 *
 * @param[in,out] graph  Neighbor graph to destroy.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode destroyNeighborGraph(NeighborGraph *graph);

#endif /* INVERSION_H */
