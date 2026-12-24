/*
 * Filename: trace.h
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-12-16
 *
 * Description:
 * Extrae events of the PETGEM kernels: event types, values and labels. The
 * calls are no-ops unless PETGEM is built with USE_EXTRAE.
 */

#ifndef TRACE_H
#define TRACE_H

/**
 * @brief Extrae event types.
 *
 * TRACE_TYPE_PHASE, TRACE_TYPE_STEP and TRACE_TYPE_OPERATION are nested
 * levels: a step opens inside a phase and an operation inside a step. Each
 * type opens one value at a time and value 0 closes it. The other types carry
 * a number (index + 1, counts) and have no labelled values.
 *
 * Steps are opened by the kernel drivers and by the functions they call
 * once per phase; operations wrap the work itself. No step runs inside
 * another step and no operation inside another operation.
 */
typedef enum {
  TRACE_TYPE_PHASE       = 1000, /**< Kernel phase (TracePhase). */
  TRACE_TYPE_STEP        = 1001, /**< Step of a phase (TraceStep). */
  TRACE_TYPE_OPERATION   = 1002, /**< Operation of a step (TraceOperation). */
  TRACE_TYPE_ITERATION   = 1010, /**< L-BFGS iteration + 1 (1 = starting model, 0 after the last). */
  TRACE_TYPE_EVALUATION  = 1011, /**< Objective evaluation, from 1. */
  TRACE_TYPE_FREQUENCY   = 1012, /**< Frequency index + 1. */
  TRACE_TYPE_TRANSMITTER = 1013, /**< Transmitter index + 1. */
  TRACE_TYPE_TIME_STEP   = 1014, /**< Time step, from 1 (0 after the last). */
  TRACE_TYPE_KSP_ITS     = 1015, /**< KSP iterations of the last forward or adjoint solve. */
  TRACE_TYPE_NUM_RHS     = 1016, /**< Right-hand sides of the last forward or adjoint solve. */
  TRACE_TYPE_TEAM        = 1017  /**< Team id + 1. */
} TraceType;

/**
 * @brief Values of TRACE_TYPE_PHASE.
 *
 * PARSE to OUTPUT are the KernelPhase stages of runtime.h, in the same order.
 */
typedef enum {
  TRACE_PHASE_END      = 0, /**< Closes the open phase. */
  TRACE_PHASE_INIT     = 1, /**< Team setup and log stage registration, after PetscInitialize. */
  TRACE_PHASE_HEADER   = 2, /**< Run header. */
  TRACE_PHASE_PARSE    = 3, /**< Read parameters. */
  TRACE_PHASE_LOAD     = 4, /**< Load input bundle. */
  TRACE_PHASE_GRID     = 5, /**< Setup grid. */
  TRACE_PHASE_ASSEMBLY = 6, /**< Assembly. */
  TRACE_PHASE_SOLVE    = 7, /**< Linear solve (time stepping in fm.tdcsem, inversion in im.csem and im.mt). */
  TRACE_PHASE_OUTPUT   = 8, /**< Output. */
  TRACE_PHASE_SUMMARY  = 9, /**< Timers, peak memory and closing banner. */
  TRACE_NUM_PHASES          /**< Number of values, TRACE_PHASE_END included. */
} TracePhase;

/** @brief Values of TRACE_TYPE_STEP. */
typedef enum {
  TRACE_STEP_END            = 0,  /**< Closes the open step. */
  TRACE_STEP_MESH           = 1,  /**< Mesh, conductivity and materials of the bundle. */
  TRACE_STEP_RECEIVERS      = 2,  /**< Receivers of the bundle. */
  TRACE_STEP_SOURCES        = 3,  /**< Sources, frequencies, time settings, background model or observed data. */
  TRACE_STEP_SPACES         = 4,  /**< Nedelec and H1 sections. */
  TRACE_STEP_BOUNDARY       = 5,  /**< Boundary faces and their box face (MT). */
  TRACE_STEP_OPERATOR       = 6,  /**< Maxwell operator, mass matrix and discrete gradient. */
  TRACE_STEP_RHS            = 7,  /**< Right-hand sides. */
  TRACE_STEP_PRIMARY        = 8,  /**< Primary field (secondary-field formulation). */
  TRACE_STEP_BOUNDARY_FIELD = 9,  /**< 1D boundary field (MT). */
  TRACE_STEP_PRIMAL         = 10, /**< BDDC primal vertices. */
  TRACE_STEP_SYSTEM         = 11, /**< Maxwell system: solver setup and solve. */
  TRACE_STEP_CHARGE         = 12, /**< Discrete charge operators (fm.tdcsem). */
  TRACE_STEP_DC_FIELD       = 13, /**< DC field of the step-off waveform (fm.tdcsem). */
  TRACE_STEP_TIME_STEPS     = 14, /**< Block of BDF2 time steps (fm.tdcsem). */
  TRACE_STEP_DOUBLING       = 15, /**< Step doubling trial (fm.tdcsem). */
  TRACE_STEP_STEPPER        = 16, /**< Time stepper setup or refill (fm.tdcsem). */
  TRACE_STEP_STEP_MONITOR   = 17, /**< Charge residual and monitor row (fm.tdcsem). */
  TRACE_STEP_RECEIVER_OPS   = 18, /**< Receiver interpolation operators. */
  TRACE_STEP_RESPONSES      = 19, /**< Fields, time series or MT responses at the receivers. */
  TRACE_STEP_OUTPUT_FILE    = 20, /**< Output file. */
  TRACE_STEP_INV_SETUP      = 21, /**< Inversion setup: smoothing graph, data, workspace, operator and solver. */
  TRACE_STEP_HESSIAN        = 22, /**< Gauss-Newton diagonal probes (L-BFGS H0). */
  TRACE_STEP_OBJECTIVE      = 23, /**< Objective and gradient. */
  TRACE_STEP_LBFGS_UPDATE   = 24, /**< L-BFGS direction and history update. */
  TRACE_STEP_ITER_MONITOR   = 25, /**< Iteration row and VTU snapshot. */
  TRACE_STEP_TEAM_SERVICE   = 26, /**< Commands of team 0 served by the other teams. */
  TRACE_STEP_GRADIENT_CHECK = 27, /**< Finite-difference gradient check. */
  TRACE_STEP_JACOBIAN       = 28, /**< Jacobian by reciprocity. */
  TRACE_STEP_POSTERIOR      = 29, /**< Linearized posterior. */
  TRACE_NUM_STEPS                 /**< Number of values, TRACE_STEP_END included. */
} TraceStep;

/** @brief Values of TRACE_TYPE_OPERATION. */
typedef enum {
  TRACE_OP_END            = 0,  /**< Closes the open operation. */
  TRACE_OP_HDF5_READ      = 1,  /**< HDF5 read. */
  TRACE_OP_DISTRIBUTE     = 2,  /**< Mesh distribution. */
  TRACE_OP_SECTIONS       = 3,  /**< Sections and global numbering. */
  TRACE_OP_INTEGRATION    = 4,  /**< Element matrices and insertion. */
  TRACE_OP_MAT_ASSEMBLY   = 5,  /**< MatAssemblyBegin/End. */
  TRACE_OP_MASS_REFILL    = 6,  /**< Mass matrix refill of a new conductivity. */
  TRACE_OP_RHS            = 7,  /**< Right-hand-side assembly. */
  TRACE_OP_LAYERED        = 8,  /**< Fields of the layered background. */
  TRACE_OP_1D_SOLVE       = 9,  /**< 1D boundary solve (MT). */
  TRACE_OP_SOLVER_SETUP   = 10, /**< KSPSetUp. */
  TRACE_OP_FORWARD_SOLVE  = 11, /**< Forward solve. */
  TRACE_OP_ADJOINT_SOLVE  = 12, /**< Adjoint solve. */
  TRACE_OP_LOCATE         = 13, /**< Point location. */
  TRACE_OP_INTERPOLATION  = 14, /**< Interpolation at the receivers. */
  TRACE_OP_MISFIT         = 15, /**< Misfit and adjoint sources. */
  TRACE_OP_GRADIENT       = 16, /**< Gradient accumulation. */
  TRACE_OP_REGULARIZATION = 17, /**< Regularization term and gradient. */
  TRACE_OP_MODEL_UPDATE   = 18, /**< Conductivity of a new model. */
  TRACE_OP_TEAM_EXCHANGE  = 19, /**< Exchange and wait between teams. */
  TRACE_OP_CURL_NORM      = 20, /**< Curl norm of the step doubling estimate. */
  TRACE_OP_CHARGE         = 21, /**< Discrete charge projection. */
  TRACE_OP_HDF5_WRITE     = 22, /**< HDF5 write. */
  TRACE_OP_VTU_WRITE      = 23, /**< VTU write. */
  TRACE_OP_FREQ_OPERATOR  = 24, /**< Operator of one frequency, K - i omega mu Ms (inversion). */
  TRACE_OP_TRANSFER       = 25, /**< Impedance, apparent resistivity, phase and tipper (fm.mt). */
  TRACE_NUM_OPERATIONS          /**< Number of values, TRACE_OP_END included. */
} TraceOperation;

/**
 * @brief Writes the types, values and labels of the PETGEM events into the
 *        Extrae trace (the .pcf of mpi2prv).
 *
 * Call once per rank after MPI_Init.
 */
void traceDefineEvents(void);

/**
 * @brief Emits an Extrae event.
 *
 * @param[in] type   Event type.
 * @param[in] value  Event value; 0 closes the open value of the type.
 */
void traceEvent(TraceType type, unsigned long long value);

/**
 * @brief Opens a step (TRACE_TYPE_STEP).
 *
 * @param[in] step  Step.
 */
void traceBeginStep(TraceStep step);

/**
 * @brief Closes the open step.
 */
void traceEndStep(void);

/**
 * @brief Opens an operation (TRACE_TYPE_OPERATION).
 *
 * @param[in] operation  Operation.
 */
void traceBeginOperation(TraceOperation operation);

/**
 * @brief Closes the open operation.
 */
void traceEndOperation(void);

/**
 * @brief Label of an event type.
 *
 * @param[in] type  Event type.
 *
 * @return const char* Label, or NULL for an unknown type.
 */
const char *traceTypeLabel(TraceType type);

/**
 * @brief Number of labelled values of an event type.
 *
 * @param[in] type  Event type.
 *
 * @return unsigned Number of values, value 0 included; 0 for the types without labelled values.
 */
unsigned traceNumValues(TraceType type);

/**
 * @brief Label of a value of an event type.
 *
 * @param[in] type   Event type.
 * @param[in] value  Event value.
 *
 * @return const char* Label, or NULL for a value without a label.
 */
const char *traceLabel(TraceType type, unsigned long long value);

#endif
