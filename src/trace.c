/*
 * Filename: trace.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-12-16
 *
 * Description:
 * Extrae events of the PETGEM kernels: event types, values and labels. The
 * calls are no-ops unless PETGEM is built with USE_EXTRAE.
 */

/* C libraries */
#include <stddef.h>

/* PETGEM functions */
#include "trace.h"

/* Extrae library for performance analysis */
#ifdef USE_EXTRAE
#include "extrae_user_events.h"
#endif

static const char *const phaseLabels[TRACE_NUM_PHASES] = {
    [TRACE_PHASE_END]      = "End",
    [TRACE_PHASE_INIT]     = "Initialization",
    [TRACE_PHASE_HEADER]   = "Header",
    [TRACE_PHASE_PARSE]    = "Read parameters",
    [TRACE_PHASE_LOAD]     = "Load input bundle",
    [TRACE_PHASE_GRID]     = "Setup grid",
    [TRACE_PHASE_ASSEMBLY] = "Assembly",
    [TRACE_PHASE_SOLVE]    = "Linear solve",
    [TRACE_PHASE_OUTPUT]   = "Output",
    [TRACE_PHASE_SUMMARY]  = "Run summary",
};

static const char *const stepLabels[TRACE_NUM_STEPS] = {
    [TRACE_STEP_END]            = "End",
    [TRACE_STEP_MESH]           = "Mesh and model",
    [TRACE_STEP_RECEIVERS]      = "Receivers",
    [TRACE_STEP_SOURCES]        = "Sources and settings",
    [TRACE_STEP_SPACES]         = "Function spaces",
    [TRACE_STEP_BOUNDARY]       = "Boundary faces",
    [TRACE_STEP_OPERATOR]       = "Maxwell operator",
    [TRACE_STEP_RHS]            = "Right-hand sides",
    [TRACE_STEP_PRIMARY]        = "Primary field",
    [TRACE_STEP_BOUNDARY_FIELD] = "1D boundary field",
    [TRACE_STEP_PRIMAL]         = "Primal vertices",
    [TRACE_STEP_SYSTEM]         = "Maxwell system",
    [TRACE_STEP_CHARGE]         = "Discrete charge",
    [TRACE_STEP_DC_FIELD]       = "DC field",
    [TRACE_STEP_TIME_STEPS]     = "Time steps",
    [TRACE_STEP_DOUBLING]       = "Step doubling trial",
    [TRACE_STEP_STEPPER]        = "Time stepper",
    [TRACE_STEP_STEP_MONITOR]   = "Step monitor",
    [TRACE_STEP_RECEIVER_OPS]   = "Receiver operators",
    [TRACE_STEP_RESPONSES]      = "Responses",
    [TRACE_STEP_OUTPUT_FILE]    = "Output file",
    [TRACE_STEP_INV_SETUP]      = "Inversion setup",
    [TRACE_STEP_HESSIAN]        = "Hessian diagonal",
    [TRACE_STEP_OBJECTIVE]      = "Objective and gradient",
    [TRACE_STEP_LBFGS_UPDATE]   = "L-BFGS update",
    [TRACE_STEP_ITER_MONITOR]   = "Iteration monitor",
    [TRACE_STEP_TEAM_SERVICE]   = "Team service",
    [TRACE_STEP_GRADIENT_CHECK] = "Gradient check",
    [TRACE_STEP_JACOBIAN]       = "Jacobian",
    [TRACE_STEP_POSTERIOR]      = "Posterior",
};

static const char *const operationLabels[TRACE_NUM_OPERATIONS] = {
    [TRACE_OP_END]            = "End",
    [TRACE_OP_HDF5_READ]      = "HDF5 read",
    [TRACE_OP_DISTRIBUTE]     = "Mesh distribution",
    [TRACE_OP_SECTIONS]       = "Sections and numbering",
    [TRACE_OP_INTEGRATION]    = "Element integration",
    [TRACE_OP_MAT_ASSEMBLY]   = "Matrix assembly",
    [TRACE_OP_MASS_REFILL]    = "Mass matrix refill",
    [TRACE_OP_RHS]            = "Right-hand side",
    [TRACE_OP_LAYERED]        = "Layered background fields",
    [TRACE_OP_1D_SOLVE]       = "1D boundary solve",
    [TRACE_OP_SOLVER_SETUP]   = "Solver setup",
    [TRACE_OP_FORWARD_SOLVE]  = "Forward solve",
    [TRACE_OP_ADJOINT_SOLVE]  = "Adjoint solve",
    [TRACE_OP_LOCATE]         = "Point location",
    [TRACE_OP_INTERPOLATION]  = "Receiver interpolation",
    [TRACE_OP_MISFIT]         = "Misfit and adjoint sources",
    [TRACE_OP_GRADIENT]       = "Gradient accumulation",
    [TRACE_OP_REGULARIZATION] = "Regularization",
    [TRACE_OP_MODEL_UPDATE]   = "Model update",
    [TRACE_OP_TEAM_EXCHANGE]  = "Team exchange",
    [TRACE_OP_CURL_NORM]      = "Curl norm",
    [TRACE_OP_CHARGE]         = "Charge projection",
    [TRACE_OP_HDF5_WRITE]     = "HDF5 write",
    [TRACE_OP_VTU_WRITE]      = "VTU write",
    [TRACE_OP_FREQ_OPERATOR]  = "Frequency operator",
    [TRACE_OP_TRANSFER]       = "Transfer functions",
};

static const struct {
  TraceType          type;
  const char        *label;
  unsigned           numValues;
  const char *const *values;
} traceTypes[] = {
    {TRACE_TYPE_PHASE, "PETGEM phase", TRACE_NUM_PHASES, phaseLabels},
    {TRACE_TYPE_STEP, "PETGEM step", TRACE_NUM_STEPS, stepLabels},
    {TRACE_TYPE_OPERATION, "PETGEM operation", TRACE_NUM_OPERATIONS, operationLabels},
    {TRACE_TYPE_ITERATION, "PETGEM L-BFGS iteration", 0, NULL},
    {TRACE_TYPE_EVALUATION, "PETGEM evaluation", 0, NULL},
    {TRACE_TYPE_FREQUENCY, "PETGEM frequency", 0, NULL},
    {TRACE_TYPE_TRANSMITTER, "PETGEM transmitter", 0, NULL},
    {TRACE_TYPE_TIME_STEP, "PETGEM time step", 0, NULL},
    {TRACE_TYPE_KSP_ITS, "PETGEM KSP iterations", 0, NULL},
    {TRACE_TYPE_NUM_RHS, "PETGEM right-hand sides", 0, NULL},
    {TRACE_TYPE_TEAM, "PETGEM team", 0, NULL},
};

#define TRACE_NUM_TYPES (sizeof(traceTypes) / sizeof(traceTypes[0]))

/**
 * @brief Position of a type in traceTypes.
 *
 * @param[in] type  Event type.
 *
 * @return int Position, or -1 for an unknown type.
 */
static int findType(TraceType type) {
  for (size_t i = 0; i < TRACE_NUM_TYPES; i++)
    if (traceTypes[i].type == type) return (int)i;
  return -1;
}

/**
 * @brief Writes the types, values and labels of the PETGEM events into the Extrae trace.
 */
void traceDefineEvents(void) {
#ifdef USE_EXTRAE
  enum { MAX_VALUES = 64 };

  extrae_value_t values[MAX_VALUES];
  char          *labels[MAX_VALUES];

  for (size_t t = 0; t < TRACE_NUM_TYPES; t++) {
    extrae_type_t type = (extrae_type_t)traceTypes[t].type;
    unsigned      n    = traceTypes[t].numValues < MAX_VALUES ? traceTypes[t].numValues : MAX_VALUES;

    for (unsigned i = 0; i < n; i++) {
      values[i] = i;
      labels[i] = (char *)traceTypes[t].values[i];
    }
    Extrae_define_event_type(&type, (char *)traceTypes[t].label, &n, n ? values : NULL, n ? labels : NULL);
  }
#endif
}

/**
 * @brief Emits an Extrae event.
 */
void traceEvent(TraceType type, unsigned long long value) {
#ifdef USE_EXTRAE
  Extrae_event((extrae_type_t)type, (extrae_value_t)value);
#else
  (void)type;
  (void)value;
#endif
}

/**
 * @brief Opens a step (TRACE_TYPE_STEP).
 */
void traceBeginStep(TraceStep step) {
  traceEvent(TRACE_TYPE_STEP, step);
}

/**
 * @brief Closes the open step.
 */
void traceEndStep(void) {
  traceEvent(TRACE_TYPE_STEP, TRACE_STEP_END);
}

/**
 * @brief Opens an operation (TRACE_TYPE_OPERATION).
 */
void traceBeginOperation(TraceOperation operation) {
  traceEvent(TRACE_TYPE_OPERATION, operation);
}

/**
 * @brief Closes the open operation.
 */
void traceEndOperation(void) {
  traceEvent(TRACE_TYPE_OPERATION, TRACE_OP_END);
}

/**
 * @brief Label of an event type.
 */
const char *traceTypeLabel(TraceType type) {
  const int t = findType(type);

  return t < 0 ? NULL : traceTypes[t].label;
}

/**
 * @brief Number of labelled values of an event type.
 */
unsigned traceNumValues(TraceType type) {
  const int t = findType(type);

  return t < 0 ? 0 : traceTypes[t].numValues;
}

/**
 * @brief Label of a value of an event type.
 */
const char *traceLabel(TraceType type, unsigned long long value) {
  const int t = findType(type);

  if (t < 0 || value >= traceTypes[t].numValues) return NULL;
  return traceTypes[t].values[value];
}
