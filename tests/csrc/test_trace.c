/*
 * Filename: test_trace.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-12-16
 *
 * Description:
 * traceTypeLabel, traceNumValues and traceLabel: every event type has a
 * label, every value of the level types (phase, step, operation) has a
 * distinct label, and values out of range and unknown types have none.
 * Usage: test_trace <order> (order ignored).
 */

#include <string.h>

#include "petgem_test.h"
#include "trace.h"

/**
 * @brief Checks the labels of one level type: numValues distinct labels, value 0 "End", none past the last value.
 */
static void checkLevel(TraceType type, unsigned numValues) {
  PT_CHECK(traceNumValues(type) == numValues, "type %d: %u values, expected %u", (int)type, traceNumValues(type), numValues);
  PT_CHECK(traceLabel(type, 0) && strcmp(traceLabel(type, 0), "End") == 0, "type %d: value 0 is not End", (int)type);
  for (unsigned i = 0; i < numValues; i++) {
    const char *label = traceLabel(type, i);

    PT_CHECK(label && label[0] != '\0', "type %d: value %u without a label", (int)type, i);
    for (unsigned j = 0; label && j < i; j++) {
      const char *other = traceLabel(type, j);

      PT_CHECK(!other || strcmp(label, other) != 0, "type %d: values %u and %u share the label %s", (int)type, j, i, label);
    }
  }
  PT_CHECK(traceLabel(type, numValues) == NULL, "type %d: value %u has a label", (int)type, numValues);
}

int main(void) {
  const TraceType valueTypes[] = {TRACE_TYPE_ITERATION, TRACE_TYPE_EVALUATION, TRACE_TYPE_FREQUENCY, TRACE_TYPE_TRANSMITTER,
                                  TRACE_TYPE_TIME_STEP, TRACE_TYPE_KSP_ITS,    TRACE_TYPE_NUM_RHS,   TRACE_TYPE_TEAM};

  checkLevel(TRACE_TYPE_PHASE, TRACE_NUM_PHASES);
  checkLevel(TRACE_TYPE_STEP, TRACE_NUM_STEPS);
  checkLevel(TRACE_TYPE_OPERATION, TRACE_NUM_OPERATIONS);
  PT_CHECK(strcmp(traceLabel(TRACE_TYPE_PHASE, TRACE_PHASE_SOLVE), "Linear solve") == 0, "phase 7 is not Linear solve");
  for (size_t i = 0; i < sizeof(valueTypes) / sizeof(valueTypes[0]); i++) {
    PT_CHECK(traceTypeLabel(valueTypes[i]) != NULL, "type %d without a label", (int)valueTypes[i]);
    PT_CHECK(traceNumValues(valueTypes[i]) == 0, "type %d has labelled values", (int)valueTypes[i]);
    PT_CHECK(traceLabel(valueTypes[i], 1) == NULL, "type %d: value 1 has a label", (int)valueTypes[i]);
  }
  PT_CHECK(traceTypeLabel((TraceType)999) == NULL, "unknown type 999 has a label");
  PT_CHECK(traceLabel((TraceType)999, 0) == NULL, "unknown type 999: value 0 has a label");
  traceEvent(TRACE_TYPE_PHASE, TRACE_PHASE_END);
  return pt_report("test_trace");
}
