/*
 * Filename: common.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-02-03
 *
 * Description:
 * Common utility functions used throughout the PETGEM toolkit, including printing helpers and timers.
 */

/* C libraries */
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>

/* PETSc libraries */
#include <petscsys.h>

/* PETGEM functions */
#include "common.h"
#include "git_rev.h"
#include "version.h"

#define LINE_WIDTH 74

#define KEY_WIDTH 24

/** Widest value of a report line: longer values are wrapped after ", ". */
#define VALUE_WIDTH 72

#define FORMAT_NUM_BUFS 16

#define FORMAT_BUF_LEN 32

/**
 * @brief Number of characters of a UTF-8 string.
 *
 * Counts the UTF-8 start bytes, so a multi-byte character counts once.
 *
 * @param[in] s  NUL-terminated UTF-8 string.
 *
 * @return int Number of characters in s.
 */
static int displayWidth(const char *s) {
  int n = 0;
  for (; *s; s++) {
    if (((unsigned char)*s & 0xC0) != 0x80) n++;
  }
  return n;
}

/**
 * @brief Prints a horizontal separator line.
 *
 * Prints LINE_WIDTH copies of c on PETSC_COMM_WORLD.
 *
 * @param[in] c  Character used to fill the separator line.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode printSeparator(const char c) {

  PetscFunctionBeginUser;

  /* Variables declaration */
  char line[LINE_WIDTH + 1]; /* +1 for Null terminator*/

  for (PetscInt i = 0; i < LINE_WIDTH; i++) {
    line[i] = c;
  }
  line[LINE_WIDTH] = '\0'; /* Null terminate */

  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s\n", line));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints a line of text centered within a fixed-width frame.
 *
 * The text is centered by its display width (displayWidth()) in a line of width
 * LINE_WIDTH enclosed by '-' characters, on PETSC_COMM_WORLD.
 *
 * @param[in] text  Null-terminated string to be printed centered
 *                  within the formatted line.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode printCenteredText(const char *text) {
  PetscFunctionBeginUser;
  const int space = LINE_WIDTH - 2 - displayWidth(text);
  const int left  = space / 2;
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "-%*s%s%*s-\n", left, "", text, space - left, ""));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints a formatted timer value in hh:mm:ss.sss format
 *        along with its percentage of the total runtime.
 *
 * The percentage is 0 when the total time is not positive.
 *
 * @param[in] label  Descriptive label for the timed stage.
 * @param[in] t      Elapsed time for the stage, in seconds.
 * @param[in] total  Total elapsed time used to compute the
 *                   percentage, in seconds.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode printTimerLine(const char *label, PetscLogDouble t, PetscLogDouble total) {
  PetscFunctionBeginUser;

  /* Variables declaration */
  int            hours, minutes;
  PetscLogDouble seconds, percent;

  hours   = (int)(t / 3600.0);
  minutes = (int)((t - hours * 3600.0) / 60.0);
  seconds = t - hours * 3600.0 - minutes * 60.0;

  percent = (total > 0.0) ? (100.0 * t / total) : 0.0;

  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "   %-*s = %02d:%02d:%06.3f  %6.2f %%\n", KEY_WIDTH, label, hours, minutes, seconds, percent));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Returns the next of FORMAT_NUM_BUFS rotating buffers of FORMAT_BUF_LEN
 *        characters.
 *
 * Several formatted values can be used in one printf call.
 *
 * @note Not thread-safe.
 *
 * @return char * Buffer that stays valid for the next FORMAT_NUM_BUFS - 1
 *         calls.
 */
static char *nextFormatBuffer(void) {
  static char     bufs[FORMAT_NUM_BUFS][FORMAT_BUF_LEN];
  static PetscInt which = 0;
  char           *out   = bufs[which];
  which                 = (which + 1) % FORMAT_NUM_BUFS;
  return out;
}

/**
 * @brief Formats the current local time as "YYYY-MM-DD hh:mm:ss".
 *
 * @param[out] buf  Destination buffer.
 * @param[in]  len  Size of @p buf in bytes.
 */
static void formatNow(char *buf, size_t len) {
  time_t now = time(NULL);
  strftime(buf, len, "%Y-%m-%d %H:%M:%S", localtime(&now));
}

/**
 * @brief Prints one key/value line of the run report; a value wider than
 *        VALUE_WIDTH is wrapped after ", " onto continuation lines aligned
 *        with the value.
 *
 * @param[in] comm    Communicator (rank 0 prints).
 * @param[in] indent  Leading spaces.
 * @param[in] width   Key width.
 * @param[in] key     Key.
 * @param[in] val     Value.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
static PetscErrorCode printKv(MPI_Comm comm, int indent, int width, const char *key, const char *val) {
  PetscFunctionBeginUser;
  const char *rest  = val;
  PetscBool   first = PETSC_TRUE;

  do {
    const char *cut = NULL, *next = NULL;
    int         len = (int)strlen(rest);

    if (len > VALUE_WIDTH) {
      for (const char *q = strstr(rest, ", "); q && q - rest + 1 <= VALUE_WIDTH; q = strstr(q + 2, ", ")) cut = q + 1;
      if (cut) {
        len  = (int)(cut - rest);
        next = cut + 1;
      }
    }
    if (first)
      PetscCall(PetscPrintf(comm, "%*s%-*s = %.*s\n", indent, "", width, key, len, rest));
    else
      PetscCall(PetscPrintf(comm, "%*s%.*s\n", indent + width + 3, "", len, rest));
    first = PETSC_FALSE;
    rest  = next;
  } while (rest);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Formats a size in bytes as MB or GB.
 *
 * @param[in]  bytes  Size.
 * @param[out] buf    Text.
 * @param[in]  len    Size of buf.
 */
static void formatBytes(double bytes, char *buf, size_t len) {
  if (bytes >= 1.0e9)
    snprintf(buf, len, "%.2f GB", bytes / 1.0e9);
  else
    snprintf(buf, len, "%.0f MB", bytes / 1.0e6);
}

/**
 * @brief Formats an integer with space-grouped thousands for readable logs.
 *
 * Renders `value` with a space every three digits (e.g. 3738963 -> "3 738 963")
 * into a rotating internal buffer. Not thread-safe.
 */
const char *formatGroupedInt(PetscInt value) {
  char *out = nextFormatBuffer();

  /* Absolute-value decimal digits, least-significant first (INT_MIN-safe). */
  char               digits[24];
  PetscInt           nd = 0;
  unsigned long long uv = (value < 0) ? (unsigned long long)(-(value + 1)) + 1ULL : (unsigned long long)value;
  if (uv == 0) {
    digits[nd++] = '0';
  }

  while (uv > 0) {
    digits[nd++] = (char)('0' + (int)(uv % 10ULL));
    uv /= 10ULL;
  }

  /* Emit most-significant first, a space after every third remaining digit. */
  PetscInt oi = 0;
  if (value < 0) {
    out[oi++] = '-';
  }
  for (PetscInt i = nd - 1; i >= 0; i--) {
    out[oi++] = digits[i];
    if (i > 0 && (i % 3) == 0) {
      out[oi++] = ' ';
    }
  }
  out[oi] = '\0';
  return out;
}

/**
 * @brief Formats a real for logs, keeping it visibly a real.
 */
const char *formatReal(PetscReal value) {
  char *out = nextFormatBuffer();

  /* %.6g of plain snprintf prints a whole value without a point */
  snprintf(out, FORMAT_BUF_LEN, "%.6g", (double)value);

  /* Append ".0" to a whole value */
  for (const char *p = out; *p; p++) {
    if (*p == '.' || *p == 'e' || *p == 'E' || *p == 'n' || *p == 'i') return out;
  }
  size_t len = strlen(out);
  if (len + 2 < FORMAT_BUF_LEN) {
    out[len]     = '.';
    out[len + 1] = '0';
    out[len + 2] = '\0';
  }
  return out;
}

/**
 * @brief Formats a real with "%.6g" (whole values print without a point).
 *
 * Renders into one of a few rotating internal buffers. Not thread-safe.
 */
const char *formatCompactReal(PetscReal value) {
  char *out = nextFormatBuffer();
  snprintf(out, FORMAT_BUF_LEN, "%.6g", (double)value);
  return out;
}

/**
 * @brief Prints a titled section header in the PETGEM run report.
 *
 * Emits a blank line followed by a section title and trailing colon
 * (e.g. "Mesh:" or "Inversion parameters:") using PETSc collective
 * printing.
 */
PetscErrorCode logSection(MPI_Comm comm, const char *title) {
  PetscFunctionBeginUser;
  PetscCall(PetscPrintf(comm, "\n %s:\n", title));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints a string-valued key/value entry in the PETGEM run report.
 *
 * Formats a report line using the standard PETGEM layout
 * ("   %-24s = %s").
 */
PetscErrorCode logKvStr(MPI_Comm comm, const char *key, const char *val) {
  PetscFunctionBeginUser;
  PetscCall(printKv(comm, 3, KEY_WIDTH, key, val));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints an integer-valued key/value entry in the PETGEM run report.
 *
 * The integer is printed through formatGroupedInt() (e.g. 44447 -> "44 447").
 */
PetscErrorCode logKvInt(MPI_Comm comm, const char *key, PetscInt val) {
  PetscFunctionBeginUser;
  PetscCall(PetscPrintf(comm, "   %-*s = %s\n", KEY_WIDTH, key, formatGroupedInt(val)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints a floating-point key/value entry in the PETGEM run report.
 *
 * The value is printed through formatReal() (e.g. 1 -> "1.0").
 */
PetscErrorCode logKvReal(MPI_Comm comm, const char *key, PetscReal val) {
  PetscFunctionBeginUser;
  PetscCall(PetscPrintf(comm, "   %-*s = %s\n", KEY_WIDTH, key, formatReal(val)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints a formatted key/value entry in the PETGEM run report.
 *
 * Builds the value string from a printf-style format specification and
 * variable argument list. Values longer than the internal buffer are truncated.
 */
PetscErrorCode logKvf(MPI_Comm comm, const char *key, const char *valfmt, ...) {
  PetscFunctionBeginUser;
  char    buf[1024];
  va_list ap;
  va_start(ap, valfmt);
  vsnprintf(buf, sizeof(buf), valfmt, ap);
  va_end(ap);
  PetscCall(printKv(comm, 3, KEY_WIDTH, key, buf));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints a warning line of the run report.
 */
PetscErrorCode logWarning(MPI_Comm comm, const char *fmt, ...) {
  PetscFunctionBeginUser;
  char    buf[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  PetscCall(PetscPrintf(comm, "   WARNING: %s\n", buf));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the PETGEM banner followed by the "Run" section.
 *
 * The banner carries the project name, repository, developer and
 * affiliations. The "Run" section reports the kernel, the PETGEM version and
 * git revision, the PETSc version, the MPI rank count and the start time.
 */
PetscErrorCode printHeader(const char *kernel) {

  PetscFunctionBeginUser;

  /* Variables declaration */
  MPI_Comm    comm = PETSC_COMM_WORLD;
  char        date[32], petsc[80];
  PetscMPIInt size, worldSize;

  PetscCall(printSeparator('-'));
  PetscCall(printCenteredText("PETGEM"));
  PetscCall(printCenteredText("Parallel Edge-element Toolkit for General Electromagnetic Modeling"));
  PetscCall(printCenteredText("GitHub repository: github.com/ocastilloreyes/petgem"));
  PetscCall(printSeparator('-'));
  PetscCall(printCenteredText("Octavio Castillo-Reyes"));
  PetscCall(printCenteredText("Universitat Politècnica de Catalunya (UPC) - 2026"));
  PetscCall(printCenteredText("Barcelona Supercomputing Center (BSC) - 2026"));
  PetscCall(printSeparator('-'));

  formatNow(date, sizeof(date));
  PetscCallMPI(MPI_Comm_size(comm, &size));
  if (strcmp(PETSC_VERSION_GIT, "unknown") != 0) {
    PetscCall(PetscStrncpy(petsc, PETSC_VERSION_GIT, sizeof(petsc)));
  } else {
    PetscCall(PetscSNPrintf(petsc, sizeof(petsc), "%d.%d.%d", PETSC_VERSION_MAJOR, PETSC_VERSION_MINOR, PETSC_VERSION_SUBMINOR));
  }

  PetscCall(logSection(comm, "Run"));
  PetscCall(logKvStr(comm, "Kernel", kernel));
  if (strcmp(PETGEM_GIT_REV, "unknown") != 0) {
    PetscCall(logKvf(comm, "PETGEM version", "%d.%d.%d (git %s)", VERSION_MAJOR, VERSION_MINOR, VERSION_PATCH, PETGEM_GIT_REV));
  } else {
    PetscCall(logKvf(comm, "PETGEM version", "%d.%d.%d", VERSION_MAJOR, VERSION_MINOR, VERSION_PATCH));
  }
  PetscCall(logKvStr(comm, "PETSc version", petsc));
  PetscCallMPI(MPI_Comm_size(MPI_COMM_WORLD, &worldSize));
  if (worldSize == size)
    PetscCall(logKvInt(comm, "MPI ranks", (PetscInt)size));
  else
    PetscCall(logKvf(comm, "MPI ranks", "%d (%d teams x %d)", worldSize, worldSize / size, size));
  PetscCall(logKvStr(comm, "Started", date));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the closing banner with the finish time.
 *
 * @return PetscErrorCode PETSC_SUCCESS on success,
 *         or a PETSc error code otherwise.
 */
PetscErrorCode printFooter(void) {

  PetscFunctionBeginUser;

  /* Variables declaration */
  char date[32];

  formatNow(date, sizeof(date));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "\n Finished: %s\n", date));
  PetscCall(printSeparator('-'));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Ensures that a directory exists, creating it if necessary.
 *
 * The directory is created with permissions 0755. An error is raised when the
 * path exists and is not a directory.
 */
PetscErrorCode createDirectory(const char *path) {

  PetscFunctionBeginUser;

  /* Verify if the directory exists */
  struct stat st;
  if (stat(path, &st) == 0) {
    /* Directory exists */
    if (S_ISDIR(st.st_mode)) {
      PetscFunctionReturn(PETSC_SUCCESS);
    } else {
      SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_FILE_OPEN, " Path exists but is not a directory: %s", path);
    }
  } else {
    /* Directory doesn't exist, create it */
    if (mkdir(path, 0755) && errno != EEXIST) {
      SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_FILE_OPEN, " Error when creating output directory: %s", path);
    }
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "Timers" section of the run report.
 *
 * One line per stage with its time in hh:mm:ss.sss and its percentage of the
 * total, followed by the total (the sum of all stages).
 */
PetscErrorCode printTimers(const char *const labels[], const PetscLogDouble times[], PetscInt n) {
  PetscFunctionBeginUser;

  /* Variables declaration */
  PetscLogDouble total = 0.0;

  for (PetscInt i = 0; i < n; i++) total += times[i];

  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "\n Timers (hh:mm:ss.sss, %% of total):\n"));
  for (PetscInt i = 0; i < n; i++) PetscCall(printTimerLine(labels[i], times[i], total));
  PetscCall(printTimerLine("Total", total, total));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief Prints the "Memory" section: peak resident set size per rank, per node and in total.
 *
 * Collective on MPI_COMM_WORLD; prints on PETSC_COMM_WORLD.
 */
PetscErrorCode printPeakMemory(void) {
  PetscFunctionBeginUser;
  struct rusage usage;
  double        rss, range[2], node, nodeMax, total;
  MPI_Comm      nodeComm;
  char          lo[32], hi[32], perNode[32], all[32];

  getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__)
  rss = (double)usage.ru_maxrss;
#else
  rss = 1024.0 * (double)usage.ru_maxrss;
#endif
  range[0] = -rss;
  range[1] = rss;
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, range, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD));
  PetscCallMPI(MPI_Allreduce(&rss, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
  PetscCallMPI(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm));
  PetscCallMPI(MPI_Allreduce(&rss, &node, 1, MPI_DOUBLE, MPI_SUM, nodeComm));
  PetscCallMPI(MPI_Comm_free(&nodeComm));
  PetscCallMPI(MPI_Allreduce(&node, &nodeMax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD));
  formatBytes(-range[0], lo, sizeof(lo));
  formatBytes(range[1], hi, sizeof(hi));
  formatBytes(nodeMax, perNode, sizeof(perNode));
  formatBytes(total, all, sizeof(all));
  PetscCall(logSection(PETSC_COMM_WORLD, "Memory (peak resident set size)"));
  PetscCall(logKvf(PETSC_COMM_WORLD, "Per rank (min / max)", "%s / %s", lo, hi));
  PetscCall(logKvStr(PETSC_COMM_WORLD, "Per node (max)", perNode));
  PetscCall(logKvStr(PETSC_COMM_WORLD, "All ranks", all));
  PetscFunctionReturn(PETSC_SUCCESS);
}
