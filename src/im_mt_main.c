/*
 * Filename: im_mt_main.c
 * Author: Octavio Castillo Reyes (UPC/BSC)
 * Date: 2026-11-26
 *
 * Description:
 * Entry point of the im.mt binary; the kernel lives in src/im_mt.c.
 */

/* PETGEM functions */
#include "kernels.h"

/**
 * @brief Entry point of the im.mt binary.
 *
 * Forwards the command line to runMtInverse().
 *
 * @param[in] argc  Argument count.
 * @param[in] argv  Argument vector.
 *
 * @return int Exit status returned by runMtInverse().
 */
int main(int argc, char **argv) {
  return runMtInverse(argc, argv);
}
