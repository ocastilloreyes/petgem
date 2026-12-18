# Extrae tracing

Configuration, smoke and trace check for the kernels built with `make USE_EXTRAE=1`
(`build/*.extrae`), traced with [Extrae](https://tools.bsc.es/extrae) and read with
[Paraver](https://tools.bsc.es/paraver).

## Files

| File                 | Purpose                                                                                          |
|----------------------|--------------------------------------------------------------------------------------------------|
| `extrae.xml`         | Extrae configuration: MPI events, PAPI_TOT_INS and PAPI_TOT_CYC counters, buffer of 1 000 000 events per rank, detail mode (`<burst>` disabled), `TRACE.*` in the current directory. `home` is the Extrae path of the CI image. |
| `petgem_phases.cfg`  | Paraver configuration: timeline of the phase events and time per phase and rank.                |
| `petgem_steps.cfg`   | Same for the step events (type 1001).                                                            |
| `petgem_operations.cfg` | Same for the operation events (type 1002).                                                    |
| `smoke.sh`           | Runs `fm.csem`, `fm.mt`, `fm.tdcsem` and `im.mt` (2 teams) Extrae builds on the test bundles, merges each trace and checks its events and timers. |
| `check_trace.py`     | Checks the PETGEM events of a merged trace (`.prv` + `.pcf`) and, with `--log`, the report timers. |

## Events

The event types, values and labels are defined in `include/trace.h` and `src/trace.c`. The
kernels write the labels into the trace and `mpi2prv` copies them to the `.pcf`. The tables of
values are in the forward-modeling manual (Extrae profiling).

| Type        | Label                     | Values                                           |
|-------------|---------------------------|--------------------------------------------------|
| 1000        | PETGEM phase              | `TracePhase`, opened by `runtime.c`              |
| 1001        | PETGEM step               | `TraceStep`, opens inside a phase                |
| 1002        | PETGEM operation          | `TraceOperation`, opens inside a step            |
| 1010-1017   | PETGEM L-BFGS iteration, evaluation, frequency, transmitter, time step, KSP iterations, right-hand sides, team | numbers, no labelled values |

Phase values:

| Value | Label             | PETSc log stage                                   |
|-------|-------------------|---------------------------------------------------|
| 0     | End               | -                                                 |
| 1     | Initialization    | -                                                 |
| 2     | Header            | -                                                 |
| 3     | Read parameters   | Read parameters                                   |
| 4     | Load input bundle | Load input bundle                                 |
| 5     | Setup grid        | Setup grid                                        |
| 6     | Assembly          | Assembly                                          |
| 7     | Linear solve      | Linear solve                                      |
| 8     | Output            | Field interpolation (CSEM), MT responses (fm.mt)  |
| 9     | Run summary       | -                                                 |

Value 1 starts after `PetscInitialize`. Value 7 holds the time stepping of `fm.tdcsem` and the
inversion of `im.csem` and `im.mt`, which open no values 6 and 8. A phase may open more than once
(`PHASE_PARSE` in the inversion kernels, `PHASE_OUTPUT` in `fm.tdcsem`).

Steps are opened by the kernel drivers and by the functions they call once per phase
(`loadModelInputs`, the response functions, `runInversion`, `lbfgsOptimize`); operations by the
functions that do the work (HDF5 I/O, integration, assembly, solves, interpolation, gradient,
team exchanges). The steps of each kernel are listed in the forward-modeling manual.

`check_trace.py` checks that every type and every value of types 1000-1002 is labelled, that
each of these types alternates between a value and 0 on every thread, that a step is open only
inside a phase and an operation only inside a step, and that every thread opens the phase values
of `--expect` (default `1-9`; `1-5,7,9` for the inversion kernels). With `--log run.log` it
compares the timers of the report with the event times of task 1 thread 1 (rank 0), within
`--rtol` (default 0.02) or `--atol` (default 0.05 s):

| Kernels   | Timer                | Events                                     |
|-----------|----------------------|--------------------------------------------|
| all       | Load + grid          | phases 3-5                                 |
| forward   | Assembly             | phase 6                                    |
| forward   | Linear solve         | phase 7                                    |
| forward   | output timer         | phase 8                                    |
| forward   | Total                | phases 3-8                                 |
| inversion | Setup                | step 21 (Inversion setup)                  |
| inversion | Linear solve         | operations 10-12 outside step 21           |
| inversion | Total - Load + grid  | phase 7                                    |

## Smoke

```sh
make USE_EXTRAE=1 all
bash tests/extrae/smoke.sh build
```

The CI runs it in the `release-check` job. It needs `EXTRAE_HOME`, builds the missing bundles
and writes the traces to a temporary directory.

## Profiling run

```sh
export EXTRAE_CONFIG_FILE=$PWD/tests/extrae/extrae.xml
export LD_LIBRARY_PATH=$EXTRAE_HOME/lib:$LD_LIBRARY_PATH
mpirun -n 4 build/fm.csem.extrae -options_file examples/fm_csem_unit_cube/configs/params_p1.txt \
    -input_filename examples/fm_csem_unit_cube/outputs/input.h5 -order 1 > run.log

${EXTRAE_HOME}/bin/mpi2prv -f TRACE.mpits -o petgem.prv
python3 tests/extrae/check_trace.py petgem.prv --log run.log
```

Open `petgem.prv` in Paraver and load `petgem_phases.cfg`, `petgem_steps.cfg` or
`petgem_operations.cfg`. Without the GUI, `paramedir petgem.prv tests/extrae/petgem_steps.cfg`
writes the time per step and rank.

## Slurm

`scripts/mn5/run_extrae.slurm` runs `build/<kernel>.extrae` in a Slurm job from an example
directory, merges the trace into `outputs/extrae_<kernel>_<job id>/`, runs
`check_trace.py --log` and, with `paramedir` in the `PATH`, writes the time per phase, step and
operation and rank. `OVERHEAD=1` first runs the uninstrumented binary with the same options and
prints both totals. `MODE=burst` records only the computation bursts longer than 500 us and MPI
statistics, with every PETGEM event. Detail mode is for short forward runs; inversions and time
stepping use `MODE=burst`. A traced rank holds the Extrae buffer on top of the kernel memory.
Usage and variables are in the header of the script.
