# Experimental results

## Fresh MPI benchmark (portfolio implementation)

These measurements were supplied from actual executions of the updated program on the user's Windows computer. Each configuration was launched five times with identical numerical parameters. The program was run with `x = 2.0`, `N = 1,000,000` samples, and base seed `42`. Microsoft MPI reported version `10.1.12498.52`; `mpi4py` version was `4.1.2`. The Python environment used a CPython 3.12 wheel. CPU model and core count were not recorded.

The timer in the program starts on the Master after an MPI barrier and before task dispatch. It includes task distribution, worker computation, result collection, and Master-side aggregation. It excludes process launch, Python startup, MPI initialization, and the initial synchronization barrier.

### Timing summary

| MPI processes | Workers | Median (s) | Min (s) | Max (s) | Mean (s) | Sample SD (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 0.342206 | 0.336049 | 0.352926 | 0.342608 | 0.006699 |
| 4 | 3 | 0.119327 | 0.113809 | 0.121110 | 0.118600 | 0.002811 |
| 8 | 7 | 0.079328 | 0.072055 | 0.080096 | 0.077612 | 0.003402 |

The median is used as the representative time because it is less sensitive to an unusually fast or slow trial than the arithmetic mean. The full 15 timing observations are available in [`benchmark_runs.csv`](benchmark_runs.csv).

### Relative speedup and worker efficiency

The baseline is the two-process MPI configuration (one Master and one Worker), not a separate serial implementation. For a configuration with `W` workers:

- Relative speedup: `S_W = median_time_1_worker / median_time_W_workers`.
- Worker-normalized efficiency: `E_W = S_W / W × 100%`.

| MPI processes | Workers | Relative speedup | Worker efficiency |
|---:|---:|---:|---:|
| 2 | 1 | 1.00× | 100.00% |
| 4 | 3 | 2.87× | 95.59% |
| 8 | 7 | 4.31× | 61.63% |

Using the median times, the seven-worker configuration achieved a relative speedup of **4.31×** over the one-worker MPI baseline and reduced median elapsed time by **76.82%**. This is relative MPI scaling, not conventional speedup against a sequential program. A sequential implementation and serial timing are required before claiming conventional parallel speedup.

The efficiency decreases at seven workers, indicating diminishing returns as worker count increases. Possible contributors include task dispatch and result collection, master-side coordination, process scheduling, and contention for hardware resources. CPU model and core count were not recorded, so the results should not be generalized to other machines.

### Numerical accuracy and reproducibility

The exact value for `x = 2` is `1 - cos(2) = 1.416146836547`. The five repeated launches for each fixed process count and seed returned exactly the same approximation and absolute error, confirming deterministic reproducibility for each configuration. Different process counts produce different sample partitions and random streams, so their estimates need not be identical.

| MPI processes | Approximation | Exact value | Absolute error |
|---:|---:|---:|---:|
| 2 | 1.417340893445 | 1.416146836547 | 0.0011940568982 |
| 4 | 1.416579518996 | 1.416146836547 | 0.000432682448744 |
| 8 | 1.416660981739 | 1.416146836547 | 0.000514145191628 |

Monte Carlo error is stochastic and is not expected to decrease monotonically as the number of workers changes. For a fixed total sample count, changing the worker count changes the partitioning and streams.

### Historical assignment measurements

The original assignment report contained a separate sample-count experiment and a one-run scaling experiment. Those values are preserved as historical data in [`original_assignment_accuracy.csv`](original_assignment_accuracy.csv) and [`original_assignment_scaling.csv`](original_assignment_scaling.csv). They are not mixed with the fresh portfolio benchmark above because they were collected using the earlier implementation and a different sample count.

### Reproduction commands (Windows PowerShell)

```powershell
1..5 | ForEach-Object {
    mpiexec -n 2 .\.venv-mpi\Scripts\python.exe .\monte_carlo_mpi.py 2.0 1000000 --seed 42
}

1..5 | ForEach-Object {
    mpiexec -n 4 .\.venv-mpi\Scripts\python.exe .\monte_carlo_mpi.py 2.0 1000000 --seed 42
}

1..5 | ForEach-Object {
    mpiexec -n 8 .\.venv-mpi\Scripts\python.exe .\monte_carlo_mpi.py 2.0 1000000 --seed 42
}
```
