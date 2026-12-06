#!/usr/bin/env python3
"""Distributed Monte Carlo integration using MPI and a Master-Worker model.

Estimate I(x) = integral_0^x sin(t) dt with independent random samples.
Run with, for example:
    mpiexec -n 4 python monte_carlo_mpi.py 2.0 100000 --seed 42
"""

from __future__ import annotations

import argparse
import math
import secrets

from mpi4py import MPI

from monte_carlo_core import compute_partial_sum, distribute_samples, estimate_integral

TASK_TAG = 1
RESULT_TAG = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate the integral of sin(t) from 0 to x using MPI."
    )
    parser.add_argument("x", nargs="?", type=float, default=2.0,
                        help="upper integration limit (default: 2.0)")
    parser.add_argument("samples", nargs="?", type=int, default=1_000_000,
                        help="total number of Monte Carlo samples (default: 1000000)")
    parser.add_argument("--seed", type=int, default=None,
                        help="non-negative base random seed for reproducible runs")
    args = parser.parse_args()

    if not math.isfinite(args.x):
        parser.error("x must be a finite number")
    if args.samples <= 0:
        parser.error("samples must be a positive integer")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be non-negative")
    return args


def main() -> int:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    process_count = comm.Get_size()

    if process_count < 2:
        if rank == 0:
            print("Error: run with at least 2 MPI processes (1 Master + 1 Worker).")
        return 2

    args = parse_args()
    worker_count = process_count - 1

    # Rank 0 chooses a seed when the user does not provide one; all ranks receive it.
    base_seed = args.seed if rank == 0 and args.seed is not None else None
    if rank == 0 and base_seed is None:
        base_seed = secrets.randbits(64)
    base_seed = comm.bcast(base_seed, root=0)

    # Synchronize before timing the end-to-end Master-Worker execution.
    comm.Barrier()

    if rank == 0:
        start_time = MPI.Wtime()
        sample_counts = distribute_samples(args.samples, worker_count)

        for worker_rank, local_count in enumerate(sample_counts, start=1):
            worker_seed = base_seed + worker_rank
            comm.send((args.x, local_count, worker_seed), dest=worker_rank, tag=TASK_TAG)

        total_sum = 0.0
        total_samples = 0
        for worker_rank in range(1, process_count):
            local_sum, local_count = comm.recv(source=worker_rank, tag=RESULT_TAG)
            total_sum += local_sum
            total_samples += local_count

        if total_samples != args.samples:
            raise RuntimeError(
                f"sample accounting mismatch: expected {args.samples}, received {total_samples}"
            )

        approximation = estimate_integral(args.x, total_sum, total_samples)
        exact_value = 1.0 - math.cos(args.x)
        absolute_error = abs(approximation - exact_value)
        elapsed = MPI.Wtime() - start_time

        print("Monte Carlo Integration with MPI")
        print("---------------------------------")
        print(f"Integration limit (x) : {args.x}")
        print(f"Total samples         : {total_samples:,}")
        print(f"MPI processes         : {process_count}")
        print(f"Worker processes      : {worker_count}")
        print(f"Base random seed      : {base_seed}")
        print(f"Approximation         : {approximation:.12f}")
        print(f"Exact value           : {exact_value:.12f}")
        print(f"Absolute error        : {absolute_error:.12g}")
        print(f"Elapsed time          : {elapsed:.6f} seconds")
    else:
        local_x, local_count, worker_seed = comm.recv(source=0, tag=TASK_TAG)
        local_sum = compute_partial_sum(local_x, local_count, worker_seed)
        comm.send((local_sum, local_count), dest=0, tag=RESULT_TAG)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
