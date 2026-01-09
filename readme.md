# Parallel Particle Swarm Optimization (PSO)

## Overview

This project implements Particle Swarm Optimization from scratch in C++, then parallelizes it on the GPU with CUDA. Rather than jumping straight to the fastest possible design, I built four versions, each one attacking a bottleneck the previous one exposed:

- **Serial PSO** (`pso.cpp`): a plain CPU implementation that serves as the correctness check and the performance baseline.
- **Naive CUDA PSO** (`pso_naive.cu`): particle updates and fitness evaluations offloaded to the GPU, with a separate reduction kernel finding the global best every iteration.
- **Shared Memory Queue PSO** (`pso_queue.cu`): each thread block keeps a small "queue" of its best candidates in shared memory, so most of the bookkeeping never touches global memory.
- **Locked Queue PSO** (`pso_locked_queue.cu`): a fused kernel that runs the entire iteration loop on the GPU. An atomic lock (via `atomicCAS`) lets any block push a new global best on the fly — no reduction kernel, no synchronization barrier between iterations.

## Building the Project

```bash
# Compile serial version
g++ pso.cpp -o serial.o
# Run the program 
./serial.o -n 1000 -p 2048

# Compile CUDA naive version
nvcc pso_naive.cu -o naive.o
# Run the program 
./naive.o -n 1000 -p 2048

# Compile CUDA shared memory queue version
nvcc pso_queue.cu -o queue.o
# Run the program 
./queue.o -n 1000 -p 2048

# Compile CUDA locked queue version
nvcc pso_locked_queue.cu -o lock.o
# Run the program 
./lock.o -n 1000 -p 2048
```

## Benchmark Setup

All versions minimize the 2D Rastrigin function:

`f(x, y) = 20 + (x² − 10·cos(2πx)) + (y² − 10·cos(2πy))`, with `x, y ∈ [−5.12, 5.12]`

The global minimum is 0 at the origin, but the cosine terms litter the landscape with local minima, so a solver can't simply coast downhill to the answer — which makes it a good stress test for whether a parallel version still searches properly.

Every run used T = 100,000 iterations, with swarm sizes doubling from 128 up to 65,536 particles. Tests ran on an ARC cluster node with an NVIDIA RTX 4060 Ti (16 GB). All variants started from the same initial swarm, and runs were repeated to average out the randomness inherent to PSO.

## Results

![Execution time vs. swarm size, plotted on a logarithmic scale](execution_time_log_scale.png)

| Particles | CPU (s) | GPU-Naive (s) | GPU-SharedQueue (s) | GPU-QueueWithLock (s) |
|----------:|--------:|--------------:|--------------------:|----------------------:|
| 128       | 3       | 0.810         | 0.737               | 0.312                 |
| 256       | 5.388   | 0.895         | 0.808               | 0.354                 |
| 512       | 9.916   | 0.906         | 0.814               | 0.380                 |
| 1024      | 19.084  | 0.912         | 0.820               | 0.412                 |
| 2048      | 39.662  | 0.921         | 0.825               | 0.452                 |
| 4096      | 80.733  | 0.933         | 0.842               | 0.534                 |
| 8192      | 16.2574 | 0.960         | 0.850               | 0.592                 |
| 16384     | 327.299 | 1.382        | 1.221               | 0.732                 |
| 32768     | 653.776 | 2.100        | 1.971               | 0.931                 |
| 65536     | 1321.809 | 3.613       | 3.477               | 1.267                 |

A few things jump out of these numbers:

- **The serial version scales brutally.** Doubling the swarm roughly doubles the runtime, and at 65,536 particles it needs about 22 minutes (1,321.8 s) per run — exactly the kind of workload that motivated this project.
- **Even naive offloading is a huge win.** One thread per particle keeps the naive CUDA version under 4 seconds at the largest swarm size, though the cost of per-iteration reductions and host↔device traffic is still visible in the numbers.
- **Shared memory trims things further.** Keeping candidate comparisons inside each block cuts global memory traffic, bringing the largest run down from 3.613 s to 3.477 s.
- **The fused kernel with atomic locks runs away with it.** At 65,536 particles it finishes in 1.267 s — more than twice as fast as the queue version and roughly 1,043× faster than the CPU baseline. The reason it works so well: once the swarm starts converging, improvements to the global best become rare, so lock contention mostly vanishes and blocks just sprint through their iterations.

Just as important, every parallel version still converged on Rastrigin's optimum quickly. None of the speedups came at the cost of correctness.

The full write-up — algorithm details, kernel design, and analysis — lives in `ParallelSystemsFinalReport.pdf`.

## Takeaways

The biggest lesson from this project: parallelizing PSO isn't just about throwing threads at the problem. The naive GPU version showed that raw thread count only gets you part of the way there. The real gains came from cutting communication — moving candidate tracking into shared memory, shrinking the reduction, and finally dissolving the iteration barrier entirely with an atomic lock on the global best.

## Author

- Brijesh Kumar Bhayana — bkbhayan@ncsu.edu
