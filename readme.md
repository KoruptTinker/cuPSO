# Parallel Particle Swarm Optimization (PSO)

## Overview

This project implements Particle Swarm Optimization (PSO) from scratch in C++ and parallelizes it using CUDA. Four implementations are provided:

- **Serial PSO:** Standard CPU-based PSO implementation (file: pso.cpp)
- **Naive CUDA PSO:** Basic GPU parallelization using CUDA (file: pso_naive.cu)
- **Shared Memory CUDA PSO (Queue):** GPU optimization using shared memory to enhance performance (file: pso_queue.cu)
- **Locked Queue CUDA PSO:** Advanced GPU optimization incorporating atomic locks for global best updates (file: pso_locked_queue.cu)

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

## Results

Detailed performance comparisons among implementations can be found in the project's report.

## Author

- Brijesh Kumar Bhayana
