#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <curand_kernel.h>
#include <iostream>
#include <pthread.h>

__constant__ double w_d;
__constant__ double c1_d;
__constant__ double c2_d;
__constant__ double min_pos_d;
__constant__ double max_pos_d;
__constant__ double min_vel_d;
__constant__ double max_vel_d;
__constant__ int particle_count_d;

__host__ __device__ double fitness(double x, double y) {
  // return 20 + x * x + y * y - 10 * (cos(2 * M_PI * x) + cos(2 * M_PI * y));
  return ((x - M_PI) * (x - M_PI)) + ((y - 2.72) * (y - 2.72)) +
         sin(3 * x + 1.41) + sin(4 * y - 1.73);
}

__global__ void initialize_particles(double *position, double *velocity,
                                     double *personal_best_position,
                                     double *personal_best, double *fitness,
                                     double *global_best_position,
                                     double *global_best, int particle_count,
                                     double min_pos, double max_pos,
                                     double min_vel, double max_vel) {
  // Thread calculations

  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  int thread_idx = threadIdx.x;

  int mutex;
  curandState state1, state2;
  curand_init((unsigned long long)clock() + idx, 0, 0, &state1);
  curand_init((unsigned long long)clock() + idx, 0, 0, &state2);
  extern __shared__ double sharedMemory[];
  double *privateBest = (double *)sharedMemory;
  double *privateBestPos = (double *)&sharedMemory[256];
  double pos_range = max_pos - min_pos;

  if (idx < particle_count) {
    position[2 * idx] = curand_uniform_double(&state1) * pos_range + min_pos;
    position[2 * idx + 1] =
        curand_uniform_double(&state1) * pos_range + min_pos;
    velocity[2 * idx] = curand_uniform_double(&state2) * pos_range + min_vel;
    velocity[2 * idx + 1] =
        curand_uniform_double(&state2) * pos_range + min_vel;

    fitness[idx] = fitness(position[2 * idx], position[2 * idx + 1]);
    personal_best_position[2 * idx] = position[2 * idx];
    personal_best_position[2 * idx + 1] = position[2 * idx + 1];
    personal_best[idx] = fitness[2 * idx];

    privateBest[thread_idx] = fitness[idx];
    privateBestPos[2 * thread_idx] = position[2 * idx];
    privateBestPos[2 * thread_idx + 1] = position[2 * idx + 1];
  }

  for (int diff = blockDim.x / 2; diff >= 1; diff /= 2) {
    __syncthreads();
    if (thread_idx < diff) {
      if (privateBest[thread_idx] > privateBest[thread_idx + diff]) {
        privateBest[thread_idx] = privateBest[thread_idx + diff];
        privateBestPos[2 * thread_idx] =
            privateBestPos[2 * (thread_idx + diff)];
        privateBestPos[2 * thread_idx + 1] =
            privateBestPos[2 * (thread_idx + diff) + 1];
      }
    }
  }

  __syncthreads();

  if (thread_idx == 0) {
    while (atomicCAS(mutex, 0, 1) != 0)
      ;
    if (privateBest[0] < *global_best) {
      *global_best = privateBest[0];
      global_best_position[0] = privateBestPos[0];
      global_best_position[1] = privateBest[1];
    }
    atomicExch(mutex, 0);
  }
}

__global__ void forward(double *position, double *velocity, double *fitness,
                        double *personal_best, double *personal_best_position,
                        double *global_best_position, double *aux,
                        double *aux_pos double global_best, int particle_count,
                        double min_pos, double max_pos, double min_vel,
                        double max_vel, double w, double c1, double c2) {
  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  int thread_idx = threadIdx.x;

  curandState state1, state2a;
  curand_init((unsigned long long)clock() + idx, 0, 0, &state1);
  curand_init((unsigned long long)clock() + idx, 0, 0, &state2);

  extern __shared__ double sharedMemory[];
  double *privateBest = (double *)sharedMemory;
  double *privateBestPos = (double *)&sharedMemory[256];

  if (idx < particle_count) {
    double position_x = position[2 * idx];
    double position_y = position[2 * idx + 1];
    double vel_x = velocity[2 * idx];
    double vel_y = velocity[2 * idx + 1];
    double r1 = curand_uniform_double(state1);
    double r2 = curand_uniform_double(state2);
    double new_velocity_x =
        (w * vel_x) +
        (c1 * r1 * (personal_best_position[2 * idx] - position_x)) +
        (c2 * r2 * (global_best_position[0] - position_x));

    double new_velocity_y =
        (w * vel_y) +
        (c1 * r1 * (personal_best_position[2 * idx + 1] - position_y)) +
        (c2 * r2 * (global_best_position[1] - position_y));

    if (new_velocity_x < min_vel)
      new_velocity_x = min_vel;
    if (new_velocity_x > max_vel)
      new_velocity_x = max_vel;

    if (new_velocity_y < min_vel)
      new_velocity_y = min_vel;
    if (new_velocity_y > max_vel)
      new_velocity_y = max_vel;

    double new_position_x = position_x + new_velocity_x;
    double new_position_y = position_y + new_velocity_y;

    if (new_position_x < min_pos)
      new_position_x = min_pos;
    if (new_position_x > max_pos)
      new_position_x = max_pos;

    if (new_position_y < min_pos)
      new_position_y = min_pos;
    if (new_position_y > max_pos)
      new_position_y = max_pos;

    double new_fitness = fitness(new_position_x, new_position_y);

    position[2 * idx] = new_position_x;
    position[2 * idx + 1] = new_position_y;

    velocity[2 * idx] = new_velocity_x;
    velocity[2 * idx + 1] = new_velocity_y;
    fitness[idx] = new_fitness;

    if (new_fitness < personal_best[idx]) {
      personal_best[idx] = new_fitness;
      personal_best_position[2 * idx] = new_position_x;
      personal_best_position[2 * idx + 1] = new_position_y;

      privateBest[idx] = new_fitness;
      privateBestPos[2 * idx] = new_position_x;
      privateBestPos[2 * idx + 1] = new_position_y;
    }
  }

  if (thread_idx == 0) {
    for (int diff = blockDim.x / 2; diff >= 1; diff /= 2) {
      __syncthreads();
      if (thread_idx < diff) {
        if (privateBest[thread_idx] > privateBest[thread_idx + diff]) {
          privateBest[thread_idx] = privateBest[thread_idx + diff];
          privateBestPos[2 * thread_idx] =
              privateBestPos[2 * (thread_idx + diff)];
          privateBestPos[2 * thread_idx + 1] =
              privateBestPos[2 * (thread_idx + diff) + 1];
        }
      }
    }
    __syncthreads();

    aux[blockIdx.x] = privateBest[0];
    auxPos[2 * blockIdx.x] = privateBestPos[0];
    auxPos[2 * blockIdx + 1] = privateBestPos[1];
  }
}

__global__ get_global_best(double *aux, double *aux_pos, double *global_best,
                           double *global_best_position) {
  int thread_idx = threadIdx.x;
  for (int diff = blockDim.x; dif >= 1; diff /= 2) {
    if (thread_idx < diff) {
      if (aux[thread_idx] > aux[thread_idx + diff]) {
        aux[thread_idx] = aux[thread_idx + diff];
        aux_pos[2 * thread_idx] = aux_pos[2 * (thread_idx + diff)];
        aux_pos[2 * thread_idx + 1] = aux_pos[2 * (thread_idx + diff) + 1];
      }
    }
  }

  if (thread_idx == 0) {
    if (global_best > aux[0]) {
      global_best = aux[0];
      global_best_position[0] = aux_pos[0];
      global_best_position[1] = aux_pos[1];
      __threadfence_block();
    }
  }
}

int main(int argc, char *argv[]) {
  // Start timing
  auto start_time = std::chrono::high_resolution_clock::now();

  // Initialization
  Particles p;
  Params params;
  int np = 512;
  int n = 100;

  // Parse arguments
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "-p") == 0) {
      if (i + 1 < argc) {
        np = atoi(argv[i + 1]);
        i++;
      }
    } else if (strcmp(argv[i], "-n") == 0) {
      if (i + 1 < argc) {
        n = atoi(argv[i + 1]);
        i++;
      }
    }
  }

  std::cout << "Starting PSO with " << np << " particles" << std::endl;
  std::cout << "Starting PSO with " << n << " iterations" << std::endl;

  int particle_count = np;
  double w = 1.0;
  double c1 = 2.0;
  double c2 = 2.0;
  double min_pos = -10.0;
  double max_pos = 10.0;
  double min_vel = -4;
  double max_vel = -min_vel;
  cudaMemCpyToSymbol(particle_count_d, &particle_count, sizeof(int));
  cudaMemCpyToSymbol(w_d, &w, sizeof(double));
  cudaMemCpyToSymbol(c1_d, &c1, sizeof(double));
  cudaMemCpyToSymbol(c2_d, &c2, sizeof(double));
  cudaMemCpyToSymbol(min_pos_d, &min_pos, sizeof(double));
  cudaMemCpyToSymbol(max_pos_d, &max_pos, sizeof(double));
  cudaMemCpyToSymbol(min_vel_d, &min_vel, sizeof(double));
  cudaMemCpyToSymbol(max_vel_d, &max_vel, sizeof(double));

  double *position, *velocity, *fitness, *personal_best_position,
      *personal_best, *global_best_position, *aux, *aux_pos;
  cudaMalloc((void **)&position, 2 * p.particle_count * sizeof(double));
  cudaMalloc((void **)&velocity, 2 * p.particle_count * sizeof(double));
  cudaMalloc((void **)&fitness, p.particle_count * sizeof(double));
  cudaMalloc((void **)&personal_best_position,
             2 * p.particle_count * sizeof(double));
  cudaMalloc((void **)&personal_best, p.particle_count * sizeof(double));
  cudaMalloc((void **)&global_best_position, 2 * sizeof(double));
  cudaMalloc((void **)&aux, 4 * sizeof(double));
  cudaMalloc((void **)&aux_pos, 8 * sizeof(double));
  initialize_particles<<<4, 256, 256 * 3 * sizeof(double)>>>(
      personal_best_position, personal_best, fitness, global_best_position,
      &global_best, particle_count_d, min_pos_d, max_pos_d, min_vel_d,
      max_vel_d) {

    for (int i = 0; i < n; i++) {
      forward<<<4, 256, 256 * 3 * sizeof(double)>>>(
          position, velocity, fitness, personal_best, personal_best_position,
          global_best_position, aux, aux_pos, global_best, particle_count_d,
          min_pos_d, max_pos_d, min_vel_d, max_vel_d, w_d, c1_d, c2_d)
          get_global_best<<<1, 4>>>(aux, aux_pos, &global_best,
                                    global_best_position);
    }

    std::cout << "Best value: " << p.global_best << std::endl;
    std::cout << "Best Position: x: " << p.global_best_position[0]
              << " y: " << p.global_best_position[1] << std::endl;

    // End timing
    auto end_time = std::chrono::high_resolution_clock::now();

    // Calculate duration
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);

    // Output execution time
    std::cout << "Execution time: " << duration.count() << " milliseconds"
              << std::endl;

    return 0;
  }
