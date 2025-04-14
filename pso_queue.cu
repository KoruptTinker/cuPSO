#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <curand_kernel.h>
#include <iostream>
#include <limits>
#include <pthread.h>

__constant__ double w_d;
__constant__ double c1_d;
__constant__ double c2_d;
__constant__ double min_pos_d;
__constant__ double max_pos_d;
__constant__ double min_vel_d;
__constant__ double max_vel_d;
__constant__ int particle_count_d;

__device__ double fitness_function(double x, double y) {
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
  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  int thread_idx = threadIdx.x;

  extern __shared__ double sharedMemory[];
  double *privateBest = sharedMemory;
  double *privateBestPos = &sharedMemory[blockDim.x];
  privateBest[thread_idx] = INFINITY;

  double pos_range = max_pos - min_pos;
  double vel_range = max_vel - min_vel;
  if (idx < particle_count) {

    curandState state;
    curand_init((unsigned long long)clock() + idx * 17, 0, 0, &state);
    position[2 * idx] = curand_uniform_double(&state) * pos_range + min_pos;
    position[2 * idx + 1] = curand_uniform_double(&state) * pos_range + min_pos;
    velocity[2 * idx] = curand_uniform_double(&state) * vel_range + min_vel;
    velocity[2 * idx + 1] = curand_uniform_double(&state) * vel_range + min_vel;

    fitness[idx] = fitness_function(position[2 * idx], position[2 * idx + 1]);

    personal_best_position[2 * idx] = position[2 * idx];
    personal_best_position[2 * idx + 1] = position[2 * idx + 1];
    personal_best[idx] = fitness[idx];

    privateBest[thread_idx] = fitness[idx];
    privateBestPos[2 * thread_idx] = position[2 * idx];
    privateBestPos[2 * thread_idx + 1] = position[2 * idx + 1];
  }
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (thread_idx < stride) {
      if (privateBest[thread_idx] > privateBest[thread_idx + stride]) {
        privateBest[thread_idx] = privateBest[thread_idx + stride];
        privateBestPos[2 * thread_idx] =
            privateBestPos[2 * (thread_idx + stride)];
        privateBestPos[2 * thread_idx + 1] =
            privateBestPos[2 * (thread_idx + stride) + 1];
      }
    }
    __syncthreads();
  }

  if (thread_idx == 0 && idx < particle_count) {
    // Use atomicCAS for comparing and setting global best
    unsigned long long int old_val, assumed;
    assumed = __double_as_longlong(*global_best);
    do {
      old_val = assumed;
      if (__longlong_as_double(old_val) <= privateBest[0]) {
        break;
      }
      assumed = atomicCAS((unsigned long long int *)global_best, old_val,
                          __double_as_longlong(privateBest[0]));
    } while (assumed != old_val);

    if (assumed == old_val && __longlong_as_double(old_val) > privateBest[0]) {
      global_best_position[0] = privateBestPos[0];
      global_best_position[1] = privateBestPos[1];
    }
  }
}

__global__ void forward(double *position, double *velocity, double *fitness,
                        double *personal_best, double *personal_best_position,
                        double *global_best_position, double *aux,
                        double *aux_pos, double *global_best,
                        int particle_count, double min_pos, double max_pos,
                        double min_vel, double max_vel, double w, double c1,
                        double c2) {
  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  int thread_idx = threadIdx.x;

  __shared__ unsigned int queue_length;
  if (thread_idx == 0) {
    queue_length = 0;
  }

  extern __shared__ double sharedMemory[];
  double *privateBest = sharedMemory;
  double *privateBestPos = &sharedMemory[blockDim.x];

  if (thread_idx < blockDim.x) {
    privateBest[thread_idx] = INFINITY;
  }

  __syncthreads();

  if (idx < particle_count) {

    curandState state;
    curand_init((unsigned long long)clock() * (idx + 1) + idx, 0, 0, &state);

    double position_x = position[2 * idx];
    double position_y = position[2 * idx + 1];
    double vel_x = velocity[2 * idx];
    double vel_y = velocity[2 * idx + 1];

    double r1 = curand_uniform_double(&state);
    double r2 = curand_uniform_double(&state);

    double new_velocity_x =
        (w * vel_x) +
        (c1 * r1 * (personal_best_position[2 * idx] - position_x)) +
        (c2 * r2 * (global_best_position[0] - position_x));
    double new_velocity_y =
        (w * vel_y) +
        (c1 * r1 * (personal_best_position[2 * idx + 1] - position_y)) +
        (c2 * r2 * (global_best_position[1] - position_y));

    new_velocity_x = fmax(min_vel, fmin(max_vel, new_velocity_x));
    new_velocity_y = fmax(min_vel, fmin(max_vel, new_velocity_y));

    double new_position_x = position_x + new_velocity_x;
    double new_position_y = position_y + new_velocity_y;

    new_position_x = fmax(min_pos, fmin(max_pos, new_position_x));
    new_position_y = fmax(min_pos, fmin(max_pos, new_position_y));

    double new_fitness = fitness_function(new_position_x, new_position_y);

    position[2 * idx] = new_position_x;
    position[2 * idx + 1] = new_position_y;
    velocity[2 * idx] = new_velocity_x;
    velocity[2 * idx + 1] = new_velocity_y;
    fitness[idx] = new_fitness;

    if (new_fitness < personal_best[idx]) {
      personal_best[idx] = new_fitness;
      personal_best_position[2 * idx] = new_position_x;
      personal_best_position[2 * idx + 1] = new_position_y;

      if (new_fitness < *global_best) {
        unsigned int private_idx = atomicAdd(&queue_length, 1);
        if (private_idx < blockDim.x) {
          privateBest[private_idx] = new_fitness;
          privateBestPos[2 * private_idx] = new_position_x;
          privateBestPos[2 * private_idx + 1] = new_position_y;
        }
      }
    } else {
      privateBest[thread_idx] = personal_best[idx];
      privateBestPos[2 * thread_idx] = personal_best_position[2 * idx];
      privateBestPos[2 * thread_idx + 1] = personal_best_position[2 * idx + 1];
    }
  }

  __syncthreads();

  if (thread_idx == 0 && idx < particle_count) {
    double best_val = INFINITY;
    int best_idx = -1;

    for (unsigned int i = 0; i < queue_length && i < blockDim.x; i++) {
      if (privateBest[i] < best_val) {
        best_val = privateBest[i];
        best_idx = i;
      }
    }

    if (best_idx >= 0 && best_val < INFINITY) {
      aux[blockIdx.x] = best_val;
      aux_pos[2 * blockIdx.x] = privateBestPos[2 * best_idx];
      aux_pos[2 * blockIdx.x + 1] = privateBestPos[2 * best_idx + 1];
    } else {
      aux[blockIdx.x] = INFINITY;
    }
  }
}

__global__ void get_global_best(double *aux, double *aux_pos,
                                double *global_best,
                                double *global_best_position, int num_blocks) {
  int thread_idx = threadIdx.x;

  if (thread_idx < num_blocks) {
    __shared__ double shared_aux[256];
    __shared__ double shared_pos_x[256];
    __shared__ double shared_pos_y[256];

    if (thread_idx < num_blocks) {
      shared_aux[thread_idx] = aux[thread_idx];
      shared_pos_x[thread_idx] = aux_pos[2 * thread_idx];
      shared_pos_y[thread_idx] = aux_pos[2 * thread_idx + 1];
    }

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (thread_idx < stride && thread_idx + stride < num_blocks) {
        if (shared_aux[thread_idx] > shared_aux[thread_idx + stride]) {
          shared_aux[thread_idx] = shared_aux[thread_idx + stride];
          shared_pos_x[thread_idx] = shared_pos_x[thread_idx + stride];
          shared_pos_y[thread_idx] = shared_pos_y[thread_idx + stride];
        }
      }
      __syncthreads();
    }

    if (thread_idx == 0 && shared_aux[0] < INFINITY) {
      unsigned long long int old_val, assumed;
      assumed = __double_as_longlong(*global_best);
      do {
        old_val = assumed;
        if (__longlong_as_double(old_val) <= shared_aux[0]) {
          break;
        }
        assumed = atomicCAS((unsigned long long int *)global_best, old_val,
                            __double_as_longlong(shared_aux[0]));
      } while (assumed != old_val);

      if (assumed == old_val && __longlong_as_double(old_val) > shared_aux[0]) {
        global_best_position[0] = shared_pos_x[0];
        global_best_position[1] = shared_pos_y[0];
      }
    }
  }
}

int main(int argc, char *argv[]) {
  auto start_time = std::chrono::high_resolution_clock::now();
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
  double w = 0.729;
  double c1 = 1.49445;
  double c2 = 1.49445;
  double min_pos = -10.0;
  double max_pos = 10.0;
  double min_vel = -4.0;
  double max_vel = 4.0;

  cudaMemcpyToSymbol(particle_count_d, &particle_count, sizeof(int));
  cudaMemcpyToSymbol(w_d, &w, sizeof(double));
  cudaMemcpyToSymbol(c1_d, &c1, sizeof(double));
  cudaMemcpyToSymbol(c2_d, &c2, sizeof(double));
  cudaMemcpyToSymbol(min_pos_d, &min_pos, sizeof(double));
  cudaMemcpyToSymbol(max_pos_d, &max_pos, sizeof(double));
  cudaMemcpyToSymbol(min_vel_d, &min_vel, sizeof(double));
  cudaMemcpyToSymbol(max_vel_d, &max_vel, sizeof(double));

  cudaError_t err;

  double *d_position, *d_velocity, *d_fitness, *d_personal_best_position;
  double *d_personal_best, *d_global_best_position, *d_global_best;
  double *d_aux, *d_aux_pos;

  double *global_best_position = (double *)malloc(2 * sizeof(double));
  double *h_global_best = (double *)malloc(sizeof(double));
  *h_global_best = INFINITY;

  err = cudaMalloc((void **)&d_position, 2 * particle_count * sizeof(double));
  if (err != cudaSuccess) {
    std::cerr << "Failed to allocate d_position: " << cudaGetErrorString(err)
              << std::endl;
    return 1;
  }

  err = cudaMalloc((void **)&d_velocity, 2 * particle_count * sizeof(double));
  if (err != cudaSuccess) {
    std::cerr << "Failed to allocate d_velocity: " << cudaGetErrorString(err)
              << std::endl;
    return 1;
  }

  err = cudaMalloc((void **)&d_fitness, particle_count * sizeof(double));
  if (err != cudaSuccess) {
    std::cerr << "Failed to allocate d_fitness: " << cudaGetErrorString(err)
              << std::endl;
    return 1;
  }

  err = cudaMalloc((void **)&d_personal_best_position,
                   2 * particle_count * sizeof(double));
  if (err != cudaSuccess) {
    std::cerr << "Failed to allocate d_personal_best_position: "
              << cudaGetErrorString(err) << std::endl;
    return 1;
  }

  err = cudaMalloc((void **)&d_personal_best, particle_count * sizeof(double));
  if (err != cudaSuccess) {
    std::cerr << "Failed to allocate d_personal_best: "
              << cudaGetErrorString(err) << std::endl;
    return 1;
  }

  err = cudaMalloc((void **)&d_global_best_position, 2 * sizeof(double));
  if (err != cudaSuccess) {
    std::cerr << "Failed to allocate d_global_best_position: "
              << cudaGetErrorString(err) << std::endl;
    return 1;
  }

  err = cudaMalloc((void **)&d_global_best, sizeof(double));
  if (err != cudaSuccess) {
    std::cerr << "Failed to allocate d_global_best: " << cudaGetErrorString(err)
              << std::endl;
    return 1;
  }

  int threadsPerBlock = 256;
  int numBlocks = (particle_count + threadsPerBlock - 1) / threadsPerBlock;

  err = cudaMalloc((void **)&d_aux, numBlocks * sizeof(double));
  if (err != cudaSuccess) {
    std::cerr << "Failed to allocate d_aux: " << cudaGetErrorString(err)
              << std::endl;
    return 1;
  }

  err = cudaMalloc((void **)&d_aux_pos, 2 * numBlocks * sizeof(double));
  if (err != cudaSuccess) {
    std::cerr << "Failed to allocate d_aux_pos: " << cudaGetErrorString(err)
              << std::endl;
    return 1;
  }

  err = cudaMemcpy(d_global_best, h_global_best, sizeof(double),
                   cudaMemcpyHostToDevice);
  if (err != cudaSuccess) {
    std::cerr << "Failed to copy global best to device: "
              << cudaGetErrorString(err) << std::endl;
    return 1;
  }

  size_t sharedMemSize =
      threadsPerBlock * sizeof(double) + 2 * threadsPerBlock * sizeof(double);

  initialize_particles<<<numBlocks, threadsPerBlock, sharedMemSize>>>(
      d_position, d_velocity, d_personal_best_position, d_personal_best,
      d_fitness, d_global_best_position, d_global_best, particle_count, min_pos,
      max_pos, min_vel, max_vel);

  err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::cerr << "Error in initialize_particles kernel: "
              << cudaGetErrorString(err) << std::endl;
    return 1;
  }

  for (int i = 0; i < n; i++) {
    forward<<<numBlocks, threadsPerBlock, sharedMemSize>>>(
        d_position, d_velocity, d_fitness, d_personal_best,
        d_personal_best_position, d_global_best_position, d_aux, d_aux_pos,
        d_global_best, particle_count, min_pos, max_pos, min_vel, max_vel, w,
        c1, c2);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
      std::cerr << "Error in forward kernel: " << cudaGetErrorString(err)
                << std::endl;
      return 1;
    }

    get_global_best<<<1, numBlocks>>>(d_aux, d_aux_pos, d_global_best,
                                      d_global_best_position, numBlocks);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
      std::cerr << "Error in get_global_best kernel: "
                << cudaGetErrorString(err) << std::endl;
      return 1;
    }
  }

  err = cudaMemcpy(global_best_position, d_global_best_position,
                   2 * sizeof(double), cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) {
    std::cerr << "Failed to copy global best position to host: "
              << cudaGetErrorString(err) << std::endl;
    return 1;
  }

  err = cudaMemcpy(h_global_best, d_global_best, sizeof(double),
                   cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) {
    std::cerr << "Failed to copy global best to host: "
              << cudaGetErrorString(err) << std::endl;
    return 1;
  }

  std::cout << "Best value: " << *h_global_best << std::endl;
  std::cout << "Best Position: x: " << global_best_position[0]
            << " y: " << global_best_position[1] << std::endl;
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
      end_time - start_time);
  std::cout << "Execution time: " << duration.count() << " milliseconds"
            << std::endl;

  cudaFree(d_position);
  cudaFree(d_velocity);
  cudaFree(d_fitness);
  cudaFree(d_personal_best_position);
  cudaFree(d_personal_best);
  cudaFree(d_global_best_position);
  cudaFree(d_global_best);
  cudaFree(d_aux);
  cudaFree(d_aux_pos);

  free(global_best_position);
  free(h_global_best);
  return 0;
}
