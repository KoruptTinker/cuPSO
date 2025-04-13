#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <limits>
#include <pthread.h>
#include <random>

struct Particles {
  double *position;
  double *velocity;
  double *fitness;
  double *personal_best_position;
  double *personal_best;
  double global_best_position = std::numeric_limits<double>::max();
  double global_best = std::numeric_limits<double>::max();
  int particle_count;
};

struct Params {
  double w;
  double c1;
  double c2;

  double min_pos;
  double max_pos;

  double min_vel;
  double max_vel;
};

double fitness(double x) {
  return (10.0 * x) + (x * x) - 10.0 * std::cos(2.0 * M_PI * x);
}

void initialize_particles(Particles *p, Params *params) {

  std::mt19937 rng(static_cast<unsigned>(std::time(nullptr)));

  std::uniform_real_distribution<double> dist(params->min_pos, params->max_pos);

  std::uniform_real_distribution<double> dist_vel(params->min_vel,
                                                  params->max_vel);

  p->position = (double *)malloc(p->particle_count * sizeof(double));
  p->velocity = (double *)malloc(p->particle_count * sizeof(double));
  p->fitness = (double *)malloc(p->particle_count * sizeof(double));
  p->personal_best_position =
      (double *)malloc(p->particle_count * sizeof(double));
  p->personal_best = (double *)malloc(p->particle_count * sizeof(double));

  for (int i = 0; i < p->particle_count; i++) {
    p->position[i] = dist(rng);
    p->velocity[i] = dist_vel(rng);

    p->fitness[i] = fitness(p->position[i]);
    p->personal_best_position[i] = p->position[i];
    p->personal_best[i] = p->fitness[i];

    if (p->fitness[i] < p->global_best) {
      p->global_best = p->fitness[i];
      p->global_best_position = p->position[i];
    }
  }
}

void forward(Particles *p, Params *params) {
  std::mt19937 rng(static_cast<unsigned>(std::time(nullptr)));
  std::uniform_real_distribution<double> dist(0.0, 1.0);

  double c1 = params->c1;
  double c2 = params->c2;
  double w = params->w;
  for (int i = 0; i < p->particle_count; i++) {
    double position = p->position[i];
    double vel = p->velocity[i];
    double r1 = dist(rng);
    double r2 = dist(rng);
    double new_velocity =
        (w * vel) + (c1 * r1 * (p->personal_best_position[i] - position)) +
        (c2 * r2 * (p->global_best_position - position));

    if (new_velocity < params->min_vel)
      new_velocity = params->min_vel;
    if (new_velocity > params->max_vel)
      new_velocity = params->max_vel;

    double new_position = position + new_velocity;

    if (new_position < params->min_pos)
      new_position = params->min_pos;
    if (new_position > params->max_pos)
      new_position = params->max_pos;

    double new_fitness = fitness(new_position);

    p->position[i] = new_position;
    p->velocity[i] = new_velocity;
    p->fitness[i] = new_fitness;

    if (new_fitness < p->personal_best[i]) {
      p->personal_best[i] = new_fitness;
      p->personal_best_position[i] = new_position;
    }

    if (new_fitness < p->global_best) {
      p->global_best = new_fitness;
      p->global_best_position = new_position;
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

  p.particle_count = np;
  params.w = 1.0;
  params.c1 = 2.0;
  params.c2 = 2.0;
  params.min_pos = -15.0;
  params.max_pos = 15.0;
  params.min_vel = -1;
  params.max_vel = -params.min_vel;

  initialize_particles(&p, &params);

  for (int i = 0; i < n; i++) {
    forward(&p, &params);
  }

  std::cout << "Best value: " << p.global_best << std::endl;
  std::cout << "Best Position: " << p.global_best_position << std::endl;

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
