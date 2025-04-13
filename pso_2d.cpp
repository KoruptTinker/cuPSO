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
  double **position;
  double **velocity;
  double *fitness;
  double **personal_best_position;
  double *personal_best;
  double *global_best_position;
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

double fitness(double x, double y) {
  // return 20 + x * x + y * y - 10 * (cos(2 * M_PI * x) + cos(2 * M_PI * y));
  return ((x - M_PI) * (x - M_PI)) + ((y - 2.72) * (y - 2.72)) +
         sin(3 * x + 1.41) + sin(4 * y - 1.73);
}

void initialize_particles(Particles *p, Params *params) {

  std::mt19937 rng(static_cast<unsigned>(std::time(nullptr)));

  std::uniform_real_distribution<double> dist(params->min_pos, params->max_pos);

  std::uniform_real_distribution<double> dist_vel(params->min_vel,
                                                  params->max_vel);

  p->position = (double **)malloc(p->particle_count * sizeof(double *));
  p->velocity = (double **)malloc(p->particle_count * sizeof(double *));
  p->fitness = (double *)malloc(p->particle_count * sizeof(double));
  p->personal_best_position =
      (double **)malloc(p->particle_count * sizeof(double *));
  p->personal_best = (double *)malloc(p->particle_count * sizeof(double));
  p->global_best_position = (double *)malloc(2 * sizeof(double));

  for (int i = 0; i < p->particle_count; i++) {
    p->position[i] = (double *)malloc(2 * sizeof(double));
    p->velocity[i] = (double *)malloc(2 * sizeof(double));
    p->personal_best_position[i] = (double *)malloc(2 * sizeof(double));
  }

  for (int i = 0; i < p->particle_count; i++) {
    p->position[i][0] = dist(rng);
    p->position[i][1] = dist(rng);
    p->velocity[i][0] = dist_vel(rng);
    p->velocity[i][1] = dist_vel(rng);

    p->fitness[i] = fitness(p->position[i][0], p->position[i][1]);
    p->personal_best_position[i][0] = p->position[i][0];
    p->personal_best_position[i][1] = p->position[i][1];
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
    double position_x = p->position[i][0];
    double position_y = p->position[i][1];
    double vel_x = p->velocity[i][0];
    double vel_y = p->velocity[i][1];
    double r1 = dist(rng);
    double r2 = dist(rng);
    double new_velocity_x =
        (w * vel_x) +
        (c1 * r1 * (p->personal_best_position[i][0] - position_x)) +
        (c2 * r2 * (p->global_best_position[0] - position_x));

    double new_velocity_y =
        (w * vel_y) +
        (c1 * r1 * (p->personal_best_position[i][1] - position_y)) +
        (c2 * r2 * (p->global_best_position[1] - position_y));

    if (new_velocity_x < params->min_vel)
      new_velocity_x = params->min_vel;
    if (new_velocity_x > params->max_vel)
      new_velocity_x = params->max_vel;

    if (new_velocity_y < params->min_vel)
      new_velocity_y = params->min_vel;
    if (new_velocity_y > params->max_vel)
      new_velocity_y = params->max_vel;

    double new_position_x = position_x + new_velocity_x;
    double new_position_y = position_y + new_velocity_y;

    if (new_position_x < params->min_pos)
      new_position_x = params->min_pos;
    if (new_position_x > params->max_pos)
      new_position_x = params->max_pos;

    if (new_position_y < params->min_pos)
      new_position_y = params->min_pos;
    if (new_position_y > params->max_pos)
      new_position_y = params->max_pos;

    double new_fitness = fitness(new_position_x, new_position_y);

    p->position[i][0] = new_position_x;
    p->position[i][1] = new_position_y;

    p->velocity[i][0] = new_velocity_x;
    p->velocity[i][1] = new_velocity_y;
    p->fitness[i] = new_fitness;

    if (new_fitness < p->personal_best[i]) {
      p->personal_best[i] = new_fitness;
      p->personal_best_position[i][0] = new_position_x;
      p->personal_best_position[i][1] = new_position_y;
    }

    if (new_fitness < p->global_best) {
      p->global_best = new_fitness;
      p->global_best_position[0] = new_position_x;
      p->global_best_position[1] = new_position_y;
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
  params.min_pos = -10.0;
  params.max_pos = 10.0;
  params.min_vel = -4;
  params.max_vel = -params.min_vel;

  initialize_particles(&p, &params);

  for (int i = 0; i < n; i++) {
    forward(&p, &params);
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
