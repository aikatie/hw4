#include "config.h"
#include "vector.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern vector3 hPos[NUMENTITIES];
extern vector3 hVel[NUMENTITIES];
extern double mass[NUMENTITIES];

__global__ void computeAccelsKernel(const vector3 *pos, const double *m,
                                    vector3 *accels, int n) {
  int i = blockIdx.y * blockDim.y + threadIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n || j >= n)
    return;

  if (i == j) {
    FILL_VECTOR(accels[i * n + j], 0.0, 0.0, 0.0);
  } else {
    vector3 distance;
    for (int k = 0; k < 3; k++)
      distance[k] = pos[i][k] - pos[j][k];

    double magnitude_sq = distance[0] * distance[0] +
                          distance[1] * distance[1] + distance[2] * distance[2];

    double magnitude = sqrt(magnitude_sq);

    double accelmag = -1.0 * GRAV_CONSTANT * m[j] / magnitude_sq;

    FILL_VECTOR(accels[i * n + j], accelmag * distance[0] / magnitude,
                accelmag * distance[1] / magnitude,
                accelmag * distance[2] / magnitude);
  }
}

__global__ void sumAndUpdateKernel(vector3 *pos, vector3 *vel,
                                   const vector3 *accels, double dt, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;

  vector3 accel_sum = {0.0, 0.0, 0.0};

  for (int j = 0; j < n; j++) {
    for (int k = 0; k < 3; k++) {
      accel_sum[k] += accels[i * n + j][k];
    }
  }

  for (int k = 0; k < 3; k++) {
    vel[i][k] += accel_sum[k] * dt;
    pos[i][k] += vel[i][k] * dt;
  }
}

void compute() {
  int n = NUMENTITIES;
  double dt = INTERVAL;

  size_t vecBytes = (size_t)n * sizeof(vector3);
  size_t massBytes = (size_t)n * sizeof(double);
  size_t accelBytes = (size_t)n * (size_t)n * sizeof(vector3);

  vector3 *dPos = NULL;
  vector3 *dVel = NULL;
  vector3 *dAcc = NULL;
  double *dMass = NULL;

  cudaMalloc(&dPos, vecBytes);
  cudaMalloc(&dVel, vecBytes);
  cudaMalloc(&dMass, massBytes);
  cudaMalloc(&dAcc, accelBytes);

  cudaMemcpy(dPos, hPos, vecBytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dVel, hVel, vecBytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dMass, mass, massBytes, cudaMemcpyHostToDevice);

  dim3 block2D(16, 16);
  dim3 grid2D((n + block2D.x - 1) / block2D.x, (n + block2D.y - 1) / block2D.y);

  int threadsPerBlock = 256;
  int numBlocks = (n + threadsPerBlock - 1) / threadsPerBlock;
  computeAccelsKernel<<<grid2D, block2D>>>(dPos, dMass, dAcc, n);

  sumAndUpdateKernel<<<numBlocks, threadsPerBlock>>>(dPos, dVel, dAcc, dt, n);

  cudaDeviceSynchronize();

  cudaMemcpy(hPos, dPos, vecBytes, cudaMemcpyDeviceToHost);
  cudaMemcpy(hVel, dVel, vecBytes, cudaMemcpyDeviceToHost);

  cudaFree(dPos);
  cudaFree(dVel);
  cudaFree(dMass);
  cudaFree(dAcc);
}
