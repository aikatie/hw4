#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include "vector.h"
#include "config.h"

#define cudaCheckError(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true) {
   if (code != cudaSuccess) {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

__global__ void compute_kernel(vector3* pos, vector3* vel, double* mass, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double acc[3] = {0.0, 0.0, 0.0};
    double myPos[3] = {pos[i][0], pos[i][1], pos[i][2]};

    for (int j = 0; j < n; j++) {
        if (i == j) continue;

        double dist[3];
        dist[0] = myPos[0] - pos[j][0];
        dist[1] = myPos[1] - pos[j][1];
        dist[2] = myPos[2] - pos[j][2];

        double mag_sq = dist[0]*dist[0] + dist[1]*dist[1] + dist[2]*dist[2];
        double mag = sqrt(mag_sq);

        if (mag_sq < 1e-10) continue;

        double accelmag = -1.0 * GRAV_CONSTANT * mass[j] / mag_sq;

        acc[0] += (accelmag * dist[0]) / mag;
        acc[1] += (accelmag * dist[1]) / mag;
        acc[2] += (accelmag * dist[2]) / mag;
    }

    vel[i][0] += acc[0] * INTERVAL;
    vel[i][1] += acc[1] * INTERVAL;
    vel[i][2] += acc[2] * INTERVAL;

    pos[i][0] += vel[i][0] * INTERVAL;
    pos[i][1] += vel[i][1] * INTERVAL;
    pos[i][2] += vel[i][2] * INTERVAL;
}

extern "C" void initDeviceMemory() {
    size_t vecSize = NUMENTITIES * sizeof(vector3);
    size_t dblSize = NUMENTITIES * sizeof(double);

    cudaCheckError(cudaMalloc((void**)&d_hPos, vecSize));
    cudaCheckError(cudaMalloc((void**)&d_hVel, vecSize));
    cudaCheckError(cudaMalloc((void**)&d_mass, dblSize));

    cudaCheckError(cudaMemcpy(d_hPos, hPos, vecSize, cudaMemcpyHostToDevice));
    cudaCheckError(cudaMemcpy(d_hVel, hVel, vecSize, cudaMemcpyHostToDevice));
    cudaCheckError(cudaMemcpy(d_mass, mass, dblSize, cudaMemcpyHostToDevice));
}

extern "C" void retrieveResults() {
    size_t vecSize = NUMENTITIES * sizeof(vector3);
    cudaCheckError(cudaMemcpy(hPos, d_hPos, vecSize, cudaMemcpyDeviceToHost));
    cudaCheckError(cudaMemcpy(hVel, d_hVel, vecSize, cudaMemcpyDeviceToHost));
    
    cudaFree(d_hPos);
    cudaFree(d_hVel);
    cudaFree(d_mass);
}

extern "C" void compute() {
    int threadsPerBlock = 256;
    int blocksPerGrid = (NUMENTITIES + threadsPerBlock - 1) / threadsPerBlock;

    compute_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_hPos, d_hVel, d_mass, NUMENTITIES);
    cudaCheckError(cudaGetLastError());
    cudaDeviceSynchronize();
}