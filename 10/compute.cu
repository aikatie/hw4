#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include "vector.h"
#include "config.h"

// Host memory pointers (defined in nbody.c)
extern vector3 *hVel;
extern vector3 *hPos;
extern double *mass;

// Device memory pointers (declared here)
vector3 *d_hVel;
vector3 *d_hPos;
double *d_mass;

// Single-kernel approach: each thread handles one entity i
// and loops over all j to accumulate acceleration. This
// avoids allocating an O(N^2) acceleration matrix on device
// and prevents grid-dimension / memory blowups when N grows.
__global__ void computeStep(vector3 *d_pos, vector3 *d_vel, double *d_mass, int numentities) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numentities) return;

    double ax = 0.0, ay = 0.0, az = 0.0;
    for (int j = 0; j < numentities; j++) {
        if (i == j) continue;
        double dx = d_pos[i][0] - d_pos[j][0];
        double dy = d_pos[i][1] - d_pos[j][1];
        double dz = d_pos[i][2] - d_pos[j][2];
        double mag2 = dx*dx + dy*dy + dz*dz;
        double mag = sqrt(mag2);
        // avoid division by zero
        if (mag2 == 0.0 || mag == 0.0) continue;
        double accelmag = -1.0 * GRAV_CONSTANT * d_mass[j] / mag2;
        ax += accelmag * dx / mag;
        ay += accelmag * dy / mag;
        az += accelmag * dz / mag;
    }

    d_vel[i][0] += ax * INTERVAL;
    d_vel[i][1] += ay * INTERVAL;
    d_vel[i][2] += az * INTERVAL;

    d_pos[i][0] += d_vel[i][0] * INTERVAL;
    d_pos[i][1] += d_vel[i][1] * INTERVAL;
    d_pos[i][2] += d_vel[i][2] * INTERVAL;
}

// Initialize device memory and copy data from host
extern "C" void initGPU() {
    cudaMalloc((void**)&d_hPos, sizeof(vector3) * NUMENTITIES);
    cudaMalloc((void**)&d_hVel, sizeof(vector3) * NUMENTITIES);
    cudaMalloc((void**)&d_mass, sizeof(double) * NUMENTITIES);
    
    cudaMemcpy(d_hPos, hPos, sizeof(vector3) * NUMENTITIES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_hVel, hVel, sizeof(vector3) * NUMENTITIES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mass, mass, sizeof(double) * NUMENTITIES, cudaMemcpyHostToDevice);
}

// Copy results back from device to host
extern "C" void copyFromGPU() {
    cudaMemcpy(hPos, d_hPos, sizeof(vector3) * NUMENTITIES, cudaMemcpyDeviceToHost);
    cudaMemcpy(hVel, d_hVel, sizeof(vector3) * NUMENTITIES, cudaMemcpyDeviceToHost);
}

// Cleanup GPU memory
extern "C" void cleanupGPU() {
    cudaFree(d_hPos);
    cudaFree(d_hVel);
    cudaFree(d_mass);
}

// Main compute function: Updates the positions and velocities of objects based on gravity
extern "C" void compute() {
    int blockSize = 256;
    int gridSize = (NUMENTITIES + blockSize - 1) / blockSize;
    computeStep<<<gridSize, blockSize>>>(d_hPos, d_hVel, d_mass, NUMENTITIES);
    cudaDeviceSynchronize();
}
