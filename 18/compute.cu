#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include "vector.h"
#include "config.h"
// Assignment 4: N-Body Problem
// Authors: Daniah Jones and Kejae Fletcher
// Date Completed: November 24, 2025
// Device pointers (already declared in vector.h as extern)
vector3 *d_hVel;
vector3 *d_hPos;
double *d_mass;
vector3 *d_accels;

// Kernel 1: Compute pairwise accelerations
// Each thread computes one element of the acceleration matrix
__global__ void computeAccelerations(vector3 *pos, double *mass, vector3 *accels, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;  // row
    int j = blockIdx.x * blockDim.x + threadIdx.x;  // column
    
    if (i >= n || j >= n) return;
    
    int idx = i * n + j;  // Linear index in acceleration matrix
    
    if (i == j) {
        // No self-interaction
        accels[idx][0] = 0.0;
        accels[idx][1] = 0.0;
        accels[idx][2] = 0.0;
    } else {
        // Compute distance vector
        double dx = pos[i][0] - pos[j][0];
        double dy = pos[i][1] - pos[j][1];
        double dz = pos[i][2] - pos[j][2];
        
        // Compute magnitude
        double magnitude_sq = dx*dx + dy*dy + dz*dz;
        double magnitude = sqrt(magnitude_sq);
        
        // Compute acceleration magnitude
        double accelmag = -GRAV_CONSTANT * mass[j] / magnitude_sq;
        
        // Store acceleration vector
        accels[idx][0] = accelmag * dx / magnitude;
        accels[idx][1] = accelmag * dy / magnitude;
        accels[idx][2] = accelmag * dz / magnitude;
    }
}

// Kernel 2: Sum accelerations and update positions/velocities
// Each thread handles one entity
__global__ void updatePositions(vector3 *pos, vector3 *vel, vector3 *accels, int n, double interval) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= n) return;
    
    // Sum all accelerations affecting entity i (row i of matrix)
    double accel_sum_x = 0.0;
    double accel_sum_y = 0.0;
    double accel_sum_z = 0.0;
    
    for (int j = 0; j < n; j++) {
        int idx = i * n + j;
        accel_sum_x += accels[idx][0];
        accel_sum_y += accels[idx][1];
        accel_sum_z += accels[idx][2];
    }
    
    // Update velocity
    vel[i][0] += accel_sum_x * interval;
    vel[i][1] += accel_sum_y * interval;
    vel[i][2] += accel_sum_z * interval;
    
    // Update position
    pos[i][0] += vel[i][0] * interval;
    pos[i][1] += vel[i][1] * interval;
    pos[i][2] += vel[i][2] * interval;
}

// Host function to allocate device memory
void initDeviceMemory() {
    size_t vecSize = sizeof(vector3) * NUMENTITIES;
    size_t massSize = sizeof(double) * NUMENTITIES;
    size_t accelSize = sizeof(vector3) * NUMENTITIES * NUMENTITIES;
    
    cudaMalloc((void**)&d_hPos, vecSize);
    cudaMalloc((void**)&d_hVel, vecSize);
    cudaMalloc((void**)&d_mass, massSize);
    cudaMalloc((void**)&d_accels, accelSize);
    
    // Copy initial data to device
    cudaMemcpy(d_hPos, hPos, vecSize, cudaMemcpyHostToDevice);
    cudaMemcpy(d_hVel, hVel, vecSize, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mass, mass, massSize, cudaMemcpyHostToDevice);
}

// Host function to free device memory
void freeDeviceMemory() {
    cudaFree(d_hPos);
    cudaFree(d_hVel);
    cudaFree(d_mass);
    cudaFree(d_accels);
}

// Host function to copy results back
void copyResultsToHost() {
    size_t vecSize = sizeof(vector3) * NUMENTITIES;
    cudaMemcpy(hPos, d_hPos, vecSize, cudaMemcpyDeviceToHost);
    cudaMemcpy(hVel, d_hVel, vecSize, cudaMemcpyDeviceToHost);
}

// Main compute function (called from main)
void compute() {
    // Define block and grid dimensions
    // For acceleration matrix: 2D grid
    dim3 blockDim(16, 16);  // 16x16 threads per block
    dim3 gridDim((NUMENTITIES + 15) / 16, (NUMENTITIES + 15) / 16);
    
    // Compute pairwise accelerations
    computeAccelerations<<<gridDim, blockDim>>>(d_hPos, d_mass, d_accels, NUMENTITIES);
    cudaDeviceSynchronize();
    
    // For position updates: 1D grid
    int threadsPerBlock = 256;
    int blocksPerGrid = (NUMENTITIES + threadsPerBlock - 1) / threadsPerBlock;
    
    // Update positions and velocities
    updatePositions<<<blocksPerGrid, threadsPerBlock>>>(d_hPos, d_hVel, d_accels, NUMENTITIES, INTERVAL);
    cudaDeviceSynchronize();
}