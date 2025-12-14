// Nazmul Hossain
// Maliq Adewale
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include "vector.h"
#include "config.h"

// Device (GPU) versions of our arrays
vector3 *d_hVel;
vector3 *d_hPos;
double *d_mass;
vector3 *d_accels;

extern "C" void copyToDevice() {
    cudaMemcpy(d_hPos, hPos, sizeof(vector3) * NUMENTITIES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_hVel, hVel, sizeof(vector3) * NUMENTITIES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mass, mass, sizeof(double) * NUMENTITIES, cudaMemcpyHostToDevice);
}

extern "C" void copyFromDevice() {
    cudaMemcpy(hPos, d_hPos, sizeof(vector3) * NUMENTITIES, cudaMemcpyDeviceToHost);
    cudaMemcpy(hVel, d_hVel, sizeof(vector3) * NUMENTITIES, cudaMemcpyDeviceToHost);
}

// CUDA Kernel: Compute pairwise accelerations
__global__ void computeAccelerations(vector3 *pos, double *masses, vector3 *accels, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;  // row index
    int j = blockIdx.x * blockDim.x + threadIdx.x;  // column index
    
    if (i < n && j < n) {
        if (i == j) {
            // No self-interaction
            accels[i * n + j][0] = 0.0;
            accels[i * n + j][1] = 0.0;
            accels[i * n + j][2] = 0.0;
        } else {
            // Calculate distance between objects
            double dx = pos[i][0] - pos[j][0];
            double dy = pos[i][1] - pos[j][1];
            double dz = pos[i][2] - pos[j][2];
            
            double dist_sq = dx*dx + dy*dy + dz*dz;
            double dist = sqrt(dist_sq);
            double accel_mag = -GRAV_CONSTANT * masses[j] / dist_sq;
            
            accels[i * n + j][0] = accel_mag * dx / dist;
            accels[i * n + j][1] = accel_mag * dy / dist;
            accels[i * n + j][2] = accel_mag * dz / dist;
        }
    }
}

// CUDA Kernel: Sum accelerations and update positions/velocities
__global__ void updatePositions(vector3 *pos, vector3 *vel, vector3 *accels, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < n) {
        // Sum all accelerations acting on object i
        double accel_sum_x = 0.0;
        double accel_sum_y = 0.0;
        double accel_sum_z = 0.0;
        
        for (int j = 0; j < n; j++) {
            accel_sum_x += accels[i * n + j][0];
            accel_sum_y += accels[i * n + j][1];
            accel_sum_z += accels[i * n + j][2];
        }
        
        // Update velocity: v = v + a * dt
        vel[i][0] += accel_sum_x * INTERVAL;
        vel[i][1] += accel_sum_y * INTERVAL;
        vel[i][2] += accel_sum_z * INTERVAL;
        
        // Update position: p = p + v * dt
        pos[i][0] += vel[i][0] * INTERVAL;
        pos[i][1] += vel[i][1] * INTERVAL;
        pos[i][2] += vel[i][2] * INTERVAL;
    }
}

// Allocate memory on the GPU
extern "C" void initDeviceMemory() {
    cudaMalloc(&d_hPos, sizeof(vector3) * NUMENTITIES);
    cudaMalloc(&d_hVel, sizeof(vector3) * NUMENTITIES);
    cudaMalloc(&d_mass, sizeof(double) * NUMENTITIES);
    cudaMalloc(&d_accels, sizeof(vector3) * NUMENTITIES * NUMENTITIES);
}

// Free GPU memory
extern "C" void freeDeviceMemory() {
    cudaFree(d_hPos);
    cudaFree(d_hVel);
    cudaFree(d_mass);
    cudaFree(d_accels);
}

extern "C" void compute(){
    // Define thread block and grid dimensions for acceleration kernel
    dim3 blockDim2D(16, 16);  // 16x16 = 256 threads per block
    dim3 gridDim2D((NUMENTITIES + 15) / 16, (NUMENTITIES + 15) / 16);
    
    // Launch kernel to compute accelerations
    computeAccelerations<<<gridDim2D, blockDim2D>>>(d_hPos, d_mass, d_accels, NUMENTITIES);
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
    }
    
    // Wait for acceleration kernel to finish
    cudaDeviceSynchronize();
    
    // Define thread block and grid dimensions for update kernel
    int blockDim1D = 256;
    int gridDim1D = (NUMENTITIES + blockDim1D - 1) / blockDim1D;
    
    // Launch kernel to update positions and velocities
    updatePositions<<<gridDim1D, blockDim1D>>>(d_hPos, d_hVel, d_accels, NUMENTITIES);
    
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
    }
    
    // Wait for GPU to finish
    cudaDeviceSynchronize();
}
