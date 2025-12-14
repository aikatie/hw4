#include <stdlib.h>
#include <math.h>
#include "vector.h"
#include "config.h"
#include <stdio.h>


// Calculate pairwise acceleration
__global__ void computePairwiseAccels(vector3 *pos, double *mass, vector3 *accels, int n) {
    // Calculating row(i) and column(j)
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    // Makesure we don't go past NUMENTITIES
    if (i < n && j < n) {
        int flatIdx = i * n + j; // Flatten 2D index to 1D

        if (i == j) {
            accels[flatIdx][0] = 0;
            accels[flatIdx][1] = 0;
            accels[flatIdx][2] = 0;
        } else {
            double dist[3];
            dist[0] = pos[i][0] - pos[j][0];
            dist[1] = pos[i][1] - pos[j][1];
            dist[2] = pos[i][2] - pos[j][2];

            double magnitude_sq = (dist[0]*dist[0]) + (dist[1]*dist[1]) + (dist[2]*dist[2]);
            double magnitude = sqrt(magnitude_sq);
            double accelmag = -1.0 * GRAV_CONSTANT * mass[j] / magnitude_sq;

            accels[flatIdx][0] = accelmag * dist[0] / magnitude;
            accels[flatIdx][1] = accelmag * dist[1] / magnitude;
            accels[flatIdx][2] = accelmag * dist[2] / magnitude;
        }
    }
}




// Sum rows
__global__ void sumAndUpdate(vector3 *accels, vector3 *pos, vector3 *vel, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        vector3 accel_sum = {0.0, 0.0, 0.0};
        
        // Sum
        for (int j = 0; j < n; j++) {
            int flatIdx = i * n + j;
            accel_sum[0] += accels[flatIdx][0];
            accel_sum[1] += accels[flatIdx][1];
            accel_sum[2] += accels[flatIdx][2];
        }

        // Update velocity to update position
        for (int k = 0; k < 3; k++) {
            vel[i][k] += accel_sum[k] * INTERVAL;
            pos[i][k] += vel[i][k] * INTERVAL;
        }
    }
}




//  Calls the GPU
//extern "C" 

void compute() {
    
    // We want 16x16 threads per block
    dim3 blockSize(16, 16);

    // We need enough blocks to cover NUMENTITIES
    dim3 gridSize((NUMENTITIES + blockSize.x -1) / blockSize.x, (NUMENTITIES + blockSize.y -1) / blockSize.y);

    // Call computePairwiseAccels kernel
    computePairwiseAccels<<<gridSize, blockSize>>>(d_hPos, d_mass, d_accels, NUMENTITIES);
    cudaDeviceSynchronize(); // Wait for it to finish

    // Check for errors immediately after the first kernel
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Kernel 1 Error: %s\n", cudaGetErrorString(err));
    }

    // 256 threads per block
    int threadsPerBlock = 256;
    int blocksPerGrid = (NUMENTITIES + threadsPerBlock - 1) / threadsPerBlock;

    // Call sumAndUpdate kernel
    sumAndUpdate<<<blocksPerGrid, threadsPerBlock>>>(d_accels, d_hPos, d_hVel, NUMENTITIES);
    cudaDeviceSynchronize(); // Wait for completion
}





