#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include "vector.h"
#include "config.h"

// Device pointers for GPU memory
double *d_mass = NULL;
vector3 *d_accels = NULL;

// CUDA kernel to compute pairwise accelerations
__global__ void computeAccelerations(vector3 *pos, double *mass, vector3 *accels, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < n && j < n) {
        int idx = i * n + j;
        
        if (i == j) {
            accels[idx][0] = 0.0;
            accels[idx][1] = 0.0;
            accels[idx][2] = 0.0;
        } else {
            double distance[3];
            distance[0] = pos[i][0] - pos[j][0];
            distance[1] = pos[i][1] - pos[j][1];
            distance[2] = pos[i][2] - pos[j][2];
            
            double magnitude_sq = distance[0] * distance[0] + 
                                 distance[1] * distance[1] + 
                                 distance[2] * distance[2];
            double magnitude = sqrt(magnitude_sq);
            
            double accelmag = -1.0 * GRAV_CONSTANT * mass[j] / magnitude_sq;
            
            accels[idx][0] = accelmag * distance[0] / magnitude;
            accels[idx][1] = accelmag * distance[1] / magnitude;
            accels[idx][2] = accelmag * distance[2] / magnitude;
        }
    }
}

__global__ void updateVelocitiesAndPositions(vector3 *pos, vector3 *vel, vector3 *accels, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < n) {
        double accel_sum[3] = {0.0, 0.0, 0.0};
        
        for (int j = 0; j < n; j++) {
            int idx = i * n + j;
            accel_sum[0] += accels[idx][0];
            accel_sum[1] += accels[idx][1];
            accel_sum[2] += accels[idx][2];
        }
        
        for (int k = 0; k < 3; k++) {
            vel[i][k] += accel_sum[k] * INTERVAL;
            pos[i][k] += vel[i][k] * INTERVAL;
        }
    }
}

void initGPU() {
    size_t size_vec = NUMENTITIES * sizeof(vector3);
    size_t size_mass = NUMENTITIES * sizeof(double);
    size_t size_accels = NUMENTITIES * NUMENTITIES * sizeof(vector3);
    
    cudaMalloc((void**)&d_hPos, size_vec);
    cudaMalloc((void**)&d_hVel, size_vec);
    cudaMalloc((void**)&d_mass, size_mass);
    cudaMalloc((void**)&d_accels, size_accels);
    
    cudaMemcpy(d_hPos, hPos, size_vec, cudaMemcpyHostToDevice);
    cudaMemcpy(d_hVel, hVel, size_vec, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mass, mass, size_mass, cudaMemcpyHostToDevice);
}

void freeGPU() {
    if (d_hPos) cudaFree(d_hPos);
    if (d_hVel) cudaFree(d_hVel);
    if (d_mass) cudaFree(d_mass);
    if (d_accels) cudaFree(d_accels);
}

void copyFromGPU() {
    size_t size_vec = NUMENTITIES * sizeof(vector3);
    cudaMemcpy(hPos, d_hPos, size_vec, cudaMemcpyDeviceToHost);
    cudaMemcpy(hVel, d_hVel, size_vec, cudaMemcpyDeviceToHost);
}

void compute() {
    static int initialized = 0;
    if (!initialized) {
        initGPU();
        initialized = 1;
    }
    
    dim3 blockSize(16, 16);
    dim3 gridSize((NUMENTITIES + blockSize.x - 1) / blockSize.x,
                  (NUMENTITIES + blockSize.y - 1) / blockSize.y);
    
    computeAccelerations<<<gridSize, blockSize>>>(d_hPos, d_mass, d_accels, NUMENTITIES);
    cudaDeviceSynchronize();
    
    int updateBlockSize = 256;
    int updateGridSize = (NUMENTITIES + updateBlockSize - 1) / updateBlockSize;
    
    updateVelocitiesAndPositions<<<updateGridSize, updateBlockSize>>>(d_hPos, d_hVel, d_accels, NUMENTITIES);
    cudaDeviceSynchronize();
    
    copyFromGPU();
}
