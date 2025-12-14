#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <cuda.h>
#include "vector.h"
#include "config.h"

#define TILE_SIZE 16

extern "C" void compute();

__global__ void computeAccelsShared(double *d_hPos, double *d_mass, double *d_accels, int n) {
    __shared__ double s_Pos[TILE_SIZE][3];  // shared tile of positions
    __shared__ double s_Mass[TILE_SIZE];    // shared tile of masses

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    double3 acc = {0.0, 0.0, 0.0};

    if (i >= n) return;

    double myPos[3];
    myPos[0] = d_hPos[i * 3 + 0];
    myPos[1] = d_hPos[i * 3 + 1];
    myPos[2] = d_hPos[i * 3 + 2];

    // loop over tiles in j dimension
    for (int tile = 0; tile * TILE_SIZE < n; tile++) {
        int j = tile * TILE_SIZE + threadIdx.y;

        // load a tile of positions/masses into shared memory
        if (j < n && threadIdx.x == 0) {
            s_Pos[threadIdx.y][0] = d_hPos[j * 3 + 0];
            s_Pos[threadIdx.y][1] = d_hPos[j * 3 + 1];
            s_Pos[threadIdx.y][2] = d_hPos[j * 3 + 2];
            s_Mass[threadIdx.y] = d_mass[j];
        }
        __syncthreads();

        // compute acceleration contribution from this tile
        for (int k = 0; k < TILE_SIZE; k++) {
            int j_idx = tile * TILE_SIZE + k;
            if (j_idx < n && j_idx != i) {
                double dx = myPos[0] - s_Pos[k][0];
                double dy = myPos[1] - s_Pos[k][1];
                double dz = myPos[2] - s_Pos[k][2];
                double distSqr = dx * dx + dy * dy + dz * dz + 1e-9;
                double dist = sqrt(distSqr);
                double accelMag = -1.0 * GRAV_CONSTANT * s_Mass[k] / distSqr;
                acc.x += accelMag * dx / dist;
                acc.y += accelMag * dy / dist;
                acc.z += accelMag * dz / dist;
            }
        }
        __syncthreads();
    }

    // store acceleration into global memory
    if (i < n) {
        d_accels[i * 3 + 0] = acc.x;
        d_accels[i * 3 + 1] = acc.y;
        d_accels[i * 3 + 2] = acc.z;
    }
}

// kernel: update velocity + position
__global__ void updateObjects(double *d_hPos, double *d_hVel, double *d_accels, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    d_hVel[i * 3 + 0] += d_accels[i * 3 + 0] * INTERVAL;
    d_hVel[i * 3 + 1] += d_accels[i * 3 + 1] * INTERVAL;
    d_hVel[i * 3 + 2] += d_accels[i * 3 + 2] * INTERVAL;

    d_hPos[i * 3 + 0] += d_hVel[i * 3 + 0] * INTERVAL;
    d_hPos[i * 3 + 1] += d_hVel[i * 3 + 1] * INTERVAL;
    d_hPos[i * 3 + 2] += d_hVel[i * 3 + 2] * INTERVAL;
}

extern "C" void compute() {
    int n = NUMENTITIES;
    size_t bytes3 = n * 3 * sizeof(double);
    size_t bytes1 = n * sizeof(double);

    // flatten
    double *hPos_flat = (double*)malloc(bytes3);
    double *hVel_flat = (double*)malloc(bytes3);
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < 3; k++) {
            hPos_flat[i * 3 + k] = hPos[i][k];
            hVel_flat[i * 3 + k] = hVel[i][k];
        }
    }

    // allocate device memory
    double *d_hPos, *d_hVel, *d_mass, *d_accels;
    cudaMalloc(&d_hPos, bytes3);
    cudaMalloc(&d_hVel, bytes3);
    cudaMalloc(&d_mass, bytes1);
    cudaMalloc(&d_accels, bytes3); // only one accel per body now

    cudaMemcpy(d_hPos, hPos_flat, bytes3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_hVel, hVel_flat, bytes3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mass, mass, bytes1, cudaMemcpyHostToDevice);

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((n + TILE_SIZE - 1) / TILE_SIZE, 1);
    computeAccelsShared<<<grid, block>>>(d_hPos, d_mass, d_accels, n);
    cudaDeviceSynchronize();

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    updateObjects<<<blocks, threads>>>(d_hPos, d_hVel, d_accels, n);
    cudaDeviceSynchronize();

    // copy back results
    cudaMemcpy(hPos_flat, d_hPos, bytes3, cudaMemcpyDeviceToHost);
    cudaMemcpy(hVel_flat, d_hVel, bytes3, cudaMemcpyDeviceToHost);

    for (int i = 0; i < n; i++) {
        for (int k = 0; k < 3; k++) {
            hPos[i][k] = hPos_flat[i * 3 + k];
            hVel[i][k] = hVel_flat[i * 3 + k];
        }
    }

    free(hPos_flat);
    free(hVel_flat);
    cudaFree(d_hPos);
    cudaFree(d_hVel);
    cudaFree(d_mass);
    cudaFree(d_accels);
}
