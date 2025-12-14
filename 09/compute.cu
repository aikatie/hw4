#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include "config.h"
#include "vector.h"


#ifndef TPB
#define TPB 128
#endif

#ifndef TILE
#define TILE 128
#endif

#define CUDA_CHECK(call) do {                                 \
    cudaError_t err = (call);                                 \
    if (err != cudaSuccess) {                                 \
        fprintf(stderr, "CUDA error %s:%d: %s\n",            \
            __FILE__, __LINE__, cudaGetErrorString(err));    \
        exit(1);                                              \
    }                                                         \
} while(0)

extern vector3 *hPos;   
extern vector3 *hVel;   
extern double  *mass; 

__global__ void compute_kernel(double* dPosFlat, double* dVelFlat, const double* dMass, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    double ix = dPosFlat[3*i + 0];
    double iy = dPosFlat[3*i + 1];
    double iz = dPosFlat[3*i + 2];

    double ax = 0.0, ay = 0.0, az = 0.0;
    extern __shared__ double shmem[];     
    const int localTile = blockDim.x;      
    double* shPos = shmem;               
    double* shMass = shmem + (localTile * 3);
    int numTiles = (N + TILE - 1) / TILE; 

    for (int t = 0; t < numTiles; ++t) {
        int baseJ = t * TILE;
        for (int loadIdx = threadIdx.x; loadIdx < localTile; loadIdx += blockDim.x) {
            int j = baseJ + loadIdx;
            if (loadIdx < localTile) {
                if (j < N && loadIdx < TILE) {
                    shPos[3*loadIdx + 0] = dPosFlat[3*j + 0];
                    shPos[3*loadIdx + 1] = dPosFlat[3*j + 1];
                    shPos[3*loadIdx + 2] = dPosFlat[3*j + 2];
                    shMass[loadIdx] = dMass[j];
                } else {
                    shPos[3*loadIdx + 0] = 0.0;
                    shPos[3*loadIdx + 1] = 0.0;
                    shPos[3*loadIdx + 2] = 0.0;
                    shMass[loadIdx] = 0.0;
                }
            }
        }

        __syncthreads();
        int tileCount = N - baseJ;
        if (tileCount > TILE) tileCount = TILE;

        int limit = tileCount;
        for (int localJ = 0; localJ < limit; ++localJ) {
            int j = baseJ + localJ;
            if (j == i) continue;

            double dx = ix - shPos[3*localJ + 0];
            double dy = iy - shPos[3*localJ + 1];
            double dz = iz - shPos[3*localJ + 2];

            double r2 = dx*dx + dy*dy + dz*dz;
            if (r2 == 0.0) continue;

            double inv_r = 1.0 / sqrt(r2);
            double inv_r2 = inv_r * inv_r;
            double accelmag = -GRAV_CONSTANT * shMass[localJ] * inv_r2;

            ax += accelmag * dx * inv_r;
            ay += accelmag * dy * inv_r;
            az += accelmag * dz * inv_r;
        }

        __syncthreads();
    }
    dVelFlat[3*i + 0] += ax * INTERVAL;
    dVelFlat[3*i + 1] += ay * INTERVAL;
    dVelFlat[3*i + 2] += az * INTERVAL;

    dPosFlat[3*i + 0] += dVelFlat[3*i + 0] * INTERVAL;
    dPosFlat[3*i + 1] += dVelFlat[3*i + 1] * INTERVAL;
    dPosFlat[3*i + 2] += dVelFlat[3*i + 2] * INTERVAL;
}

extern "C" void compute() {
    int N = NUMENTITIES;
    double* hPosFlat = (double*)malloc(3 * N * sizeof(double));
    double* hVelFlat = (double*)malloc(3 * N * sizeof(double));
    if (!hPosFlat || !hVelFlat) {
        fprintf(stderr, "failed gongo style!!!!!\n");
        exit(1);
    }

    for (int i = 0; i < N; i++) {
        hPosFlat[3*i + 0] = hPos[i][0];
        hPosFlat[3*i + 1] = hPos[i][1];
        hPosFlat[3*i + 2] = hPos[i][2];
        hVelFlat[3*i + 0] = hVel[i][0];
        hVelFlat[3*i + 1] = hVel[i][1];
        hVelFlat[3*i + 2] = hVel[i][2];
    }

    double* dPosFlat = NULL;
    double* dVelFlat = NULL;
    double* dMass = NULL;

    CUDA_CHECK(cudaMalloc(&dPosFlat, 3 * N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dVelFlat, 3 * N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dMass, N * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(dPosFlat, hPosFlat, 3 * N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dVelFlat, hVelFlat, 3 * N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dMass, mass, N * sizeof(double), cudaMemcpyHostToDevice));
    int threadsPerBlock = TPB;
    int blocks = (N + threadsPerBlock - 1) / threadsPerBlock;

    size_t sharedBytes = (size_t)threadsPerBlock * 3 * sizeof(double)  
                       + (size_t)threadsPerBlock * sizeof(double);     

#if 0
    printf("Launching kernel: N=%d blocks=%d tpb=%d shared=%zu bytes (TILE=%d)\n",
           N, blocks, threadsPerBlock, sharedBytes, TILE);
#endif

    // Launch kernel
    compute_kernel<<<blocks, threadsPerBlock, sharedBytes>>>(dPosFlat, dVelFlat, dMass, N);


    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA kernel launch error: %s\n", cudaGetErrorString(err));
        exit(1);
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA kernel execution error: %s\n", cudaGetErrorString(err));
        exit(1);
    }

    // Copy back
    CUDA_CHECK(cudaMemcpy(hPosFlat, dPosFlat, 3 * N * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hVelFlat, dVelFlat, 3 * N * sizeof(double), cudaMemcpyDeviceToHost));

    for (int i = 0; i < N; i++) {
        hPos[i][0] = hPosFlat[3*i + 0];
        hPos[i][1] = hPosFlat[3*i + 1];
        hPos[i][2] = hPosFlat[3*i + 2];
        hVel[i][0] = hVelFlat[3*i + 0];
        hVel[i][1] = hVelFlat[3*i + 1];
        hVel[i][2] = hVelFlat[3*i + 2];
    }
    free(hPosFlat);
    free(hVelFlat);
    CUDA_CHECK(cudaFree(dPosFlat));
    CUDA_CHECK(cudaFree(dVelFlat));
    CUDA_CHECK(cudaFree(dMass));
}