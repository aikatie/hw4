#include <cuda_runtime.h>
#include <math.h>
#include "vector.h"
#include "config.h"
#include "compute.h"

#define BLOCK_X 16
#define BLOCK_Y 16

__global__
void computePairwiseKernel(const vector3 *pos,
                           const double  *mass,
                           vector3       *accels,
                           int            n)
{
    __shared__ vector3 sPosI[BLOCK_Y];
    __shared__ vector3 sPosJ[BLOCK_X];
    __shared__ double  sMassJ[BLOCK_X];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int globalJ = blockIdx.x * blockDim.x + tx;
    int globalI = blockIdx.y * blockDim.y + ty;

    if (globalI < n && tx == 0) {
        sPosI[ty][0] = pos[globalI][0];
        sPosI[ty][1] = pos[globalI][1];
        sPosI[ty][2] = pos[globalI][2];
    }

    if (globalJ < n && ty == 0) {
        sPosJ[tx][0] = pos[globalJ][0];
        sPosJ[tx][1] = pos[globalJ][1];
        sPosJ[tx][2] = pos[globalJ][2];
        sMassJ[tx]   = mass[globalJ];
    }

    __syncthreads();

    if (globalI >= n || globalJ >= n) return;

    int idx = globalI * n + globalJ;

    if (globalI == globalJ) {
        accels[idx][0] = 0.0;
        accels[idx][1] = 0.0;
        accels[idx][2] = 0.0;
        return;
    }

    double dx = sPosI[ty][0] - sPosJ[tx][0];
    double dy = sPosI[ty][1] - sPosJ[tx][1];
    double dz = sPosI[ty][2] - sPosJ[tx][2];

    double mag_sq  = dx*dx + dy*dy + dz*dz;
    double mag     = sqrt(mag_sq);
    double accelmag = -1.0 * GRAV_CONSTANT * sMassJ[tx] / mag_sq;

    accels[idx][0] = accelmag * dx / mag;
    accels[idx][1] = accelmag * dy / mag;
    accels[idx][2] = accelmag * dz / mag;
}

__global__
void sumAndUpdateKernel(vector3       *pos,
                        vector3       *vel,
                        const vector3 *accels,
                        int            n,
                        double         dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double ax = 0.0, ay = 0.0, az = 0.0;

    // sum row i
    for (int j = 0; j < n; ++j) {
        int idx = i * n + j;
        ax += accels[idx][0];
        ay += accels[idx][1];
        az += accels[idx][2];
    }

    vel[i][0] += ax * dt;
    vel[i][1] += ay * dt;
    vel[i][2] += az * dt;

    pos[i][0] += vel[i][0] * dt;
    pos[i][1] += vel[i][1] * dt;
    pos[i][2] += vel[i][2] * dt;
}

void compute()
{
    int n = NUMENTITIES;

    size_t vecBytes   = sizeof(vector3) * n;
    size_t massBytes  = sizeof(double)  * n;
    size_t accelBytes = sizeof(vector3) * n * n;

    vector3 *dPos  = NULL;
    vector3 *dVel  = NULL;
    vector3 *dAccels = NULL;
    double  *dMass = NULL;

    cudaMalloc((void **)&dPos,    vecBytes);
    cudaMalloc((void **)&dVel,    vecBytes);
    cudaMalloc((void **)&dMass,   massBytes);
    cudaMalloc((void **)&dAccels, accelBytes);

    cudaMemcpy(dPos,  hPos,  vecBytes,  cudaMemcpyHostToDevice);
    cudaMemcpy(dVel,  hVel,  vecBytes,  cudaMemcpyHostToDevice);
    cudaMemcpy(dMass, mass,  massBytes, cudaMemcpyHostToDevice);

    dim3 block2D(BLOCK_X, BLOCK_Y);
    dim3 grid2D((n + block2D.x - 1) / block2D.x,
                (n + block2D.y - 1) / block2D.y);

    computePairwiseKernel<<<grid2D, block2D>>>(dPos, dMass, dAccels, n);
    cudaDeviceSynchronize();

    int threads = 256;
    int blocks  = (n + threads - 1) / threads;

    sumAndUpdateKernel<<<blocks, threads>>>(dPos, dVel, dAccels, n, INTERVAL);
    cudaDeviceSynchronize();

    cudaMemcpy(hPos, dPos, vecBytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(hVel, dVel, vecBytes, cudaMemcpyDeviceToHost);

    cudaFree(dAccels);
    cudaFree(dMass);
    cudaFree(dVel);
    cudaFree(dPos);
}

