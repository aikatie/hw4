// compute.cu  (compile with nvcc)
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#include "vector.h"
#include "config.h"

// These are declared in vector.h as extern:
extern vector3 *hVel;
extern vector3 *hPos;
extern double  *mass;

// Kernel 1: compute pairwise accelerations.
// accels[i * n + j] = effect of body j on body i
__global__
void computeAccelsKernel(const vector3 *pos,
                         const double  *mass,
                         vector3       *accels,
                         int            n)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x; // source body
    int i = blockIdx.y * blockDim.y + threadIdx.y; // target body

    if (i >= n || j >= n) return;

    int idx = i * n + j; // flattened (i,j) index

    if (i == j) {
        accels[idx][0] = 0.0;
        accels[idx][1] = 0.0;
        accels[idx][2] = 0.0;
        return;
    }

    double dx = pos[i][0] - pos[j][0];
    double dy = pos[i][1] - pos[j][1];
    double dz = pos[i][2] - pos[j][2];

    double mag_sq = dx*dx + dy*dy + dz*dz;
    double mag    = sqrt(mag_sq);

    double accelmag = -GRAV_CONSTANT * mass[j] / mag_sq;

    accels[idx][0] = accelmag * dx / mag;
    accels[idx][1] = accelmag * dy / mag;
    accels[idx][2] = accelmag * dz / mag;
}

// Kernel 2: for each body i:
//   - sum row i of accels (all j)
//   - update velocity and position
__global__
void integrateKernel(vector3       *pos,
                     vector3       *vel,
                     const vector3 *accels,
                     int            n,
                     double         dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x; // one thread per body
    if (i >= n) return;

    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;

    // sum up accels[i][j] over all j
    for (int j = 0; j < n; ++j) {
        int idx = i * n + j;
        ax += accels[idx][0];
        ay += accels[idx][1];
        az += accels[idx][2];
    }

    // update velocity: v += a * dt
    vel[i][0] += ax * dt;
    vel[i][1] += ay * dt;
    vel[i][2] += az * dt;

    // update position: x += v * dt (using new velocity, same as CPU code)
    pos[i][0] += vel[i][0] * dt;
    pos[i][1] += vel[i][1] * dt;
    pos[i][2] += vel[i][2] * dt;
}

// GPU-based compute() replacing your original serial version
extern "C" void compute() {
    int n = NUMENTITIES;

    size_t vecBytes   = sizeof(vector3) * n;
    size_t massBytes  = sizeof(double)  * n;
    size_t accelBytes = sizeof(vector3) * n * n;

    // Device pointers
    vector3 *dPos    = NULL;
    vector3 *dVel    = NULL;
    vector3 *dAccels = NULL;
    double  *dMass   = NULL;

    // Allocate on device
    cudaMalloc((void**)&dPos,    vecBytes);
    cudaMalloc((void**)&dVel,    vecBytes);
    cudaMalloc((void**)&dMass,   massBytes);
    cudaMalloc((void**)&dAccels, accelBytes);

    // Copy host data to device
    cudaMemcpy(dPos,  hPos,  vecBytes,  cudaMemcpyHostToDevice);
    cudaMemcpy(dVel,  hVel,  vecBytes,  cudaMemcpyHostToDevice);
    cudaMemcpy(dMass, mass,  massBytes, cudaMemcpyHostToDevice);

    // --- Kernel 1: compute pairwise accelerations accels[i][j] ---

    dim3 blockDim1(16, 16); // 16x16 = 256 threads per block
    dim3 gridDim1((n + blockDim1.x - 1) / blockDim1.x,
                  (n + blockDim1.y - 1) / blockDim1.y);

    computeAccelsKernel<<<gridDim1, blockDim1>>>(dPos, dMass, dAccels, n);

    // --- Kernel 2: sum rows and update velocity/position ---

    int blockSize2 = 256;
    int gridSize2  = (n + blockSize2 - 1) / blockSize2;

    integrateKernel<<<gridSize2, blockSize2>>>(dPos, dVel, dAccels, n, INTERVAL);

    // Ensure kernels have finished before copying back
    cudaDeviceSynchronize();

    // Copy updated positions and velocities back to host arrays
    cudaMemcpy(hPos, dPos, vecBytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(hVel, dVel, vecBytes, cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(dPos);
    cudaFree(dVel);
    cudaFree(dMass);
    cudaFree(dAccels);
}
