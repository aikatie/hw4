#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#include "vector.h"
#include "config.h"



static double  *d_mass      = NULL;
static vector3 *d_accels    = NULL;
static int      device_initialized = 0;

// Helper macro for CUDA error checking 
static void checkCuda(cudaError_t err, const char *msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error %s: %s\n", msg, cudaGetErrorString(err));
        exit(1);
    }
}

// Kernel 1
// Compute pairwise accelerations: effect of body j on body i
// accels[i * N + j] holds the acceleration vector on i due to j
__global__
void compute_pairwise_accels(const vector3 *pos,
                             const double  *mass,
                             vector3       *accels,
                             int            N)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;  
    int i = blockIdx.y * blockDim.y + threadIdx.y;  

    if (i >= N || j >= N) {
        return;
    }

    if (i == j) {

        FILL_VECTOR(accels[i * N + j], 0.0, 0.0, 0.0);
        return;
    }

    vector3 distance;
    distance[0] = pos[i][0] - pos[j][0];
    distance[1] = pos[i][1] - pos[j][1];
    distance[2] = pos[i][2] - pos[j][2];

    double magnitude_sq = distance[0] * distance[0]
                        + distance[1] * distance[1]
                        + distance[2] * distance[2];

    double magnitude    = sqrt(magnitude_sq);

    // accel magnitude from Newton gravity
    double accelmag = -1.0 * GRAV_CONSTANT * mass[j] / magnitude_sq;

    // Normalize distance and scale by accelmag
    double inv_mag = 1.0 / magnitude;

    FILL_VECTOR(
        accels[i * N + j],
        accelmag * distance[0] * inv_mag,
        accelmag * distance[1] * inv_mag,
        accelmag * distance[2] * inv_mag
    );
}

// Kernel 2
// For each body i, sum row i of the acceleration matrix and
// update velocity and position for one time INTERVAL
__global__
void update_vel_pos(const vector3 *accels,
                    vector3       *vel,
                    vector3       *pos,
                    int            N,
                    double         dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) {
        return;
    }

    vector3 accel_sum = {0.0, 0.0, 0.0};

    // Sum over all j: total acceleration on body i
    for (int j = 0; j < N; j++) {
        accel_sum[0] += accels[i * N + j][0];
        accel_sum[1] += accels[i * N + j][1];
        accel_sum[2] += accels[i * N + j][2];
    }

    // Update velocity and position (same math as CPU version)
    vel[i][0] += accel_sum[0] * dt;
    vel[i][1] += accel_sum[1] * dt;
    vel[i][2] += accel_sum[2] * dt;

    pos[i][0] += vel[i][0] * dt;
    pos[i][1] += vel[i][1] * dt;
    pos[i][2] += vel[i][2] * dt;
}

// Host side compute
// Updates hPos and hVel by one INTERVAL using the GPU
extern "C" void compute() {
    const int N = NUMENTITIES;
    const double dt = (double)INTERVAL;

    // One time device allocation and initial data transfer
    if (!device_initialized) {
        device_initialized = 1;

        // Allocate device arrays for positions, velocities, masses, and accels
        checkCuda(cudaMalloc((void**)&d_hPos,   sizeof(vector3) * N),
                  "cudaMalloc d_hPos");
        checkCuda(cudaMalloc((void**)&d_hVel,   sizeof(vector3) * N),
                  "cudaMalloc d_hVel");
        checkCuda(cudaMalloc((void**)&d_mass,   sizeof(double)  * N),
                  "cudaMalloc d_mass");

        // Acceleration matrix is N x N vector3
        checkCuda(cudaMalloc((void**)&d_accels, sizeof(vector3) * N * N),
                  "cudaMalloc d_accels");

        // Copy initial state from host to device
        checkCuda(cudaMemcpy(d_hPos, hPos,
                             sizeof(vector3) * N,
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy hPos to d_hPos");
        checkCuda(cudaMemcpy(d_hVel, hVel,
                             sizeof(vector3) * N,
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy hVel to d_hVel");
        checkCuda(cudaMemcpy(d_mass, mass,
                             sizeof(double) * N,
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy mass to d_mass");
    }

    // 1) Launch pairwise acceleration kernel
    dim3 threadsPerBlock2D(16, 16);
    dim3 numBlocks2D(
        (N + threadsPerBlock2D.x - 1) / threadsPerBlock2D.x,
        (N + threadsPerBlock2D.y - 1) / threadsPerBlock2D.y
    );

    compute_pairwise_accels<<<numBlocks2D, threadsPerBlock2D>>>(
        d_hPos,
        d_mass,
        d_accels,
        N
    );
    checkCuda(cudaGetLastError(), "launch compute_pairwise_accels");

    // 2) Launch update kernel (one thread per body)
    int threadsPerBlock1D = 256;
    int numBlocks1D = (N + threadsPerBlock1D - 1) / threadsPerBlock1D;

    update_vel_pos<<<numBlocks1D, threadsPerBlock1D>>>(
        d_accels,
        d_hVel,
        d_hPos,
        N,
        dt
    );
    checkCuda(cudaGetLastError(), "launch update_vel_pos");

    // Wait for kernels to finish before using results on host
    checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    // Copy updated positions and velocities back to host arrays
    // so printSystem and other host code see the new state
    checkCuda(cudaMemcpy(hPos, d_hPos,
                         sizeof(vector3) * N,
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy d_hPos to hPos");
    checkCuda(cudaMemcpy(hVel, d_hVel,
                         sizeof(vector3) * N,
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy d_hVel to hVel");
}
