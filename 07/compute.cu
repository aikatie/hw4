// compute.cu
#include <math.h>
#include <cuda.h>
#include "vector.h"
#include "config.h"

// External variables from nbody.c
__device__ vector3 *d_hPos;
__device__ vector3 *d_hVel;
__device__ double  *d_mass;

extern vector3 *hPos, *hVel;
extern double *mass;

// Device-side pointer setup
__global__ void initDevicePtrs(vector3* pos, vector3* vel, double* m)
{
    d_hPos = pos;
    d_hVel = vel;
    d_mass = m;
}

// ===============================
// 1. Compute Tile of Accelerations
// ===============================
// Shared memory optimized 16×16 tile kernel
__global__ void computeAccelKernel_SM(
    vector3* pos, double* mass, vector3* accels, int N)
{
    __shared__ double shPosI[16][3];
    __shared__ double shPosJ[16][3];
    __shared__ double shMassJ[16];

    int tx = threadIdx.x;     // 0..15
    int ty = threadIdx.y;     // 0..15
    int i  = blockIdx.y * blockDim.y + ty;
    int j0 = blockIdx.x * blockDim.x;   // starting j-index for this tile

    if (i >= N) return;

    // Load position of object i (once per threadblock row)
    if (tx < 3)
        shPosI[ty][tx] = pos[i][tx];

    __syncthreads();

    // Load tile of j objects
    for (int tj = 0; tj < 16; ++tj)
    {
        int j = j0 + tj;
        if (j < N && ty == tj)
        {
            shPosJ[tj][0] = pos[j][0];
            shPosJ[tj][1] = pos[j][1];
            shPosJ[tj][2] = pos[j][2];
            shMassJ[tj]   = mass[j];
        }
    }

    __syncthreads();

    // Compute one cell: interactions of row i with column j
    int j = j0 + tx;
    if (j >= N) return;

    int idx = i * N + j;

    if (i == j)
    {
        accels[idx][0] = 0.0;
        accels[idx][1] = 0.0;
        accels[idx][2] = 0.0;
        return;
    }

    double dx = shPosI[ty][0] - shPosJ[tx][0];
    double dy = shPosI[ty][1] - shPosJ[tx][1];
    double dz = shPosI[ty][2] - shPosJ[tx][2];

    double dist2 = dx*dx + dy*dy + dz*dz + 1e-12;
    double dist  = sqrt(dist2);

    double accel_mag = -GRAV_CONSTANT * shMassJ[tx] / dist2;

    accels[idx][0] = accel_mag * dx / dist;
    accels[idx][1] = accel_mag * dy / dist;
    accels[idx][2] = accel_mag * dz / dist;
}

// =================================
// 2. Reduction + Update Kernel
// =================================
// Reduce each row: sum accelerations to compute net force
// Then update velocity and position.
__global__ void reduceAccelKernel_SM(
    vector3* accels, vector3* pos, vector3* vel, int N, double dt)
{
    __shared__ double shX[256];
    __shared__ double shY[256];
    __shared__ double shZ[256];

    int i   = blockIdx.x;   // one block per object i
    int tid = threadIdx.x;

    double ax = 0.0, ay = 0.0, az = 0.0;

    // Loop through row in chunks of blockDim.x
    for (int j = tid; j < N; j += blockDim.x)
    {
        int idx = i * N + j;
        ax += accels[idx][0];
        ay += accels[idx][1];
        az += accels[idx][2];
    }

    // Write partial sums to shared memory
    shX[tid] = ax;
    shY[tid] = ay;
    shZ[tid] = az;

    __syncthreads();

    // Shared-memory reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (tid < s)
        {
            shX[tid] += shX[tid + s];
            shY[tid] += shY[tid + s];
            shZ[tid] += shZ[tid + s];
        }
        __syncthreads();
    }

    // Thread 0 applies update
    if (tid == 0)
    {
        vel[i][0] += shX[0] * dt;
        vel[i][1] += shY[0] * dt;
        vel[i][2] += shZ[0] * dt;

        pos[i][0] += vel[i][0] * dt;
        pos[i][1] += vel[i][1] * dt;
        pos[i][2] += vel[i][2] * dt;
    }
}

// =================================
// 3. Host compute() to be used in nbody.c
// =================================
extern "C" void compute()
{
    int N = NUMENTITIES;
    size_t vecSize = sizeof(vector3) * N;
    size_t accSize = sizeof(vector3) * N * N;
    size_t massSize = sizeof(double) * N;

    static vector3* dPos = nullptr;
    static vector3* dVel = nullptr;
    static double* dMass = nullptr;
    static vector3* dAccels = nullptr;

    static bool initialized = false;
    if (!initialized)
    {
        cudaMalloc(&dPos, vecSize);
        cudaMalloc(&dVel, vecSize);
        cudaMalloc(&dMass, massSize);
        cudaMalloc(&dAccels, accSize);

        cudaMemcpy(dPos,  hPos,  vecSize, cudaMemcpyHostToDevice);
        cudaMemcpy(dVel,  hVel,  vecSize, cudaMemcpyHostToDevice);
        cudaMemcpy(dMass, mass,  massSize, cudaMemcpyHostToDevice);

        // set device pointers
        initDevicePtrs<<<1,1>>>(dPos, dVel, dMass);

        initialized = true;
    }

    dim3 threads(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);

    computeAccelKernel_SM<<<grid, threads>>>(dPos, dMass, dAccels, N);

    // row-reduction & update
    reduceAccelKernel_SM<<<N, 256>>>(dAccels, dPos, dVel, N, INTERVAL);

    cudaDeviceSynchronize();

    // Copy results back
    cudaMemcpy(hPos, dPos, vecSize, cudaMemcpyDeviceToHost);
    cudaMemcpy(hVel, dVel, vecSize, cudaMemcpyDeviceToHost);
}
