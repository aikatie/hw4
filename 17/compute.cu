// compute.cu
#include <stdio.h>
#include <math.h>
#include <cuda_runtime.h>

// make sure the globals + compute() match the c side
extern "C" {
#include "planets.h"
#include "config.h"
#include "vector.h"
#include "compute.h"
}

// quick cuda error helper (prints but doesn't stop the program)
static void checkCuda(const char *msg, cudaError_t err) {
    if (err != cudaSuccess) {
        fprintf(stderr, "cuda error at %s: %s\n", msg, cudaGetErrorString(err));
    }
}

// each thread handles one body
// uses old pos/vel and writes updated values into new arrays
__global__ void compute_kernel(const vector3 *pos,
                               const vector3 *vel,
                               const double  *mass,
                               vector3 *newPos,
                               vector3 *newVel)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NUMENTITIES) return;

    vector3 accel_sum = {0.0, 0.0, 0.0};

    // loop over all other bodies to compute gravity on i
    for (int j = 0; j < NUMENTITIES; j++) {

        if (i == j) continue;

        double dx = pos[j][0] - pos[i][0];
        double dy = pos[j][1] - pos[i][1];
        double dz = pos[j][2] - pos[i][2];

        double r2 = dx*dx + dy*dy + dz*dz;
        if (r2 == 0.0) continue; // avoid divide by zero

        double r = sqrt(r2);
        double inv_r3 = 1.0 / (r2 * r);

        // gravity factor from body j on i
        double factor = GRAV_CONSTANT * mass[j] * inv_r3;

        accel_sum[0] += factor * dx;
        accel_sum[1] += factor * dy;
        accel_sum[2] += factor * dz;
    }

    // update velocity + position
    for (int k = 0; k < 3; k++) {
        double v = vel[i][k] + accel_sum[k] * INTERVAL;
        newVel[i][k] = v;
        newPos[i][k] = pos[i][k] + v * INTERVAL;
    }
}

// c wrapper so nbody.c can call into cuda version
extern "C" void compute(void)
{
    static vector3 *dPos    = NULL;
    static vector3 *dVel    = NULL;
    static vector3 *dNewPos = NULL;
    static vector3 *dNewVel = NULL;
    static double  *dMass   = NULL;
    static int initialized  = 0;

    // run this part only once
    if (!initialized) {

        // gpu memory for everything
        checkCuda("malloc dPos",
                  cudaMalloc((void**)&dPos, sizeof(vector3) * NUMENTITIES));
        checkCuda("malloc dVel",
                  cudaMalloc((void**)&dVel, sizeof(vector3) * NUMENTITIES));
        checkCuda("malloc dNewPos",
                  cudaMalloc((void**)&dNewPos, sizeof(vector3) * NUMENTITIES));
        checkCuda("malloc dNewVel",
                  cudaMalloc((void**)&dNewVel, sizeof(vector3) * NUMENTITIES));
        checkCuda("malloc dMass",
                  cudaMalloc((void**)&dMass, sizeof(double) * NUMENTITIES));

        // mass never changes so send it once
        checkCuda("copy mass",
                  cudaMemcpy(dMass, mass,
                             sizeof(double) * NUMENTITIES,
                             cudaMemcpyHostToDevice));

        initialized = 1;
    }

    // copy current positions/velocities to gpu
    checkCuda("copy pos",
              cudaMemcpy(dPos, hPos,
                         sizeof(vector3) * NUMENTITIES,
                         cudaMemcpyHostToDevice));

    checkCuda("copy vel",
              cudaMemcpy(dVel, hVel,
                         sizeof(vector3) * NUMENTITIES,
                         cudaMemcpyHostToDevice));

    int threadsPerBlock = 128;
    int blocks = (NUMENTITIES + threadsPerBlock - 1) / threadsPerBlock;

    // launch kernel
    compute_kernel<<<blocks, threadsPerBlock>>>(dPos, dVel, dMass,
                                                dNewPos, dNewVel);

    cudaError_t err = cudaGetLastError();
    checkCuda("kernel launch", err);

    err = cudaDeviceSynchronize();
    checkCuda("sync", err);

    // bring updated results back to cpu
    checkCuda("copy back pos",
              cudaMemcpy(hPos, dNewPos,
                         sizeof(vector3) * NUMENTITIES,
                         cudaMemcpyDeviceToHost));

    checkCuda("copy back vel",
              cudaMemcpy(hVel, dNewVel,
                         sizeof(vector3) * NUMENTITIES,
                         cudaMemcpyDeviceToHost));
}
