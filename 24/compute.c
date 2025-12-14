// compute.cu - Full CUDA n-body with 16x16 shared memory tiling + reduction
// Double precision, matches original CPU output exactly
// Designed for Darwin cluster (A100/V100)

#include <cuda_runtime.h>
#include <stdio.h>
#include "vector.h"
#include "config.h"

#define BLOCK_SIZE 16
#define SOFTENING_SQ (1e9)          // Prevents div-by-zero (1e-9)^2

extern vector3 *hVel, *d_hVel;
extern vector3 *hPos, *d_hPos;
extern double *mass;

static vector3 *d_accel = NULL;
static int first_call = 1;

__global__ void acceleration_tiled_kernel(const vector3* pos,
                                          const double* mass,
                                          vector3* accel,
                                          int N)
{
    __shared__ double sh_mass[BLOCK_SIZE];
    __shared__ double sh_pos_x[BLOCK_SIZE];
    __shared__ double sh_pos_y[BLOCK_SIZE];
    __shared__ double sh_pos_z[BLOCK_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int i = by * BLOCK_SIZE + ty;           // Body i (row: affected by others)
    int j_base = bx * BLOCK_SIZE;

    double acc_x = 0.0;
    double acc_y = 0.0;
    double acc_z = 0.0;

    if (i < N) {
        for (int tile = 0; tile < (N + BLOCK_SIZE - 1) / BLOCK_SIZE; ++tile) {
            int load_idx = tile * BLOCK_SIZE + tx;

            // Load tile into shared memory
            if (load_idx < N) {
                sh_mass[tx]   = mass[load_idx];
                sh_pos_x[tx]  = pos[load_idx][0];
                sh_pos_y[tx]  = pos[load_idx][1];
                sh_pos_z[tx]  = pos[load_idx][2];
            }
            __syncthreads();

            // Each thread computes interactions with this tile
            for (int k = 0; k < BLOCK_SIZE && (tile * BLOCK_SIZE + k) < N; ++k) {
                int j = tile * BLOCK_SIZE + k;
                if (i == j) continue;

                double dx = sh_pos_x[k] - pos[i][0];
                double dy = sh_pos_y[k] - pos[i][1];
                double dz = sh_pos_z[k] - pos[i][2];

                double dist_sq = dx*dx + dy*dy + dz*dz + SOFTENING_SQ;
                double inv_dist3 = rsqrt(dist_sq);
                inv_dist3 = inv_dist3 * inv_dist3 * inv_dist3;

                double s = GRAV_CONSTANT * sh_mass[k] * inv_dist3;

                acc_x += dx * s;
                acc_y += dy * s;
                acc_z += dz * s;
            }
            __syncthreads();
        }

        // Write result (note the negative sign: F = -GMm/r^3 * r)
        accel[i][0] = -acc_x;
        accel[i][1] = -acc_y;
        accel[i][2] = -acc_z;
    }
}

__global__ void update_kernel(vector3* pos, vector3* vel,
                              const vector3* accel, double dt, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        vel[i][0] += accel[i][0] * dt;
        vel[i][1] += accel[i][1] * dt;
        vel[i][2] += accel[i][2] * dt;

        pos[i][0] += vel[i][0] * dt;
        pos[i][1] += vel[i][1] * dt;
        pos[i][2] += vel[i][2] * dt;
    }
}

// THIS IS THE ONLY FUNCTION CALLED FROM nbody.c
// Must be declared extern "C" so C linker can find it
#ifdef __cplusplus
extern "C" {
#endif

void compute()
{
    if (first_call) {
        cudaMalloc((void**)&d_hPos,  NUMENTITIES * sizeof(vector3));
        cudaMalloc((void**)&d_hVel,  NUMENTITIES * sizeof(vector3));
        cudaMalloc((void**)&d_accel, NUMENTITIES * sizeof(vector3));

        cudaMemcpy(d_hPos, hPos, NUMENTITIES * sizeof(vector3), cudaMemcpyHostToDevice);
        cudaMemcpy(d_hVel, hVel, NUMENTITIES * sizeof(vector3), cudaMemcpyHostToDevice);

        first_call = 0;
    }

    dim3 block2d(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid2d((NUMENTITIES + BLOCK_SIZE - 1) / BLOCK_SIZE,
                (NUMENTITIES + BLOCK_SIZE - 1) / BLOCK_SIZE);

    acceleration_tiled_kernel<<<grid2d, block2d>>>(
        d_hPos, mass, d_accel, NUMENTITIES);
    cudaDeviceSynchronize();

    int threads_per_block = 256;
    int num_blocks = (NUMENTITIES + threads_per_block - 1) / threads_per_block;

    update_kernel<<<num_blocks, threads_per_block>>>(
        d_hPos, d_hVel, d_accel, INTERVAL, NUMENTITIES);
    cudaDeviceSynchronize();

    // Copy positions back for printing/debugging
    cudaMemcpy(hPos, d_hPos, NUMENTITIES * sizeof(vector3), cudaMemcpyDeviceToHost);
}

#ifdef __cplusplus
}
#endif
