#include <cuda_runtime.h>
#include "vector.h"
#include "config.h"

// Define the structure for positions/velocities on the GPU (for better memory access)
struct Body {
    double x, y, z;
};

// Define the tile size for shared memory optimization
#define TILE_SIZE 32

__global__ void cuda_compute(
    vector3 *d_pos,
    vector3 *d_vel,
    const double *d_mass,
    const double G,
    const double dt,
    const int N)
{
    // Global ID: The index of the object 'i' this thread is responsible for updating.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Fused Kernel: Initialize total acceleration vector for object 'i'
    double accel_i_x = 0.0, accel_i_y = 0.0, accel_i_z = 0.0;

    // --- Shared Memory Tiling Setup ---
    // Shared memory to store positions of a TILE_SIZE chunk of source objects (j)
    // We only need the position (vector3, or double[3]) and mass (double) of the source bodies
    __shared__ double s_pos_j[TILE_SIZE][3];
    __shared__ double s_mass_j[TILE_SIZE];

    // Total number of tiles we must process (equivalent to the outer loop in your O(N^2) code)
    int num_tiles = (N + TILE_SIZE - 1) / TILE_SIZE;

    // Loop over all tiles (j_tile) that contain the source bodies (j)
    for (int j_tile = 0; j_tile < num_tiles; ++j_tile) {
        // --- 1. Load Data into Shared Memory (Staging) ---
        // Each thread loads one element from global memory into shared memory.
        int j_base = j_tile * TILE_SIZE; // The starting index of the source objects in this tile.
        int j = j_base + threadIdx.x;    // Global index j for the current thread's load

        if (j < N) {
            // Load source body (j) data into shared memory
            s_pos_j[threadIdx.x][0] = d_pos[j][0];
            s_pos_j[threadIdx.x][1] = d_pos[j][1];
            s_pos_j[threadIdx.x][2] = d_pos[j][2];
            s_mass_j[threadIdx.x] = d_mass[j];
        } else {
            // Fill padding regions with dummy data (to avoid crashes)
            s_pos_j[threadIdx.x][0] = 0.0;
            s_pos_j[threadIdx.x][1] = 0.0;
            s_pos_j[threadIdx.x][2] = 0.0;
            s_mass_j[threadIdx.x] = 0.0;
        }

        // Wait for all TILE_SIZE threads to finish loading the data
        __syncthreads();

        // --- 2. Compute Forces (Data Reuse) ---
        // Every thread (i) now calculates TILE_SIZE forces against the staged source data
        // The index for the source object in shared memory
        for (int tile_j = 0; tile_j < TILE_SIZE; ++tile_j) {

            // Calculate global source index j from the shared memory index
            j = j_base + tile_j;

            // Skip interaction with self or objects outside the system bounds
            if (i == j || j >= N) continue;

            // Read source body data from FAST SHARED MEMORY (s_pos_j, s_mass_j)
            double j_x = s_pos_j[tile_j][0];
            double j_y = s_pos_j[tile_j][1];
            double j_z = s_pos_j[tile_j][2];
            double m_j = s_mass_j[tile_j];

            // Read target body data from GLOBAL MEMORY (d_pos)
            double i_x = d_pos[i][0];
            double i_y = d_pos[i][1];
            double i_z = d_pos[i][2];

            // Calculate distance vector: r = hPos[i] - hPos[j]
            double dx = i_x - j_x;
            double dy = i_y - j_y;
            double dz = i_z - j_z;

            // Calculate distance squared: r^2
            double r2 = dx*dx + dy*dy + dz*dz;

            // Calculation of the acceleration magnitude term (F/m_i)
            // accel_mag = -G * m_j / r^3
            double r = sqrt(r2);
            double inv_r3 = 1.0 / (r2 * r);
            double accel_mag = -G * m_j * inv_r3;

            // Accumulate total acceleration (accel = accel_mag * r)
            accel_i_x += accel_mag * dx;
            accel_i_y += accel_mag * dy;
            accel_i_z += accel_mag * dz;
        }

        // Wait for all threads to finish processing the current tile before loading the next one
        __syncthreads();
    }

    // --- 3. Update Position and Velocity (Euler Integration) ---
    
    // Update velocity (v_new = v_old + a * dt)
    d_vel[i][0] += accel_i_x * dt;
    d_vel[i][1] += accel_i_y * dt;
    d_vel[i][2] += accel_i_z * dt;

    // Update position (p_new = p_old + v_new * dt)
    // Note: The original compute.c used v_new for position update, which is often called modified Euler
    d_pos[i][0] += d_vel[i][0] * dt;
    d_pos[i][1] += d_vel[i][1] * dt;
    d_pos[i][2] += d_vel[i][2] * dt;
}

// New: Host Wrapper function (Called from nbody.c)
extern "C" void launch_cuda_compute(
    vector3 *d_pos,
    vector3 *d_vel,
    const double *d_mass,
    const double G,
    const double dt,
    const int N)
{
    // These should be defined somewhere, perhaps passed in or determined dynamically
    int BLOCK_SIZE = 128; 
    int num_blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // The kernel launch (<<<...>>>) must be inside a function compiled by nvcc
    cuda_compute<<<num_blocks, BLOCK_SIZE>>>(
        d_pos, d_vel, d_mass, G, dt, N
    );
}