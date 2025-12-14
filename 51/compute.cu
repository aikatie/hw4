extern "C" {

    #include "vector.h"
    #include "config.h"

    // ============================================================
    // Forward declarations of CUDA kernels
    // ============================================================
    __global__ void computeAccelKernel(vector3 *pos, double *mass, vector3 *accels, int N);
    __global__ void updateKernel(vector3 *pos, vector3 *vel, vector3 *accels, int N, double dt);

    // ============================================================
    // Device pointers
    // ============================================================
    __device__ vector3 *dPos;
    __device__ vector3 *dVel;
    __device__ double  *dMass;
    __device__ vector3 *dAccels;

    // host-side pointers
    static vector3 *dPos_h = NULL;
    static vector3 *dVel_h = NULL;
    static double  *dMass_h = NULL;
    static vector3 *dAccels_h = NULL;

    static int gpuInitialized = 0;

    // ============================================================
    // GPU initialization
    // ============================================================
    void initializeGPU() {

        size_t vecSize   = sizeof(vector3) * NUMENTITIES;
        size_t massSize  = sizeof(double)  * NUMENTITIES;
        size_t accelSize = sizeof(vector3) * NUMENTITIES * NUMENTITIES;

        cudaMalloc(&dPos_h, vecSize);
        cudaMalloc(&dVel_h, vecSize);
        cudaMalloc(&dMass_h, massSize);
        cudaMalloc(&dAccels_h, accelSize);

        cudaMemcpy(dPos_h,  hPos,  vecSize,   cudaMemcpyHostToDevice);
        cudaMemcpy(dVel_h,  hVel,  vecSize,   cudaMemcpyHostToDevice);
        cudaMemcpy(dMass_h, mass,  massSize,  cudaMemcpyHostToDevice);
    }

    // ============================================================
    // compute() — launches both kernels each timestep
    // ============================================================
    void compute(){

        if (!gpuInitialized){
            initializeGPU();
            gpuInitialized = 1;
        }

        // -----------------------------
        // Kernel #1: Acceleration matrix
        // -----------------------------
        dim3 block(16,16);
        dim3 grid(
            (NUMENTITIES + block.x - 1) / block.x,
            (NUMENTITIES + block.y - 1) / block.y
        );

        computeAccelKernel<<<grid, block>>>(
            dPos_h,
            dMass_h,
            dAccels_h,
            NUMENTITIES
        );
        cudaDeviceSynchronize();

        // -----------------------------
        // Kernel #2: Update positions & velocities
        // -----------------------------
        int threads = 256;
        int blocks = (NUMENTITIES + threads - 1) / threads;

        updateKernel<<<blocks, threads>>>(
            dPos_h,
            dVel_h,
            dAccels_h,
            NUMENTITIES,
            INTERVAL
        );
        cudaDeviceSynchronize();

        // -----------------------------
        // Copy back to CPU for debugging
        // -----------------------------
        cudaMemcpy(hPos, dPos_h, sizeof(vector3)*NUMENTITIES, cudaMemcpyDeviceToHost);
        cudaMemcpy(hVel, dVel_h, sizeof(vector3)*NUMENTITIES, cudaMemcpyDeviceToHost);
    }

} // END extern "C"



// ======================================================================
// Kernel 1: compute accelerations
// ======================================================================
__global__ void computeAccelKernel(vector3 *pos, double *mass, vector3 *accels, int N){

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= N || j >= N) return;

    if (i == j) {
        accels[i*N + j][0] = 0;
        accels[i*N + j][1] = 0;
        accels[i*N + j][2] = 0;
        return;
    }

    vector3 distance;
    distance[0] = pos[i][0] - pos[j][0];
    distance[1] = pos[i][1] - pos[j][1];
    distance[2] = pos[i][2] - pos[j][2];

    double mag_sq = distance[0]*distance[0] +
                    distance[1]*distance[1] +
                    distance[2]*distance[2];

    double mag = sqrt(mag_sq);
    double accelMag = -GRAV_CONSTANT * mass[j] / mag_sq;

    accels[i*N + j][0] = accelMag * distance[0] / mag;
    accels[i*N + j][1] = accelMag * distance[1] / mag;
    accels[i*N + j][2] = accelMag * distance[2] / mag;
}



// ======================================================================
// Kernel 2: update velocities and positions
// ======================================================================
__global__ void updateKernel(vector3 *pos, vector3 *vel, vector3 *accels, int N, double dt){

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    vector3 sum = {0,0,0};

    for (int j = 0; j < N; j++){
        sum[0] += accels[i*N + j][0];
        sum[1] += accels[i*N + j][1];
        sum[2] += accels[i*N + j][2];
    }

    vel[i][0] += sum[0] * dt;
    vel[i][1] += sum[1] * dt;
    vel[i][2] += sum[2] * dt;

    pos[i][0] += vel[i][0] * dt;
    pos[i][1] += vel[i][1] * dt;
    pos[i][2] += vel[i][2] * dt;
}

