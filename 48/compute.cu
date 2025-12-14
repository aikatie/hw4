
#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>
#include "vector.h"
#include "config.h"

// Flattened index into accels array
__device__ __host__ inline int idx(int i, int j){ return i*NUMENTITIES + j; }

__global__ void k_compute_pairwise(const vector3 *pos, const double *mass, vector3 *accels){
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if(i>=NUMENTITIES || j>=NUMENTITIES) return;

    vector3 a = {0.0,0.0,0.0};

    if(i != j){
        double dx = pos[j][0]-pos[i][0];
        double dy = pos[j][1]-pos[i][1];
        double dz = pos[j][2]-pos[i][2];
        double distSqr = dx*dx + dy*dy + dz*dz + 1e-9; // softening to avoid NaN
        double dist = sqrt(distSqr);
        double mag = GRAV_CONSTANT * mass[j] / (distSqr * dist); // 1/r^3
        a[0] = mag * dx;
        a[1] = mag * dy;
        a[2] = mag * dz;
    }else{
        a[0]=a[1]=a[2]=0.0;
    }
    accels[idx(i,j)][0] = a[0];
    accels[idx(i,j)][1] = a[1];
    accels[idx(i,j)][2] = a[2];
}

// Sum columns j for each i and update velocity and position
__global__ void k_sum_and_update(const vector3 *accels, vector3 *vel, vector3 *pos){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i>=NUMENTITIES) return;

    double ax=0.0, ay=0.0, az=0.0;
    for(int j=0;j<NUMENTITIES;j++){
        int k = idx(i,j);
        ax += accels[k][0];
        ay += accels[k][1];
        az += accels[k][2];
    }

    vel[i][0] += ax * INTERVAL;
    vel[i][1] += ay * INTERVAL;
    vel[i][2] += az * INTERVAL;

    pos[i][0] += vel[i][0] * INTERVAL;
    pos[i][1] += vel[i][1] * INTERVAL;
    pos[i][2] += vel[i][2] * INTERVAL;
}

extern "C" void compute(){
    static bool initialized=false;
    static vector3 *d_pos=nullptr, *d_vel=nullptr, *d_accels=nullptr;
    static double *d_mass=nullptr;

    if(!initialized){
        cudaMalloc((void**)&d_pos, sizeof(vector3)*NUMENTITIES);
        cudaMalloc((void**)&d_vel, sizeof(vector3)*NUMENTITIES);
        cudaMalloc((void**)&d_mass, sizeof(double)*NUMENTITIES);
        cudaMalloc((void**)&d_accels, sizeof(vector3)*NUMENTITIES*NUMENTITIES);
        initialized=true;
    }

    // copy host to device
    cudaMemcpy(d_pos, hPos, sizeof(vector3)*NUMENTITIES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vel, hVel, sizeof(vector3)*NUMENTITIES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mass, mass, sizeof(double)*NUMENTITIES, cudaMemcpyHostToDevice);

    dim3 block2d(16,16);
    dim3 grid2d((NUMENTITIES+block2d.x-1)/block2d.x, (NUMENTITIES+block2d.y-1)/block2d.y);
    k_compute_pairwise<<<grid2d, block2d>>>(d_pos, d_mass, d_accels);

    dim3 block1d(256);
    dim3 grid1d((NUMENTITIES+block1d.x-1)/block1d.x);
    k_sum_and_update<<<grid1d, block1d>>>(d_accels, d_vel, d_pos);

    // copy device to host (updated pos/vel)
    cudaMemcpy(hPos, d_pos, sizeof(vector3)*NUMENTITIES, cudaMemcpyDeviceToHost);
    cudaMemcpy(hVel, d_vel, sizeof(vector3)*NUMENTITIES, cudaMemcpyDeviceToHost);
}
