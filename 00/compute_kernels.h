#define BLOCK_SIZE_PER_DIM	16
#define BLOCK_SIZE	BLOCK_SIZE_PER_DIM*BLOCK_SIZE_PER_DIM

__global__ void computeAccel(vector3* pos,double* masses,vector3** accels,int numElements );
__global__ void sumAccel(vector3** accelMatrix,vector3* accelVectors,int numElements);
__global__ void updateBodies(vector3* accelVectors,vector3* pos,vector3* vel,int interval,int numElements);