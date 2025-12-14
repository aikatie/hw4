#include "cuda.h"
#include "vector.h"
#include "config.h"

//computeAccel: computes a single entry in the accels table
//Parameters: 	pos:	device memory holding positions of objects
//				mass: 	device memory holding mass of objects
//				numElements: the number of objects
//Returns:		None
__global__
void computeAccel(vector3* pos, double* masses,vector3** accels,int numElements ){
	int i=blockIdx.x*blockDim.x+threadIdx.x;
	int j=blockIdx.y*blockDim.y+threadIdx.y;
	if (i==j) return;
	if (i>=numElements||j>=numElements) return;
		vector3 distance;
		distance[0]=pos[i][0]-pos[j][0];
		distance[1]=pos[i][1]-pos[j][1];
		distance[2]=pos[i][2]-pos[j][2];
		double magnitude_sq=distance[0]*distance[0]+distance[1]*distance[1]+distance[2]*distance[2];
		double magnitude=sqrt(magnitude_sq);
		double accelmag=-1*GRAV_CONSTANT*masses[j]/magnitude_sq;
		accels[i][j][0]=accelmag*distance[0]/magnitude;
		accels[i][j][1]=accelmag*distance[1]/magnitude;
		accels[i][j][2]=accelmag*distance[2]/magnitude;
}

//sumAccel: Sums up a column in the acceleration matrix
//Parameters: 	accelMatrix:	device memory holding the pairwise acceleration matrix
//				accelVectors:	device memory to receive the sums of each olumn
//				numElements: the number of objects
//Returns:		None
__global__ 
void sumAccel(vector3** accelMatrix,vector3* accelVectors,int numElements){
	int i=blockIdx.x*blockDim.x+threadIdx.x;
	if (i>=numElements) return;
	int j;
	accelVectors[i][0]=0.0;accelVectors[i][1]=0.0;accelVectors[i][2]=0.0;
	for (j=0;j<numElements;j++){
		accelVectors[i][0]+=accelMatrix[i][j][0];
		accelVectors[i][1]+=accelMatrix[i][j][1];
		accelVectors[i][2]+=accelMatrix[i][j][2];
	}
}

//UpdateBodies: Updates the velocity and position of objects
//Parameters: 	pos:	device memory holding positions of objects
//				vel:	device memory holding velocities of objects
//				interval: the time interval for each iteration in seconds
//				numElements: the number of objects
//Returns:		None
__global__ 
void updateBodies(vector3* accelVectors,vector3* pos,vector3* vel,int interval,int numElements){
	int i=blockIdx.x*blockDim.x+threadIdx.x;
	if (i>=numElements) return;
	vel[i][0]+=accelVectors[i][0]*interval;
	vel[i][1]+=accelVectors[i][1]*interval;
	vel[i][2]+=accelVectors[i][2]*interval;
	pos[i][0]+=vel[i][0]*interval;
	pos[i][1]+=vel[i][1]*interval;
	pos[i][2]+=vel[i][2]*interval;
}
