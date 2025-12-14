#include <stdlib.h>
#include <stdio.h>
#include "vector.h"
#include "config.h"
#include "compute_kernels.h"

vector3** d_accelMatrix;
vector3* d_hVel,*d_hPos,*d_accelVectors;
double* d_mass;

extern "C"
{
	// initDeviceMemory: Create storage for numObjects entities in our gpu
	// Parameters: numObjects: number of objects to allocate
	// Returns: None
	// Side Effects: Allocates memory in d_accelMatrix global variable on the GPU device
	void initDeviceMemory()
	{
		int i;
		//create device copies of hPos, hVel, and mass
		cudaMalloc(&d_hPos,sizeof(vector3)*NUMENTITIES);
		cudaMalloc(&d_hVel,sizeof(vector3)*NUMENTITIES);
		cudaMalloc(&d_mass,sizeof(double)*NUMENTITIES);
		cudaMalloc(&d_accelVectors,sizeof(vector3)*NUMENTITIES);
		cudaMemcpy(d_hPos,hPos,sizeof(vector3)*NUMENTITIES,cudaMemcpyHostToDevice);
		cudaMemcpy(d_hVel,hVel,sizeof(vector3)*NUMENTITIES,cudaMemcpyHostToDevice);
		cudaMemcpy(d_mass,mass,sizeof(double)*NUMENTITIES,cudaMemcpyHostToDevice);
		//create acceleration matrix
		vector3* t_accels[NUMENTITIES];
		cudaMalloc(&d_accelMatrix, sizeof(vector3*) * NUMENTITIES);
		for (i = 0; i < NUMENTITIES; i++)
		{
			cudaMalloc(&t_accels[i], sizeof(vector3) * NUMENTITIES);
		}
		cudaMemcpy(d_accelMatrix, t_accels, sizeof(vector3*)*NUMENTITIES, cudaMemcpyHostToDevice);

	}

	// freeDeviceMemory: Free storage allocated by a previous call to initDeviceMemory
	// Parameters: None
	// Returns: None
	// Side Effects: Frees the memory allocated to global variable d_accelMatrix.
	void freeDeviceMemory()
	{
		//need to get host copy of these pointers.
		vector3* t_accels[NUMENTITIES];
		cudaMemcpy(t_accels, d_accelMatrix, sizeof(vector3*)*NUMENTITIES, cudaMemcpyDeviceToHost);
		int i;
		//free device acceleration matrix
		for (i=0;i<NUMENTITIES;i++){
			cudaFree(t_accels[i]);
		}
		cudaFree(d_accelMatrix);
		cudaFree(d_hPos);
		cudaFree(d_hVel);
		cudaFree(d_mass);
		cudaFree(d_accelVectors);
	}

	// compute: Updates the positions and locations of the objects in the system based on gravity.
	// Parameters: None
	// Returns: None
	// Side Effect: Modifies the hPos and hVel arrays with the new positions and accelerations after 1 INTERVAL
	void compute()
	{
		dim3 blockSize2d(BLOCK_SIZE_PER_DIM,BLOCK_SIZE_PER_DIM);
		int numblocksPerDim=(NUMENTITIES+BLOCK_SIZE_PER_DIM-1)/BLOCK_SIZE_PER_DIM;
		dim3 numBlocks2d(numblocksPerDim,numblocksPerDim);
		computeAccel<<<numBlocks2d,blockSize2d>>>(d_hPos,d_mass,d_accelMatrix,NUMENTITIES);
		int blockSize=BLOCK_SIZE;
		int numBlocks=(NUMENTITIES+blockSize-1)/blockSize;
		sumAccel<<<numBlocks,blockSize>>>(d_accelMatrix,d_accelVectors,NUMENTITIES);
		updateBodies<<<numBlocks,blockSize>>>(d_accelVectors,d_hPos,d_hVel,INTERVAL,NUMENTITIES);
		cudaMemcpy(hPos,d_hPos,sizeof(vector3)*NUMENTITIES,cudaMemcpyDeviceToHost);
		cudaMemcpy(hVel,d_hVel,sizeof(vector3)*NUMENTITIES,cudaMemcpyDeviceToHost);
		cudaDeviceSynchronize();
	}
}