#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <math.h>
#include "vector.h"
#include "config.h"
#include "planets.h"
#include "compute.h"
#include <cuda_runtime.h>

// NEW: Function prototype for the CUDA kernel (tells gcc that cuda_compute exists)
// Note: We MUST use a C-style function prototype for the host code, 
// NOT the <<<...>>> syntax here.
extern void launch_cuda_compute(
	vector3* d_pos,
	vector3* d_vel,
	const double* d_mass,
	const double G,
	const double dt,
	const int N
);

// represents the objects in the system.  Global variables
vector3 *hVel, *d_hVel;
vector3 *hPos, *d_hPos;
double *mass, * d_mass; // Add d_mass (Device Mass Pointer)

//initHostMemory: Create storage for numObjects entities in our system
//Parameters: numObjects: number of objects to allocate
//Returns: None
//Side Effects: Allocates memory in the hVel, hPos, and mass global variables
void initHostMemory(int numObjects)
{
	hVel = (vector3 *)malloc(sizeof(vector3) * numObjects);
	hPos = (vector3 *)malloc(sizeof(vector3) * numObjects);
	mass = (double *)malloc(sizeof(double) * numObjects);

	// --- NEW: Device Memory Allocation (CUDA) ---
	size_t pos_vel_size = sizeof(vector3) * numObjects;
	size_t mass_size = sizeof(double) * numObjects;

	// Allocate memory on the GPU
	cudaMalloc((void**)&d_hPos, pos_vel_size);
	cudaMalloc((void**)&d_hVel, pos_vel_size);
	cudaMalloc((void**)&d_mass, mass_size);
}

//freeHostMemory: Free storage allocated by a previous call to initHostMemory
//Parameters: None
//Returns: None
//Side Effects: Frees the memory allocated to global variables hVel, hPos, and mass.
void freeHostMemory()
{
	free(hVel);
	free(hPos);
	free(mass);

	// --- NEW: Device Memory Free (CUDA) ---
	cudaFree(d_hPos);
	cudaFree(d_hVel);
	cudaFree(d_mass);
}

//planetFill: Fill the first NUMPLANETS+1 entries of the entity arrays with an estimation
//				of our solar system (Sun+NUMPLANETS)
//Parameters: None
//Returns: None
//Fills the first 8 entries of our system with an estimation of the sun plus our 8 planets.
void planetFill(){
	int i,j;
	double data[][7]={SUN,MERCURY,VENUS,EARTH,MARS,JUPITER,SATURN,URANUS,NEPTUNE};
	for (i=0;i<=NUMPLANETS;i++){
		for (j=0;j<3;j++){
			hPos[i][j]=data[i][j];
			hVel[i][j]=data[i][j+3];
		}
		mass[i]=data[i][6];
	}
}

//randomFill: FIll the rest of the objects in the system randomly starting at some entry in the list
//Parameters: 	start: The index of the first open entry in our system (after planetFill).
//				count: The number of random objects to put into our system
//Returns: None
//Side Effects: Fills count entries in our system starting at index start (0 based)
void randomFill(int start, int count)
{
	int i, j, c = start;
	for (i = start; i < start + count; i++)
	{
		for (j = 0; j < 3; j++)
		{
			hVel[i][j] = (double)rand() / RAND_MAX * MAX_DISTANCE * 2 - MAX_DISTANCE;
			hPos[i][j] = (double)rand() / RAND_MAX * MAX_VELOCITY * 2 - MAX_VELOCITY;
			mass[i] = (double)rand() / RAND_MAX * MAX_MASS;
		}
	}
}

//printSystem: Prints out the entire system to the supplied file
//Parameters: 	handle: A handle to an open file with write access to prnt the data to
//Returns: 		none
//Side Effects: Modifies the file handle by writing to it.
void printSystem(FILE* handle){
	int i,j;
	for (i=0;i<NUMENTITIES;i++){
		fprintf(handle,"pos=(");
		for (j=0;j<3;j++){
			fprintf(handle,"%lf,",hPos[i][j]);
		}
		printf("),v=(");
		for (j=0;j<3;j++){
			fprintf(handle,"%lf,",hVel[i][j]);
		}
		fprintf(handle,"),m=%lf\n",mass[i]);
	}
}

int main(int argc, char **argv)
{
	clock_t t0=clock();
	int t_now;
	//srand(time(NULL));
	srand(1234);
	initHostMemory(NUMENTITIES);
	planetFill();
	randomFill(NUMPLANETS + 1, NUMASTEROIDS);
	//now we have a system.
	#ifdef DEBUG
	printSystem(stdout);
	#endif

	// 1. Allocate Host memory
	initHostMemory(NUMENTITIES);

	// 2. Fill system data on Host (hPos, hVel, mass)
	planetFill();
	randomFill(NUMPLANETS + 1, NUMASTEROIDS);

	// --- NEW: Initial Host to Device Data Transfer ---
	size_t pos_vel_size = sizeof(vector3) * NUMENTITIES;
	size_t mass_size = sizeof(double) * NUMENTITIES;

	// Copy position, velocity, and mass data to the GPU
	cudaMemcpy(d_hPos, hPos, pos_vel_size, cudaMemcpyHostToDevice);
	cudaMemcpy(d_hVel, hVel, pos_vel_size, cudaMemcpyHostToDevice);
	cudaMemcpy(d_mass, mass, mass_size, cudaMemcpyHostToDevice);

	for (t_now=0;t_now<DURATION;t_now+=INTERVAL){
		//compute();
		int BLOCK_SIZE = 128; // The number of threads in a block
		int num_blocks = (NUMENTITIES + BLOCK_SIZE - 1) / BLOCK_SIZE;
		
		// launch_cuda_compute(...) is the new function to call
		launch_cuda_compute(d_hPos, d_hVel, d_mass, GRAV_CONSTANT, INTERVAL, NUMENTITIES);

		// Wait for the GPU to finish execution before proceeding (important for timing/synchronization)
		cudaDeviceSynchronize();
	}
	clock_t t1=clock()-t0;
#ifdef DEBUG
	printSystem(stdout);
#endif
	printf("This took a total time of %f seconds\n",(double)t1/CLOCKS_PER_SEC);

	freeHostMemory();
}
