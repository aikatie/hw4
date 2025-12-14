# --- Configuration ---
FLAGS= -DDEBUG         # User-requested flags (kept)
LIBS= -lm              # Standard Math Library
ALWAYS_REBUILD=makefile
NUMENTITIES = 1009     # Define a variable for linking (optional but good practice)

# --- CUDA Configuration ---

NVCC = /usr/local/cuda/bin/nvcc
# IMPORTANT: Choose the correct architecture for your GPU (e.g., sm_60 for Pascal, sm_86 for Ampere)
CUDA_ARCH = -arch=sm_86
CUDA_LIBS = -lcudart
C_COMPILER = gcc
CUDA_INCLUDES = -I/usr/local/cuda/include
CUDA_LIBS_PATH = -L/usr/local/cuda/lib64

# --- Build Rules ---

# 1. Final Executable: Link the C object (nbody.o) and the CUDA object (cuda_compute.o)
# We use nvcc for the final link step because it links in the required CUDA runtime libraries.
nbody: nbody.o cuda_compute.o
	$(NVCC) $(CUDA_ARCH) $(FLAGS) $^ -o $@ $(LIBS) $(CUDA_LIBS_PATH) $(CUDA_LIBS)

# 2. Host Code Compilation: Remains standard GCC
# nbody.c is the host code that manages data transfer and kernel launch.
nbody.o: nbody.c planets.h config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(FLAGS) $(CUDA_INCLUDES) -c $<

# 3. Device Code Compilation: NEW RULE using NVCC
# cuda_compute.cu contains your __global__ kernel functions.
cuda_compute.o: cuda_compute.cu config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(CUDA_ARCH) $(FLAGS) -c $< 

# 4. Clean Rule
clean:
	rm -f *.o nbody
