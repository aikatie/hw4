# CUDA-Accelerated N-Body Simulation

A parallel implementation of the n-body gravitational force problem using CUDA, simulating the solar system (Sun + 8 planets) with configurable asteroids.

## Overview

This project parallelizes the classical n-body problem using NVIDIA CUDA, where n objects (planets, asteroids) interact gravitationally. The simulation tracks the position and velocity of each object over time, computing O(n²) pairwise gravitational interactions.

**Key Features:**
- CUDA-accelerated computation using GPU parallelization
- Shared memory optimization with 16×16 tiled approach
- Simulates solar system with configurable number of asteroids
- Maintains same output as serial version (within floating-point precision)

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit (nvcc compiler)
- GCC compiler
- Linux/Unix environment (tested on Darwin HPC cluster)

## Project Structure

```
.
├── nbody.c          # Main program: initialization, time loop, I/O
├── compute.cu       # CUDA implementation of compute() function
├── compute.c        # Original serial implementation (reference)
├── compute.h        # Function declaration for compute()
├── vector.h         # Vector3 type definitions and global variable declarations
├── config.h         # Simulation parameters (NUMASTEROIDS, DURATION, etc.)
├── planets.h        # Initial solar system data (Sun + 8 planets)
└── makefile         # Build configuration
```

## Building

### Local Machine

```bash
make
```

### Darwin HPC Cluster

1. Load required modules:
```bash
vpkg_require gcc
vpkg_require cuda
```

2. Compile:
```bash
make
```

## Configuration

Edit `config.h` to adjust simulation parameters:

- `NUMASTEROIDS`: Number of random asteroids (default: 1000)
- `DURATION`: Simulation length (default: 10 years)
- `INTERVAL`: Computation timestep (default: 1 day)
- `MAX_MASS`: Maximum asteroid mass (default: 938e18 kg, approximate mass of Ceres)

## Running

### Local Machine (with GPU)

```bash
./nbody
```

### Darwin HPC Cluster

**Interactive Session:**
```bash
salloc --ntasks=1 --cpus-per-task=1 --gpus=1 --partition=gpu-v100
srun ./nbody
exit
```

**Batch Job:**
Create a batch script (`batch.sh`):
```bash
#!/bin/bash -l
#SBATCH --job-name=nbody
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=nbody-job_%j.out
#SBATCH --error=nbody-job_%j.err
#SBATCH --partition=gpu-v100

srun ./nbody
```

Then submit:
```bash
sbatch batch.sh
```

## Debug Mode

To enable debug output (prints initial and final system state):

```bash
make FLAGS=-DDEBUG
```

Or edit `makefile` to set `FLAGS = -DDEBUG` by default.

## Implementation Details

### CUDA Architecture

The implementation uses a two-kernel approach:

1. **`computePairwiseAccelerationsShared`**: 
   - Computes pairwise gravitational accelerations
   - Uses 2D grid with 16×16 thread blocks
   - Implements shared memory tiling to reduce global memory traffic
   - Each thread computes `accels[i][j]` = acceleration on body i due to body j

2. **`sumAccelerationsAndUpdate`**:
   - Sums all accelerations for each body
   - Updates velocities: `v_new = v_old + a * INTERVAL`
   - Updates positions: `p_new = p_old + v_new * INTERVAL`
   - Uses 1D grid with 256 threads per block

### Memory Management

- **Host arrays** (`hPos`, `hVel`, `mass`): Source of truth, allocated in `nbody.c`
- **Device arrays** (`d_hPos`, `d_hVel`, `d_mass`): GPU memory mirrors
- Data copied to device before time loop, back to host after completion
- Acceleration matrix allocated once and reused for all timesteps

### Performance Optimizations

- **Shared Memory Tiling**: 16×16 tiles cache positions and masses, reducing global memory reads
- **Two-Kernel Design**: Separates computation phases for better parallelization
- **Efficient Grid Layout**: 2D grid for O(n²) pairwise computation, 1D grid for O(n) updates

## Algorithm

For each timestep:
1. Compute pairwise accelerations: For each pair (i, j), calculate gravitational acceleration on i due to j
2. Sum accelerations: For each body i, sum all accelerations from step 1
3. Update velocities: `v[i] += acceleration_sum[i] * INTERVAL`
4. Update positions: `p[i] += v[i] * INTERVAL`

## Output

With `-DDEBUG` flag, the program prints:
- Initial system state (positions, velocities, masses)
- Final system state after simulation
- Total computation time

Without debug flag, only the computation time is printed.

## Verification

The CUDA implementation produces the same results as the serial version (within floating-point precision). The random seed is fixed (1234) for reproducibility.

## Cleaning

```bash
make clean
```

Removes all object files and the executable.

## License

Educational project for CISC 372 (Parallel Computing) at University of Delaware.
