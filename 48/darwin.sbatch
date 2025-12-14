#!/bin/bash
#SBATCH -J nbody
#SBATCH -o nbody.%j.out
#SBATCH -e nbody.%j.err
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -t 00:10:00
#SBATCH --mem=8G

module purge
module load cuda || true

echo "Building…"
make clean && make

echo "Running…"
srun ./nbody
