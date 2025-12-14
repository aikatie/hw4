FLAGS= -DDEBUG
LIBS= -lm
ALWAYS_REBUILD=makefile

# Compilers
CC=gcc
NVCC=nvcc

# Default target
nbody: nbody.o compute.o
	$(NVCC) $(FLAGS) $^ -o $@ $(LIBS)

nbody.o: nbody.c planets.h config.h vector.h $(ALWAYS_REBUILD)
	$(CC) $(FLAGS) -c $< -o $@

compute.o: compute.cu config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(FLAGS) -c $< -o $@

clean:
	rm -f *.o nbody