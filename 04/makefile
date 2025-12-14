NVCC = nvcc
NVCCFLAGS = -O3 -DDEBUG
CC = gcc
CFLAGS = -DDEBUG -lm

ALWAYS_REBUILD=makefile

nbody: nbody.o compute.o
	$(NVCC) $(NVCCFLAGS) nbody.o compute.o -o nbody

nbody.o: nbody.c planets.h config.h vector.h $(ALWAYS_REBUILD)
	$(CC) $(CFLAGS) -c nbody.c -o nbody.o

compute.o: compute.cu config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(NVCCFLAGS) -c compute.cu -o compute.o

clean:
	rm -f *.o nbody submission_run.txt
