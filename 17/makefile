FLAGS    = -DDEBUG
LIBS     = -lm
ALWAYS_REBUILD = makefile

CC        = gcc
CFLAGS    = $(FLAGS) -O2
NVCC      = nvcc
NVCCFLAGS = $(FLAGS) -O2

nbody: nbody.o compute.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LIBS)

nbody.o: nbody.c planets.h config.h vector.h $(ALWAYS_REBUILD)
	$(CC) $(CFLAGS) -c $< -o $@

compute.o: compute.cu planets.h config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

clean:
	rm -f *.o nbody
