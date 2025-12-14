FLAGS= -DDEBUG
LIBS= -lm
NVCC=nvcc
NVCCFLAGS=-arch=sm_35
ALWAYS_REBUILD=makefile

nbody: nbody.o compute.o
	$(NVCC) $(NVCCFLAGS) $(FLAGS) $^ -o $@ $(LIBS)
nbody.o: nbody.c planets.h config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(NVCCFLAGS) $(FLAGS) -x cu -c $< -o $@
compute.o: compute.cu config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(NVCCFLAGS) $(FLAGS) -c $< -o $@ 
clean:
	rm -f *.o nbody 
