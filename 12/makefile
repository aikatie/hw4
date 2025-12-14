NVCC = nvcc
FLAGS = -O2 -DDEBUG
LIBS = -lm
ALWAYS_REBUILD = makefile

nbody: nbody.o compute.o
	$(NVCC) $(FLAGS) $^ -o $@ $(LIBS)

nbody.o: nbody.c planets.h config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(FLAGS) -c $<

compute.o: compute.cu config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(FLAGS) -c compute.cu -o compute.o

clean:
	rm -f *.o nbody
