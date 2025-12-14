FLAGS= -DDEBUG
LIBS= -lm
CUDA_LIBS= -lcudart
ALWAYS_REBUILD=makefile
NVCC=nvcc

nbody: nbody.o compute.o
	$(NVCC) $(FLAGS) $^ -o $@ $(CUDA_LIBS) $(LIBS)
nbody.o: nbody.c planets.h config.h vector.h compute.h $(ALWAYS_REBUILD)
	$(NVCC) $(FLAGS) -c $< 
compute.o: compute.cu config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(FLAGS) -c $< 
clean:
	rm -f *.o nbody 