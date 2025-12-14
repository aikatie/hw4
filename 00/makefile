FLAGS= -DDEBUG -g
LIBS= -lm
ALWAYS_REBUILD=makefile
CC=nvcc

nbody: nbody.o compute.o compute_kernels.o
	$(CC) $(FLAGS) $^ -o $@ $(LIBS)
nbody.o: nbody.c planets.h config.h vector.h compute_kernels.h $(ALWAYS_REBUILD)
	$(CC) $(FLAGS) -c $< 
compute.o: compute.cu config.h vector.h compute_kernels.h $(ALWAYS_REBUILD)
	$(CC) $(FLAGS) -c $< 
compute_kernels.o:compute_kernels.cu config.h vector.h $(ALWAYS_REBUILD)
	$(CC) $(FLAGS) -c $< 
clean:
	rm -f *.o nbody 
