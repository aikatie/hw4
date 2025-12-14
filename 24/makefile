FLAGS = -DDEBUG
NVCC  = nvcc
CUDAFLAGS = -arch=sm_70 -lineinfo

nbody: nbody.o compute.o
	$(NVCC) $(CUDAFLAGS) $^ -o nbody -lm

nbody.o: nbody.c
	gcc $(FLAGS) -c $<

compute.o: compute.cu
	$(NVCC) $(CUDAFLAGS) -c $<

clean:
	rm -f nbody *.o
