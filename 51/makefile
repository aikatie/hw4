FLAGS= -DDEBUG
LIBS= -lm
ALWAYS_REBUILD=makefile

#compilers
GCC = gcc
NVCC = nvcc

#object files
OBJS = nbody.o compute.o

#default target
nbody: $(OBJS)
	$(NVCC) $(FLAGS) $(OBJS) -o nbody $(LIBS)

#compile CUDA
compute.o: compute.cu config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(FLAGS) -c compute.cu -o compute.o

#compile C
nbody.o: nbody.c planets.h config.h vector.h $(ALWAYS_REBUILD)
	$(GCC) $(FLAGS) -c nbody.c -o nbody.o

#cleanup
clean:
	rm -f *.o nbody
