FLAGS = -DDEBUG
LIBS = -lm
NVCCFLAGS = -O3 -use_fast_math -arch=sm_75

nbody: nbody.o compute.o
	nvcc $(FLAGS) $^ -o $@ $(LIBS)
nbody.o: nbody.c planets.h config.h vector.h
	gcc $(FLAGS) -c $<
compute.o: compute.cu config.h vector.h
	nvcc -c compute.cu
clean:
	rm -f *.o nbody