
NVCC ?= nvcc
CC ?= gcc
FLAGS ?= -DDEBUG
LIBS = -lm
ALWAYS_REBUILD=makefile

TARGET=nbody

OBJS = nbody.o compute.o

$(TARGET): $(OBJS)
	$(NVCC) $(FLAGS) -o $@ $^ $(LIBS)

nbody.o: nbody.c planets.h config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(FLAGS) -c $< -o $@

compute.o: compute.cu config.h vector.h $(ALWAYS_REBUILD)
	$(NVCC) $(FLAGS) -c $< -o $@

clean:
	rm -f *.o $(TARGET)
