# ---------- Compiler and base flags ----------
CC      = gcc
CFLAGS  = -Wall -Wextra -std=c11 -g
LIBS    = -lm

# ---------- Feature toggles ----------
DEBUG  ?= 1
OPENMP ?= 1

ifeq ($(DEBUG),1)
CFLAGS += -DDEBUG
endif

ifeq ($(OPENMP),1)
CFLAGS  += -fopenmp
LDFLAGS += -fopenmp
endif

ALWAYS_REBUILD = makefile

OBJ = nbody.o compute.o

# ---------- Final executable ----------
nbody: $(OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LIBS) $(LDFLAGS)

# ---------- Object files ----------
nbody.o: nbody.c planets.h config.h vector.h $(ALWAYS_REBUILD)
	$(CC) $(CFLAGS) -c $<

compute.o: compute.c config.h vector.h $(ALWAYS_REBUILD)
	$(CC) $(CFLAGS) -c $<

# ---------- Utility targets ----------
.PHONY: clean debug release

clean:
	rm -f $(OBJ) nbody

debug:
	$(MAKE) clean
	$(MAKE) DEBUG=1 OPENMP=$(OPENMP)

release:
	$(MAKE) clean
	$(MAKE) DEBUG=0 OPENMP=$(OPENMP)