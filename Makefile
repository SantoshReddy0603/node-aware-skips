MPICC  ?= mpicc
CFLAGS ?= -O3
CFLAGS += -std=gnu99 -Wall -Wextra -Isrc
LDLIBS += -lm

SRC = src/skips.c src/traff.c src/topo.c
HDR = src/skips.h src/traff.h src/topo.h

all: check bench_allreduce linkcost

check: test/check.c $(SRC) $(HDR)
	$(MPICC) $(CFLAGS) -o $@ test/check.c $(SRC) $(LDLIBS)

bench_allreduce: bench/bench.c $(SRC) $(HDR)
	$(MPICC) $(CFLAGS) -o $@ bench/bench.c $(SRC) $(LDLIBS)

linkcost: tools/linkcost.c
	$(MPICC) $(CFLAGS) -o $@ tools/linkcost.c $(LDLIBS)

clean:
	rm -f check bench_allreduce linkcost

.PHONY: all clean
