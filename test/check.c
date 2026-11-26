/*
 * Correctness test: every skip sequence and every nodes x ranks-per-node
 * split of the process count is compared with the MPI library.
 *
 *   mpirun -np P ./check [-v]
 *
 * Checks, per sequence and vector length:
 *   int SUM (exact), int SUM in place, int MAX, double SUM (tolerance),
 *   reduce-scatter against MPI_Reduce_scatter,
 *   bytes sent per rank against the closed forms
 *     total      = (p-1) blocks per phase
 *     inter-node = (N-1) blocks per phase for product skips.
 */
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "skips.h"
#include "topo.h"
#include "traff.h"

static int rank, p, verbose;
static long nfail, ncase;

static int ival(long i, int r) { return (r + 1) * (int)(i % 1021 + 1) + (int)(i % 7); }
static double dval(long i, int r) { return (r + 1) * 1e-3 * (double)(i % 97) + 1.0 / (1 + r); }

static int agree(int ok, MPI_Comm comm)
{
    int g;
    MPI_Allreduce(&ok, &g, 1, MPI_INT, MPI_LAND, comm);
    return g;
}

static void result(const char *seq, const char *what, int m, int ok)
{
    ncase++;
    if (!ok) nfail++;
    if (rank == 0 && (!ok || verbose))
        printf("  %-16s %-18s m=%-7d %s\n", seq, what, m, ok ? "ok" : "FAIL");
}

/* comm is the communicator the sequence runs on; world rank feeds the data */
static void test_values(MPI_Comm comm, const skips_t *sk, int m)
{
    int *si = malloc(m * sizeof(int)), *ri = malloc(m * sizeof(int)),
        *xi = malloc(m * sizeof(int));
    double *sd = malloc(m * sizeof(double)), *rd = malloc(m * sizeof(double)),
           *xd = malloc(m * sizeof(double));
    for (long i = 0; i < m; i++) { si[i] = ival(i, rank); sd[i] = dval(i, rank); }

    MPI_Allreduce(si, xi, m, MPI_INT, MPI_SUM, comm);
    memset(ri, 0x5a, m * sizeof(int));
    traff_allreduce(si, ri, m, MPI_INT, MPI_SUM, comm, sk);
    result(sk->name, "int sum", m, agree(!memcmp(ri, xi, m * sizeof(int)), comm));

    memcpy(ri, si, m * sizeof(int));
    traff_allreduce(MPI_IN_PLACE, ri, m, MPI_INT, MPI_SUM, comm, sk);
    result(sk->name, "int sum in place", m, agree(!memcmp(ri, xi, m * sizeof(int)), comm));

    MPI_Allreduce(si, xi, m, MPI_INT, MPI_MAX, comm);
    traff_allreduce(si, ri, m, MPI_INT, MPI_MAX, comm, sk);
    result(sk->name, "int max", m, agree(!memcmp(ri, xi, m * sizeof(int)), comm));

    MPI_Allreduce(sd, xd, m, MPI_DOUBLE, MPI_SUM, comm);
    traff_allreduce(sd, rd, m, MPI_DOUBLE, MPI_SUM, comm, sk);
    int ok = 1;
    for (long i = 0; i < m; i++)
        if (fabs(rd[i] - xd[i]) > 1e-11 * fabs(xd[i])) ok = 0;
    result(sk->name, "double sum", m, agree(ok, comm));

    /* reduce-scatter: my block only */
    int cr, cp;
    MPI_Comm_rank(comm, &cr);
    MPI_Comm_size(comm, &cp);
    int *counts = malloc(cp * sizeof(int));
    for (int b = 0; b < cp; b++) counts[b] = traff_block_count(m, cp, b);
    MPI_Reduce_scatter(si, xi, counts, MPI_INT, MPI_SUM, comm);
    memset(ri, 0x5a, m * sizeof(int));
    traff_reduce_scatter(si, ri, m, MPI_INT, MPI_SUM, comm, sk);
    result(sk->name, "reduce-scatter", m,
           agree(!memcmp(ri, xi, counts[cr] * sizeof(int)), comm));

    free(counts);
    free(si); free(ri); free(xi); free(sd); free(rd); free(xd);
}

/* bytes sent per rank with equal blocks of B ints */
static void test_volume(MPI_Comm comm, const skips_t *sk, const int *node_of,
                        int N, int expect_inter_blocks)
{
    enum { B = 4 };
    int m = p * B;
    int *s = malloc(m * sizeof(int)), *r = malloc(m * sizeof(int));
    for (long i = 0; i < m; i++) s[i] = ival(i, rank);
    traff_stats_reset(node_of);
    traff_allreduce(s, r, m, MPI_INT, MPI_SUM, comm, sk);
    traff_stats.enabled = 0;

    int ok = 1;
    double blk = B * sizeof(int);
    for (int ph = 0; ph < 2; ph++) {
        double intra = 0, inter = 0;
        for (int k = 0; k < traff_stats.rounds[ph]; k++) {
            intra += traff_stats.intra[ph][k];
            inter += traff_stats.inter[ph][k];
        }
        if (intra + inter != (p - 1) * blk) ok = 0;
        if (expect_inter_blocks >= 0 && inter != expect_inter_blocks * blk) ok = 0;
        if (traff_stats.rounds[ph] != sk->len - 1 && p > 1) ok = 0;
    }
    (void)N;
    result(sk->name, "volume", m, agree(ok, comm));
    free(s); free(r);
}

static void run_sequence(MPI_Comm comm, const skips_t *sk, const int *node_of,
                         int N, int expect_inter_blocks)
{
    int sizes[] = {1, 2, 7, p - 1, p, p + 1, 3 * p + 2, 1000, 1001, 65539};
    /* whole rounds, then segmented rounds (1, 5 and 1024 elements of 4 or 8 bytes) */
    long segs[] = {0, 8, 40, 8192};
    /* direct input/output, and the rotated-copy form */
    for (int rot = 0; rot < 2; rot++) {
        traff_rotated = rot;
        for (unsigned g = 0; g < sizeof segs / sizeof segs[0]; g++) {
            traff_segment_bytes = segs[g];
            for (unsigned i = 0; i < sizeof sizes / sizeof sizes[0]; i++)
                if (sizes[i] > 0) test_values(comm, sk, sizes[i]);
            test_volume(comm, sk, node_of, N, expect_inter_blocks);
        }
    }
    traff_rotated = 0;
    traff_segment_bytes = 0;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    verbose = argc > 1 && !strcmp(argv[1], "-v");

    const char *flat[] = {"halving", "pow2", "sqrt", "full"};
    for (int i = 0; i < 4; i++) {
        skips_t sk;
        if (skips_make(&sk, flat[i], p, 1) == 0) {
            char buf[256];
            skips_print(&sk, buf, sizeof buf);
            if (rank == 0 && verbose) printf("%s: %s\n", sk.name, buf);
            run_sequence(MPI_COMM_WORLD, &sk, NULL, 1, -1);
        } else {
            result(flat[i], "build", p, 0);
        }
        skips_free(&sk);
    }

    /* every split of p into N nodes of n ranks */
    for (int N = 1; N <= p; N++) {
        if (p % N) continue;
        topo_t t;
        if (topo_build(MPI_COMM_WORLD, N, &t)) { result("topo", "build", p, 0); continue; }
        skips_t sk;
        if (skips_make(&sk, "product", p, N) == 0) {
            char buf[256];
            skips_print(&sk, buf, sizeof buf);
            if (rank == 0 && verbose) printf("%s: %s\n", sk.name, buf);
            run_sequence(t.rr, &sk, t.node_rr, N, N - 1);
        } else {
            result("product", "build", p, 0);
        }
        skips_free(&sk);
        if (skips_make(&sk, "halving", p, 1) == 0) {
            snprintf(sk.name, sizeof sk.name, "halving-blk%dx%d", N, p / N);
            test_volume(t.blk, &sk, t.node_blk, N, -1);
            snprintf(sk.name, sizeof sk.name, "halving-rr%dx%d", N, p / N);
            test_volume(t.rr, &sk, t.node_rr, N, -1);
        }
        skips_free(&sk);
        topo_free(&t);
    }

    traff_release();
    if (rank == 0)
        printf("p=%-3d cases=%-5ld failures=%ld  %s\n", p, ncase, nfail,
               nfail ? "FAIL" : "PASS");
    MPI_Finalize();
    return nfail ? 1 : 0;
}
