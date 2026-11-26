/*
 * Cost of one communication round between pairs of processes, for the
 * alpha-beta-gamma model used to choose skip sequences.
 *
 *   mpirun -np 2k ./linkcost [-S maxbytes] [-r reps]
 *
 * Rank i exchanges with rank i + k (MPI_Sendrecv in both directions, as in a
 * round of the reduce-scatter), for 1, 2, 4, ... and finally k pairs at the
 * same time. Place the first k ranks on one node and the last k on another
 * for inter-node costs, or all 2k on one node for intra-node costs.
 * Also times MPI_Reduce_local (MPI_DOUBLE, MPI_SUM) on rank 0 for gamma.
 *
 * Output: CSV,kind,pairs,bytes,seconds   (median of the slowest pair)
 *         FIT,kind,pairs,alpha_s,beta_s_per_byte   (least squares, >= 64 KiB)
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int cmp_dbl(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n)
{
    qsort(v, n, sizeof *v, cmp_dbl);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    long maxb = 1L << 24;
    int reps = 40;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-S")) maxb = atol(argv[i + 1]);
        else if (!strcmp(argv[i], "-r")) reps = atoi(argv[i + 1]);
    }
    if (p < 2 || p % 2) {
        if (rank == 0) fprintf(stderr, "needs an even number of ranks\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int k = p / 2, partner = rank < k ? rank + k : rank - k, pair = rank % k;

    char host[256] = "", other[256] = "";
    gethostname(host, sizeof host);
    MPI_Sendrecv(host, 256, MPI_CHAR, partner, 0, other, 256, MPI_CHAR, partner, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    const char *kind = strcmp(host, other) ? "inter" : "intra";
    if (rank == 0) printf("# %s <-> %s, up to %d pairs\n", host, other, k);

    char *sb = malloc(maxb), *rb = malloc(maxb);
    memset(sb, 1, maxb);
    memset(rb, 0, maxb);
    double *t = malloc(reps * sizeof(double)), *g = malloc(reps * sizeof(double));

    for (int np = 1; np <= k; np = np < k && 2 * np > k ? k : 2 * np) {
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        int nfit = 0;
        for (long b = 8; b <= maxb; b *= 4) {
            for (int it = -3; it < reps; it++) {
                MPI_Barrier(MPI_COMM_WORLD);
                double t0 = MPI_Wtime();
                if (pair < np)
                    MPI_Sendrecv(sb, (int)b, MPI_BYTE, partner, 1, rb, (int)b, MPI_BYTE,
                                 partner, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (it >= 0) t[it] = MPI_Wtime() - t0;
            }
            MPI_Reduce(t, g, reps, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if (rank == 0) {
                double med = median(g, reps);
                printf("CSV,%s,%d,%ld,%.9f\n", kind, np, b, med);
                if (b >= 65536) {
                    sx += b; sy += med; sxx += (double)b * b; sxy += b * med;
                    nfit++;
                }
            }
        }
        if (rank == 0 && nfit >= 2) {
            double beta = (nfit * sxy - sx * sy) / (nfit * sxx - sx * sx);
            printf("FIT,%s,%d,%.3e,%.3e\n", kind, np, (sy - beta * sx) / nfit, beta);
        }
        if (np == k) break;
    }

    if (rank == 0) {
        long n = maxb / sizeof(double);
        double *a = malloc(n * sizeof(double)), *c = malloc(n * sizeof(double));
        for (long i = 0; i < n; i++) { a[i] = i; c[i] = 1; }
        for (long e = 1024; e <= n; e *= 16) {
            for (int it = 0; it < reps; it++) {
                double t0 = MPI_Wtime();
                MPI_Reduce_local(a, c, (int)e, MPI_DOUBLE, MPI_SUM);
                g[it] = MPI_Wtime() - t0;
            }
            double med = median(g, reps);
            printf("CSV,reduce_local,1,%ld,%.9f\n", e * (long)sizeof(double), med);
            printf("FIT,reduce_local,%ld,0,%.3e\n", e * (long)sizeof(double),
                   med / (e * sizeof(double)));
        }
        free(a); free(c);
    }
    free(sb); free(rb); free(t); free(g);
    MPI_Finalize();
    return 0;
}
