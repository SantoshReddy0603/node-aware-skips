/*
 * Allreduce benchmark (MPI_DOUBLE, MPI_SUM): library MPI_Allreduce against
 * the circulant-graph allreduce with different skip sequences and rank
 * numberings, and a multi-lane composition of library collectives.
 *
 *   mpirun -np P ./bench [-N nodes] [-s minelems] [-S maxelems] [-f factor] [-r reps]
 *                        [-a alg,alg,...] [-l name=numbering:skip,skip,...]
 *
 *   -N  emulate this many nodes (ranks in blocks); default: detect real nodes
 *   -a  subset of: native halving-world halving-blk halving-rr product
 *       pow2-blk sqrt-blk multilane halving-rr-rot product-rot
 *       (-rot: the whole vector is copied into a rotated work buffer and back)
 *   -l  extra sequence, numbering is blk or rr, e.g. -l dp=rr:80,40,24,16,8,4,2,1
 *   -g  segment sizes in bytes for extra product rows, e.g. -g 65536,262144
 *       gives product-g64k and product-g256k
 *   -f  size step factor (default 8); -s 2 -f 4 -S 8388608 gives 16 B .. 64 MiB
 *
 * With I_MPI_ADJUST_ALLREDUCE=k set, the library row is named native-k.
 * With BENCH_TAG=x set, every row name gets the suffix @x.
 *
 * Time per call is the maximum over ranks; median, minimum and mean over the
 * repetitions are reported. Output lines starting with "CSV," are data.
 */
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "skips.h"
#include "topo.h"
#include "traff.h"

enum { K_NATIVE, K_TRAFF, K_MULTILANE };

typedef struct {
    char name[48];
    int kind;
    MPI_Comm comm;
    const int *node_of;
    skips_t sk;
    long seg;
    int rot;
} alg_t;

static int rank, p;
static topo_t topo;
static alg_t algs[32];
static int nalg;

static int *ml_counts, *ml_displs;
static double *ml_a, *ml_b;
static long ml_cap;

static int multilane(const double *sb, double *rb, int count)
{
    int n = topo.n;
    if (count / n + 1 > ml_cap) {
        free(ml_a); free(ml_b);
        ml_cap = count / n + 1;
        ml_a = malloc(ml_cap * sizeof(double));
        ml_b = malloc(ml_cap * sizeof(double));
    }
    for (int i = 0; i < n; i++) {
        ml_counts[i] = count / n + (i < count % n);
        ml_displs[i] = i ? ml_displs[i - 1] + ml_counts[i - 1] : 0;
    }
    MPI_Reduce_scatter(sb, ml_a, ml_counts, MPI_DOUBLE, MPI_SUM, topo.nodecomm);
    MPI_Allreduce(ml_a, ml_b, ml_counts[topo.local], MPI_DOUBLE, MPI_SUM, topo.lanecomm);
    MPI_Allgatherv(ml_b, ml_counts[topo.local], MPI_DOUBLE, rb, ml_counts, ml_displs,
                   MPI_DOUBLE, topo.nodecomm);
    return MPI_SUCCESS;
}

static inline void run(const alg_t *a, const double *sb, double *rb, int count)
{
    switch (a->kind) {
    case K_NATIVE: MPI_Allreduce(sb, rb, count, MPI_DOUBLE, MPI_SUM, a->comm); break;
    case K_TRAFF:
        traff_segment_bytes = a->seg;
        traff_rotated = a->rot;
        traff_allreduce(sb, rb, count, MPI_DOUBLE, MPI_SUM, a->comm, &a->sk); break;
    default: multilane(sb, rb, count);
    }
}

static int wanted(const char *list, const char *name)
{
    if (!list) return 1;
    size_t n = strlen(name);
    for (const char *c = list; c && *c; c = strchr(c, ',') ? strchr(c, ',') + 1 : NULL)
        if (!strncmp(c, name, n) && (c[n] == ',' || c[n] == '\0')) return 1;
    return 0;
}

static void add_traff(const char *list, const char *name, const char *spec,
                      MPI_Comm comm, const int *node_of, int force)
{
    if (comm == MPI_COMM_NULL || (!force && !wanted(list, name))) return;
    alg_t *a = &algs[nalg];
    if (skips_make(&a->sk, spec, p, topo.N)) {
        if (rank == 0) printf("# %s: no valid sequence for p=%d, skipped\n", name, p);
        skips_free(&a->sk);
        return;
    }
    snprintf(a->name, sizeof a->name, "%s", name);
    a->kind = K_TRAFF;
    a->comm = comm;
    a->node_of = node_of;
    nalg++;
}

static int cmp_dbl(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int emul = 0, reps_fixed = 0;
    long min_e = 1, max_e = 1L << 21, step = 8;
    const char *list = NULL, *extra[8], *segs = NULL;
    int nextra = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-N") && i + 1 < argc) emul = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) min_e = atol(argv[++i]);
        else if (!strcmp(argv[i], "-S") && i + 1 < argc) max_e = atol(argv[++i]);
        else if (!strcmp(argv[i], "-g") && i + 1 < argc) segs = argv[++i];
        else if (!strcmp(argv[i], "-f") && i + 1 < argc) step = atol(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) reps_fixed = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-a") && i + 1 < argc) list = argv[++i];
        else if (!strcmp(argv[i], "-l") && i + 1 < argc && nextra < 8) extra[nextra++] = argv[++i];
        else {
            if (rank == 0) fprintf(stderr, "unknown option %s\n", argv[i]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    if (step < 2) step = 2;
    const char *tag = getenv("BENCH_TAG");

    if (topo_build(MPI_COMM_WORLD, emul, &topo)) {
        if (rank == 0) fprintf(stderr, "-N must divide the number of ranks\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int wr;
    MPI_Comm_rank(topo.blk, &wr);

    if (wanted(list, "native")) {
        const char *forced = getenv("I_MPI_ADJUST_ALLREDUCE");
        if (forced && *forced)
            snprintf(algs[nalg].name, sizeof algs[nalg].name, "native-%s", forced);
        else
            snprintf(algs[nalg].name, sizeof algs[nalg].name, "native");
        algs[nalg].kind = K_NATIVE;
        algs[nalg].comm = MPI_COMM_WORLD;
        nalg++;
    }
    /* node of each world rank, for accounting on the launcher's numbering */
    int *node_world = calloc(p, sizeof(int)), *tmp = calloc(p, sizeof(int));
    tmp[rank] = topo.node;
    MPI_Allreduce(tmp, node_world, p, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    free(tmp);

    add_traff(list, "halving-world", "halving", MPI_COMM_WORLD, node_world, 0);
    add_traff(list, "halving-blk", "halving", topo.blk, topo.node_blk, 0);
    add_traff(list, "halving-rr", "halving", topo.rr, topo.node_rr, 0);
    add_traff(list, "product", "product", topo.rr, topo.node_rr, 0);
    /* the same two sequences with the whole vector copied in and out */
    int before = nalg;
    add_traff(list, "halving-rr-rot", "halving", topo.rr, topo.node_rr, 0);
    if (nalg > before) algs[nalg - 1].rot = 1;
    before = nalg;
    add_traff(list, "product-rot", "product", topo.rr, topo.node_rr, 0);
    if (nalg > before) algs[nalg - 1].rot = 1;
    add_traff(list, "pow2-blk", "pow2", topo.blk, topo.node_blk, 0);
    add_traff(list, "sqrt-blk", "sqrt", topo.blk, topo.node_blk, 0);
    for (int i = 0; i < nextra; i++) {
        char name[48], spec[4096];
        const char *eq = strchr(extra[i], '='), *col = eq ? strchr(eq, ':') : NULL;
        if (!eq || !col) continue;
        snprintf(name, sizeof name, "%.*s", (int)(eq - extra[i]), extra[i]);
        snprintf(spec, sizeof spec, "list:%s", col + 1);
        int rr = !strncmp(eq + 1, "rr", 2);
        add_traff(NULL, name, spec, rr ? topo.rr : topo.blk,
                  rr ? topo.node_rr : topo.node_blk, 1);
    }
    for (const char *c = segs; c && *c; c = strchr(c, ',') ? strchr(c, ',') + 1 : NULL) {
        long g = atol(c);
        if (g <= 0) continue;
        char name[48];
        if (g % 1024) snprintf(name, sizeof name, "product-g%ld", g);
        else snprintf(name, sizeof name, "product-g%ldk", g / 1024);
        int before = nalg;
        add_traff(NULL, name, "product", topo.rr, topo.node_rr, 1);
        if (nalg > before) algs[nalg - 1].seg = g;
    }
    if (topo.n > 0 && wanted(list, "multilane")) {
        snprintf(algs[nalg].name, sizeof algs[nalg].name, "multilane");
        algs[nalg].kind = K_MULTILANE;
        algs[nalg].comm = MPI_COMM_WORLD;
        ml_counts = malloc(topo.n * sizeof(int));
        ml_displs = malloc(topo.n * sizeof(int));
        nalg++;
    }

    if (rank == 0) {
        char lib[MPI_MAX_LIBRARY_VERSION_STRING], host[256] = "";
        int len;
        MPI_Get_library_version(lib, &len);
        char *nl = strchr(lib, '\n');
        if (nl) *nl = '\0';
        gethostname(host, sizeof host);
        printf("# library: %s\n# first host: %s\n", lib, host);
        printf("# ranks %d, nodes %d (%s), ranks per node %d\n", p, topo.N,
               emul ? "emulated" : "detected", topo.n);
        for (int i = 0; i < nalg; i++) {
            if (algs[i].kind != K_TRAFF) continue;
            char buf[512];
            skips_print(&algs[i].sk, buf, sizeof buf);
            printf("# %-14s rounds %2d  skips %s\n", algs[i].name, algs[i].sk.len - 1, buf);
        }
        printf("CSV,alg,p,nodes,ppn,elems,bytes,reps,median_s,min_s,mean_s,"
               "inter_bytes_per_rank,intra_bytes_per_rank,rounds,ok\n");
        fflush(stdout);
    }

    for (long m = min_e; m <= max_e; m *= step) {
        double *sb = malloc(m * sizeof(double)), *rb = malloc(m * sizeof(double)),
               *ref = malloc(m * sizeof(double));
        for (long i = 0; i < m; i++) sb[i] = (wr + 1) * 1e-3 * (double)(i % 97) + 1.0;
        MPI_Allreduce(sb, ref, (int)m, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        int reps = reps_fixed;
        if (reps <= 0) {
            long r = (1L << 26) / (m * (long)sizeof(double));
            reps = r > 200 ? 200 : r < 20 ? 20 : (int)r;
        }
        double *t = malloc(reps * sizeof(double)), *g = malloc(reps * sizeof(double));

        for (int a = 0; a < nalg; a++) {
            alg_t *al = &algs[a];

            /* one accounted call, also used as the correctness check */
            double inter = 0, intra = 0;
            traff_stats_reset(al->node_of);
            traff_stats.enabled = al->kind == K_TRAFF;
            memset(rb, 0, m * sizeof(double));
            run(al, sb, rb, (int)m);
            traff_stats.enabled = 0;
            if (al->kind == K_TRAFF) {
                double loc[2] = {0, 0}, glob[2];
                for (int ph = 0; ph < 2; ph++)
                    for (int k = 0; k < traff_stats.rounds[ph]; k++) {
                        loc[0] += traff_stats.inter[ph][k];
                        loc[1] += traff_stats.intra[ph][k];
                    }
                MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                inter = glob[0] / p;
                intra = glob[1] / p;
            }
            int ok = 1, gok;
            for (long i = 0; i < m; i++)
                if (fabs(rb[i] - ref[i]) > 1e-10 * fabs(ref[i])) { ok = 0; break; }
            MPI_Allreduce(&ok, &gok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

            int warm = reps / 10 + 2;
            for (int w = 0; w < warm; w++) run(al, sb, rb, (int)m);
            for (int it = 0; it < reps; it++) {
                MPI_Barrier(MPI_COMM_WORLD);
                double t0 = MPI_Wtime();
                run(al, sb, rb, (int)m);
                t[it] = MPI_Wtime() - t0;
            }
            MPI_Reduce(t, g, reps, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if (rank == 0) {
                double mean = 0;
                for (int i = 0; i < reps; i++) mean += g[i];
                mean /= reps;
                qsort(g, reps, sizeof *g, cmp_dbl);
                double med = reps % 2 ? g[reps / 2] : 0.5 * (g[reps / 2 - 1] + g[reps / 2]);
                printf("CSV,%s%s%s,%d,%d,%d,%ld,%ld,%d,%.9f,%.9f,%.9f,%.0f,%.0f,%d,%d\n",
                       al->name, tag ? "@" : "", tag ? tag : "", p, topo.N, topo.n, m, m * (long)sizeof(double), reps,
                       med, g[0], mean, inter, intra,
                       al->kind == K_TRAFF ? 2 * (al->sk.len - 1) : 0, gok);
                fflush(stdout);
            }
        }
        free(t); free(g); free(sb); free(rb); free(ref);
    }

    for (int a = 0; a < nalg; a++)
        if (algs[a].kind == K_TRAFF) skips_free(&algs[a].sk);
    free(ml_counts); free(ml_displs); free(ml_a); free(ml_b);
    free(node_world);
    traff_release();
    topo_free(&topo);
    MPI_Finalize();
    return 0;
}
