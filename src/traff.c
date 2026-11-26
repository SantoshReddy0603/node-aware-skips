#include "traff.h"
#include <stdlib.h>
#include <string.h>

traff_stats_t traff_stats;
long traff_segment_bytes;
int traff_rotated;

/* work buffers, kept between calls */
static char *W, *T;
static size_t Wcap, Tcap;

typedef struct {
    int p, r, rem;
    long m, base;
    MPI_Aint ext;
    MPI_Datatype dt;
    MPI_Op op;
    MPI_Comm comm;
} ctx_t;

static inline long disp_of(const ctx_t *c, int b)
{
    return (long)b * c->base + (b < c->rem ? b : c->rem);
}

/*
 * Element offset of R[i] in the rotated work buffer. R[i] is the block that
 * belongs to rank (r+i) mod p, so the buffer is the input vector rotated
 * left by the displacement of block r and every range R[a..b) is contiguous.
 */
static inline long roff(const ctx_t *c, int i)
{
    int b = c->r + i;
    long d = disp_of(c, c->r);
    return b < c->p ? disp_of(c, b) - d : disp_of(c, b - c->p) + c->m - d;
}

int traff_block_count(int count, int p, int b)
{
    return count / p + (b < count % p);
}

int traff_block_displ(int count, int p, int b)
{
    int rem = count % p;
    return b * (count / p) + (b < rem ? b : rem);
}

void traff_stats_reset(const int *node_of)
{
    memset(&traff_stats, 0, sizeof traff_stats);
    traff_stats.node_of = node_of;
    traff_stats.enabled = 1;
}

void traff_release(void)
{
    free(W);
    free(T);
    W = T = NULL;
    Wcap = Tcap = 0;
}

static int grow(char **buf, size_t *cap, size_t need)
{
    if (need <= *cap) return 0;
    free(*buf);
    *buf = malloc(need ? need : 1);
    *cap = *buf ? need : 0;
    return *buf ? 0 : -1;
}

static long segment_elems(const ctx_t *c);

static int setup(ctx_t *c, int count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm)
{
    MPI_Aint lb;
    MPI_Comm_size(comm, &c->p);
    MPI_Comm_rank(comm, &c->r);
    MPI_Type_get_extent(dt, &lb, &c->ext);
    c->m = count;
    c->base = count / c->p;
    c->rem = count % c->p;
    c->dt = dt;
    c->op = op;
    c->comm = comm;
    if (grow(&W, &Wcap, (size_t)count * c->ext)) return MPI_ERR_NO_MEM;
    if (grow(&T, &Tcap, (size_t)count * c->ext)) return MPI_ERR_NO_MEM;
    long g = segment_elems(c);
    if (g > 0 && grow(&T, &Tcap, (size_t)2 * g * c->ext)) return MPI_ERR_NO_MEM;
    return MPI_SUCCESS;
}

static void rotate_in(const ctx_t *c, const char *in)
{
    size_t d = (size_t)disp_of(c, c->r) * c->ext, all = (size_t)c->m * c->ext;
    memcpy(W, in + d, all - d);
    memcpy(W + (all - d), in, d);
}

static void rotate_out(const ctx_t *c, char *out)
{
    size_t d = (size_t)disp_of(c, c->r) * c->ext, all = (size_t)c->m * c->ext;
    memcpy(out + d, W, all - d);
    memcpy(out, W + (all - d), d);
}

static inline void account(const ctx_t *c, int phase, int round, int to, long elems)
{
    traff_stats_t *st = &traff_stats;
    if (!st->enabled || round >= TRAFF_MAX_ROUNDS) return;
    double bytes = (double)elems * (double)c->ext;
    if (st->node_of && st->node_of[to] != st->node_of[c->r]) st->inter[phase][round] += bytes;
    else st->intra[phase][round] += bytes;
    if (round + 1 > st->rounds[phase]) st->rounds[phase] = round + 1;
}

static inline long min_l(long a, long b) { return a < b ? a : b; }

/*
 * One reduce-scatter round cut into segments of g elements. The sent range
 * R[s..sp) and the reduced range R[0..sp-s) do not overlap (sp <= 2s), so
 * segment i+1 can arrive in one half of T while segment i is reduced from the
 * other half, which is still in cache. The partner cuts its send range, whose
 * length is our rn, into the same segments, and messages with equal tags
 * between two ranks arrive in order.
 */
static void round_segmented(const ctx_t *c, int k, int to, int from,
                            long so, long sn, long rn, long g)
{
    /* at least one (possibly empty) message each way, as with MPI_Sendrecv,
     * because the partner may exchange this round unsegmented */
    long ns = sn > 0 ? (sn + g - 1) / g : 1, nr = rn > 0 ? (rn + g - 1) / g : 1;
    long nseg = ns > nr ? ns : nr;
    char *buf[2] = {T, T + (size_t)g * c->ext};
    MPI_Request rq[2][2];
    for (long i = 0; i < nseg && i < 2; i++) {
        rq[i][0] = rq[i][1] = MPI_REQUEST_NULL;
        if (i < nr)
            MPI_Irecv(buf[i], (int)min_l(g, rn - i * g), c->dt, from, k, c->comm, &rq[i][0]);
        if (i < ns)
            MPI_Isend(W + (so + i * g) * c->ext, (int)min_l(g, sn - i * g), c->dt, to, k,
                      c->comm, &rq[i][1]);
    }
    for (long i = 0; i < nseg; i++) {
        int b = (int)(i & 1);
        MPI_Waitall(2, rq[b], MPI_STATUSES_IGNORE);
        if (i < nr)
            MPI_Reduce_local(buf[b], W + i * g * c->ext, (int)min_l(g, rn - i * g), c->dt, c->op);
        long j = i + 2;
        if (j < nseg) {
            rq[b][0] = rq[b][1] = MPI_REQUEST_NULL;
            if (j < nr)
                MPI_Irecv(buf[b], (int)min_l(g, rn - j * g), c->dt, from, k, c->comm, &rq[b][0]);
            if (j < ns)
                MPI_Isend(W + (so + j * g) * c->ext, (int)min_l(g, sn - j * g), c->dt, to, k,
                          c->comm, &rq[b][1]);
        }
    }
}

static long segment_elems(const ctx_t *c)
{
    if (traff_segment_bytes <= 0) return 0;
    long g = traff_segment_bytes / (long)c->ext;
    return g > 0 ? g : 1;
}

/*
 * The range R[i..j) as at most two contiguous pieces of the vector in its
 * natural order (it wraps around where block p-1 ends). Returns the number of
 * non-empty pieces. Two ranks that exchange a range name the same blocks, so
 * both cut it at the same place.
 */
static int pieces(const ctx_t *c, int i, int j, long off[2], long len[2])
{
    long n = roff(c, j) - roff(c, i);
    if (n <= 0) return 0;
    int b = c->r + i;
    long a = disp_of(c, b < c->p ? b : b - c->p);
    long first = min_l(n, c->m - a);
    int k = 0;
    if (first > 0) { off[k] = a; len[k] = first; k++; }
    if (n > first) { off[k] = 0; len[k] = n - first; k++; }
    return k;
}

/* position in the rotated work buffer of element x of the natural vector */
static inline long wpos(const ctx_t *c, long x)
{
    long d = disp_of(c, c->r);
    return x >= d ? x - d : x - d + c->m;
}

static inline long nmsg(long len, long g)
{
    return g > 0 ? (len + g - 1) / g : 1;
}

/*
 * First reduce-scatter round, read straight from the input: R[s..p) is sent
 * from 'in', R[0..p-s) is received into W and reduced with the own input, and
 * only the blocks R[p-s..s) that take no part in the round are copied. This
 * replaces the copy of the whole vector into W. All messages are posted at
 * once (they land in different places of W), and each is reduced as soon as
 * it has arrived.
 */
static void first_round(const ctx_t *c, const char *in, int s, long g)
{
    int p = c->p;
    int to = (c->r + s) % p, from = (c->r - s + p) % p;
    long o[2], l[2], so[2], sl[2], ro[2], rl[2];
    int nc = s > p - s ? pieces(c, p - s, s, o, l) : 0;
    for (int i = 0; i < nc; i++)
        memcpy(W + wpos(c, o[i]) * c->ext, in + o[i] * c->ext, (size_t)l[i] * c->ext);
    int ns = pieces(c, s, p, so, sl), nr = pieces(c, 0, p - s, ro, rl);
    long nsend = 0, nrecv = 0;
    for (int i = 0; i < ns; i++) nsend += nmsg(sl[i], g);
    for (int i = 0; i < nr; i++) nrecv += nmsg(rl[i], g);
    MPI_Request *rq = malloc((size_t)(nsend + nrecv + 1) * sizeof *rq);
    long *rdisp = malloc((size_t)(nrecv + 1) * sizeof *rdisp);
    int *rcnt = malloc((size_t)(nrecv + 1) * sizeof *rcnt);
    long q = 0;
    for (int i = 0; i < nr; i++)
        for (long x = 0; x < rl[i]; x += g > 0 ? g : rl[i]) {
            rdisp[q] = ro[i] + x;
            rcnt[q] = (int)(g > 0 ? min_l(g, rl[i] - x) : rl[i]);
            MPI_Irecv(W + wpos(c, rdisp[q]) * c->ext, rcnt[q], c->dt, from, 1, c->comm, &rq[q]);
            q++;
        }
    for (int i = 0; i < ns; i++)
        for (long x = 0; x < sl[i]; x += g > 0 ? g : sl[i]) {
            int n = (int)(g > 0 ? min_l(g, sl[i] - x) : sl[i]);
            MPI_Isend(in + (so[i] + x) * c->ext, n, c->dt, to, 1, c->comm, &rq[q++]);
        }
    for (long i = 0; i < nrecv; i++) {
        MPI_Wait(&rq[i], MPI_STATUS_IGNORE);
        MPI_Reduce_local(in + rdisp[i] * c->ext, W + wpos(c, rdisp[i]) * c->ext, rcnt[i],
                         c->dt, c->op);
    }
    MPI_Waitall((int)nsend, rq + nrecv, MPI_STATUSES_IGNORE);
    free(rq);
    free(rdisp);
    free(rcnt);
    account(c, 0, 0, to, roff(c, p) - roff(c, s));
}

/* afterwards R[0] in W is the reduced block of rank r */
static void reduce_scatter_rounds(const ctx_t *c, const skips_t *sk, const char *in)
{
    long g = segment_elems(c);
    int k0 = 1;
    if (traff_rotated || sk->len == 1) {
        rotate_in(c, in);
    } else {
        first_round(c, in, sk->s[1], g);
        k0 = 2;
    }
    for (int k = k0; k < sk->len; k++) {
        int sp = sk->s[k - 1], s = sk->s[k];
        int to = (c->r + s) % c->p, from = (c->r - s + c->p) % c->p;
        long so = roff(c, s), sn = roff(c, sp) - so;
        long rn = roff(c, sp - s);
        if (g > 0 && (sn > g || rn > g)) {
            round_segmented(c, k, to, from, so, sn, rn, g);
        } else {
            MPI_Sendrecv(W + so * c->ext, (int)sn, c->dt, to, k,
                         T, (int)rn, c->dt, from, k, c->comm, MPI_STATUS_IGNORE);
            if (rn > 0) MPI_Reduce_local(T, W, (int)rn, c->dt, c->op);
        }
        account(c, 0, k - 1, to, sn);
    }
}

/*
 * R[0] is in W; afterwards 'out' holds the whole result. Every round sends
 * R[0..sp-s) and receives R[s..sp) in place in 'out', in at most two pieces
 * each, so no final copy of the vector is needed.
 */
static void allgather_direct(const ctx_t *c, const skips_t *sk, char *out)
{
    long o[2], l[2];
    int n0 = pieces(c, 0, 1, o, l);
    if (n0 == 1) memcpy(out + o[0] * c->ext, W, (size_t)l[0] * c->ext);
    for (int k = sk->len - 1; k >= 1; k--) {
        int sp = sk->s[k - 1], s = sk->s[k];
        int to = (c->r - s + c->p) % c->p, from = (c->r + s) % c->p;
        long so[2], sl[2], ro[2], rl[2];
        int ns = pieces(c, 0, sp - s, so, sl), nr = pieces(c, s, sp, ro, rl);
        MPI_Request rq[4];
        int q = 0;
        for (int i = 0; i < nr; i++)
            MPI_Irecv(out + ro[i] * c->ext, (int)rl[i], c->dt, from, k, c->comm, &rq[q++]);
        for (int i = 0; i < ns; i++)
            MPI_Isend(out + so[i] * c->ext, (int)sl[i], c->dt, to, k, c->comm, &rq[q++]);
        MPI_Waitall(q, rq, MPI_STATUSES_IGNORE);
        account(c, 1, sk->len - 1 - k, to, roff(c, sp - s));
    }
}

/* R[0] is known; afterwards W holds all blocks R[0..p) */
static void allgather_rounds(const ctx_t *c, const skips_t *sk)
{
    for (int k = sk->len - 1; k >= 1; k--) {
        int sp = sk->s[k - 1], s = sk->s[k];
        int to = (c->r - s + c->p) % c->p, from = (c->r + s) % c->p;
        long sn = roff(c, sp - s);
        long ro = roff(c, s), rn = roff(c, sp) - ro;
        MPI_Sendrecv(W, (int)sn, c->dt, to, k,
                     W + ro * c->ext, (int)rn, c->dt, from, k, c->comm,
                     MPI_STATUS_IGNORE);
        account(c, 1, sk->len - 1 - k, to, sn);
    }
}

int traff_reduce_scatter(const void *sendbuf, void *recvbuf, int count,
                         MPI_Datatype dt, MPI_Op op, MPI_Comm comm,
                         const skips_t *sk)
{
    ctx_t c;
    int rc = setup(&c, count, dt, op, comm);
    if (rc != MPI_SUCCESS) return rc;
    if (sk->len < 1 || sk->s[0] != c.p) return MPI_ERR_ARG;
    if (count <= 0) return MPI_SUCCESS;
    reduce_scatter_rounds(&c, sk, sendbuf);
    memcpy(recvbuf, W, (size_t)roff(&c, 1) * c.ext);
    return MPI_SUCCESS;
}

int traff_allreduce(const void *sendbuf, void *recvbuf, int count,
                    MPI_Datatype dt, MPI_Op op, MPI_Comm comm,
                    const skips_t *sk)
{
    ctx_t c;
    int rc = setup(&c, count, dt, op, comm);
    if (rc != MPI_SUCCESS) return rc;
    if (sk->len < 1 || sk->s[0] != c.p) return MPI_ERR_ARG;
    if (count <= 0) return MPI_SUCCESS;
    reduce_scatter_rounds(&c, sk, sendbuf == MPI_IN_PLACE ? recvbuf : sendbuf);
    if (traff_rotated) {
        allgather_rounds(&c, sk);
        rotate_out(&c, recvbuf);
    } else {
        allgather_direct(&c, sk, recvbuf);
    }
    return MPI_SUCCESS;
}
