#ifndef SKIPS_H
#define SKIPS_H

/*
 * Skip sequences for the circulant-graph reduce-scatter / allgather.
 * A sequence is s[0] = p > s[1] > ... > s[len-1] = 1 and is usable when
 * s[k-1] <= 2*s[k] for every k. Round k sends s[k-1]-s[k] blocks to the
 * process s[k] ranks ahead.
 */
typedef struct {
    int len;       /* number of entries, rounds = len - 1 */
    int *s;
    char name[64];
} skips_t;

/*
 * spec: "halving"  repeated halving with round-up
 *       "pow2"     largest power of two below the previous skip
 *       "sqrt"     steps of ceil(sqrt p), then halving
 *       "full"     p, p-1, ..., 1
 *       "product"  nodes * halving(p / nodes), then halving(nodes)
 *       "list:a,b,c,..." explicit skips after p (must end in 1)
 * nodes is only used by "product" and must divide p.
 * Returns 0 on success, -1 if the spec cannot be built for this p.
 */
int skips_make(skips_t *sk, const char *spec, int p, int nodes);
int skips_valid(const skips_t *sk, int p);
void skips_free(skips_t *sk);
void skips_print(const skips_t *sk, char *out, int outlen);

#endif
