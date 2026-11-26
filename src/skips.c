#include "skips.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* append halving-with-round-up of 'from' (exclusive) down to 1, scaled */
static int push_halving(int *s, int k, int from, int scale)
{
    int v = from;
    while (v > 1) {
        v = (v + 1) / 2;
        s[k++] = v * scale;
    }
    return k;
}

int skips_valid(const skips_t *sk, int p)
{
    if (sk->len < 1 || sk->s[0] != p || sk->s[sk->len - 1] != 1) return 0;
    for (int k = 1; k < sk->len; k++) {
        if (sk->s[k] >= sk->s[k - 1]) return 0;
        if (sk->s[k - 1] > 2 * sk->s[k]) return 0;
    }
    return 1;
}

int skips_make(skips_t *sk, const char *spec, int p, int nodes)
{
    sk->s = malloc(((size_t)p + 2) * sizeof(int));
    sk->len = 0;
    snprintf(sk->name, sizeof sk->name, "%s", spec);
    if (!sk->s || p < 1) return -1;

    int *s = sk->s, k = 0;
    s[k++] = p;
    if (!strcmp(spec, "halving")) {
        k = push_halving(s, k, p, 1);
    } else if (!strcmp(spec, "pow2")) {
        while (s[k - 1] > 1) {
            int v = 1;
            while (2 * v < s[k - 1]) v *= 2;
            s[k++] = v;
        }
    } else if (!strcmp(spec, "sqrt")) {
        int c = (int)ceil(sqrt((double)p));
        while (c * c < p) c++;
        while (c > 1 && (c - 1) * (c - 1) >= p) c--;
        while (s[k - 1] - c > c && s[k - 1] <= 2 * (s[k - 1] - c)) {
            s[k] = s[k - 1] - c;
            k++;
        }
        k = push_halving(s, k, s[k - 1], 1);
    } else if (!strcmp(spec, "full")) {
        for (int v = p - 1; v >= 1; v--) s[k++] = v;
    } else if (!strcmp(spec, "product")) {
        if (nodes < 1 || p % nodes) return -1;
        k = push_halving(s, k, p / nodes, nodes);
        k = push_halving(s, k, nodes, 1);
        snprintf(sk->name, sizeof sk->name, "product%dx%d", nodes, p / nodes);
    } else if (!strncmp(spec, "list:", 5)) {
        const char *c = spec + 5;
        while (*c && k <= p) {
            char *end;
            long v = strtol(c, &end, 10);
            if (end == c) return -1;
            if (v != p || k > 1) s[k++] = (int)v;
            c = *end == ',' ? end + 1 : end;
        }
        snprintf(sk->name, sizeof sk->name, "list");
    } else {
        return -1;
    }
    sk->len = k;
    return skips_valid(sk, p) ? 0 : -1;
}

void skips_free(skips_t *sk)
{
    free(sk->s);
    sk->s = NULL;
    sk->len = 0;
}

void skips_print(const skips_t *sk, char *out, int outlen)
{
    int pos = 0;
    out[0] = '\0';
    for (int k = 0; k < sk->len && pos < outlen - 12; k++)
        pos += snprintf(out + pos, outlen - pos, k ? " %d" : "%d", sk->s[k]);
    if (pos >= outlen - 12 && sk->len > 0) snprintf(out + pos, outlen - pos, " ...");
}
