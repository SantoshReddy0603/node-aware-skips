#ifndef TOPO_H
#define TOPO_H

#include <mpi.h>

/*
 * Node structure of a communicator and renumbered copies of it.
 *   blk : rank = node * n + local   (consecutive ranks share a node)
 *   rr  : rank = local * N + node   (ranks N apart share a node)
 * rr only exists when every node holds the same number of ranks.
 */
typedef struct {
    int p, N, n;            /* n = ranks per node, 0 if nodes differ */
    int node, local;
    MPI_Comm blk, rr;
    MPI_Comm nodecomm;      /* ranks of my node, ordered by local id */
    MPI_Comm lanecomm;      /* ranks with my local id, ordered by node */
    int *node_blk, *node_rr;
} topo_t;

/*
 * emulate_nodes > 0 pretends the ranks are spread over that many nodes in
 * blocks (rank / n), which allows testing on a single machine.
 */
int topo_build(MPI_Comm comm, int emulate_nodes, topo_t *t);
void topo_free(topo_t *t);

#endif
