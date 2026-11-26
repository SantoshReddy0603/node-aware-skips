#include "topo.h"
#include <stdlib.h>

int topo_build(MPI_Comm comm, int emulate_nodes, topo_t *t)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);
    t->p = p;
    t->blk = t->rr = t->nodecomm = t->lanecomm = MPI_COMM_NULL;
    t->node_blk = t->node_rr = NULL;

    int maxn;
    if (emulate_nodes > 0) {
        if (p % emulate_nodes) return -1;
        t->N = emulate_nodes;
        t->n = p / emulate_nodes;
        t->node = rank / t->n;
        t->local = rank % t->n;
        maxn = t->n;
    } else {
        MPI_Comm shm;
        MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shm);
        int nloc, leader = rank;
        MPI_Comm_rank(shm, &t->local);
        MPI_Comm_size(shm, &nloc);
        MPI_Bcast(&leader, 1, MPI_INT, 0, shm);
        MPI_Comm_free(&shm);

        int *leaders = malloc(p * sizeof(int));
        MPI_Allgather(&leader, 1, MPI_INT, leaders, 1, MPI_INT, comm);
        t->node = 0;
        t->N = 0;
        for (int i = 0; i < p; i++) {
            if (leaders[i] != i) continue;   /* i leads a node */
            t->N++;
            if (i < leader) t->node++;
        }
        free(leaders);

        int minn;
        MPI_Allreduce(&nloc, &minn, 1, MPI_INT, MPI_MIN, comm);
        MPI_Allreduce(&nloc, &maxn, 1, MPI_INT, MPI_MAX, comm);
        t->n = minn == maxn ? maxn : 0;
    }

    MPI_Comm_split(comm, t->node, t->local, &t->nodecomm);
    MPI_Comm_split(comm, t->local, t->node, &t->lanecomm);
    MPI_Comm_split(comm, 0, t->node * maxn + t->local, &t->blk);

    int br;
    MPI_Comm_rank(t->blk, &br);
    t->node_blk = malloc(p * sizeof(int));
    int *mine = calloc(p, sizeof(int));
    mine[br] = t->node;
    MPI_Allreduce(mine, t->node_blk, p, MPI_INT, MPI_SUM, comm);
    free(mine);

    if (t->n > 0) {
        MPI_Comm_split(comm, 0, t->local * t->N + t->node, &t->rr);
        t->node_rr = malloc(p * sizeof(int));
        for (int v = 0; v < p; v++) t->node_rr[v] = v % t->N;
    }
    return 0;
}

void topo_free(topo_t *t)
{
    if (t->blk != MPI_COMM_NULL) MPI_Comm_free(&t->blk);
    if (t->rr != MPI_COMM_NULL) MPI_Comm_free(&t->rr);
    if (t->nodecomm != MPI_COMM_NULL) MPI_Comm_free(&t->nodecomm);
    if (t->lanecomm != MPI_COMM_NULL) MPI_Comm_free(&t->lanecomm);
    free(t->node_blk);
    free(t->node_rr);
    t->node_blk = t->node_rr = NULL;
}
