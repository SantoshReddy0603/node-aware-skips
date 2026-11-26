#ifndef TRAFF_H
#define TRAFF_H

#include <mpi.h>
#include "skips.h"

/*
 * Reduce-scatter and allreduce on a circulant graph (Traff, ACM TOPC 12(4),
 * 2025). The vector of 'count' elements is cut into p blocks; block b has
 * count/p elements, the first count%p blocks one more. The operator must be
 * commutative. Communication follows the skip sequence 'sk'.
 */

/* recvbuf receives this rank's reduced block (size as described above) */
int traff_reduce_scatter(const void *sendbuf, void *recvbuf, int count,
                         MPI_Datatype dt, MPI_Op op, MPI_Comm comm,
                         const skips_t *sk);

/* sendbuf may be MPI_IN_PLACE */
int traff_allreduce(const void *sendbuf, void *recvbuf, int count,
                    MPI_Datatype dt, MPI_Op op, MPI_Comm comm,
                    const skips_t *sk);

/* number of elements / first element of block b */
int traff_block_count(int count, int p, int b);
int traff_block_displ(int count, int p, int b);

void traff_release(void);

/*
 * Segment size in bytes for the reduce-scatter rounds (0, the default: one
 * message per round). With a segment size, each round is sent in pieces of
 * this size, and the reduction of one piece overlaps the arrival of the next.
 */
extern long traff_segment_bytes;

/*
 * 0 (the default): the first round reads the input directly and the allgather
 * writes the output directly. 1: the whole vector is first copied into a
 * rotated work buffer and copied back at the end (the simpler original form,
 * kept for comparison).
 */
extern int traff_rotated;

/*
 * Optional accounting of the bytes this rank sends. node_of[v] is the node
 * of rank v in the communicator passed to the calls above. Phase 0 is the
 * reduce-scatter, phase 1 the allgather.
 */
#define TRAFF_MAX_ROUNDS 4096
typedef struct {
    int enabled;
    const int *node_of;
    int rounds[2];
    double intra[2][TRAFF_MAX_ROUNDS];
    double inter[2][TRAFF_MAX_ROUNDS];
} traff_stats_t;

extern traff_stats_t traff_stats;
void traff_stats_reset(const int *node_of);

#endif
