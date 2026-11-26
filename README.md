# Node-aware skip sequences for round-optimal reduce-scatter and allreduce

Implementation and study of J. L. Träff, "Optimal, Non-pipelined Reduce-scatter
and Allreduce Algorithms" (ACM TOPC 12(4), 2025; arXiv 2410.14234), with an
extension that chooses the skip sequence from the node structure of the
cluster.

**Result in one line:** renumbering the ranks, choosing the skip list from the
node structure, and removing the buffer copies make Träff's algorithm send the
minimum possible data over the network and run **1.34-1.39x faster than the
best Intel MPI algorithm on full nodes at 64 MiB**. The library is still faster
for small messages.

## The problem

p processes each hold a vector cut into p blocks. Process r must end up with
the sum of block r over all processes (reduce-scatter), or with all summed
blocks (allreduce = reduce-scatter followed by the same rounds backwards as an
allgather).

On a cluster, sending inside a node is cheap and sending between nodes is
expensive, because all ranks of a node share one network adapter
(`results/linkcost_job30802.txt`):

| | inside a node | between nodes |
|---|---:|---:|
| one pair exchanging | 0.12 ns/byte | 0.37 ns/byte (3x) |
| all 20 ranks of a node exchanging at once | 0.61 ns/byte | 6.0 ns/byte (10x) |

## Träff's algorithm

The algorithm runs in rounds given by a **skip list** p = s0 > s1 > ... > 1,
where each skip is about half of the previous one (rounded up). In round k
every process sends a pile of partial sums to the process s(k) ranks ahead,
receives one from s(k) ranks behind, and adds it into its own blocks. The
pile is the s(k-1) - s(k) blocks that belong to the ranks s(k) .. s(k-1)-1
ahead.

Example with 8 processes, skip list `8 4 2 1`:

| Round | Send to rank this far ahead | Blocks sent |
|------:|----------------------------:|------------:|
| 1 | 4 | 8-4 = 4 |
| 2 | 2 | 4-2 = 2 |
| 3 | 1 | 2-1 = 1 |

3 rounds and 4+2+1 = 7 blocks per process: ceil(log2 p) rounds and p-1
blocks, both optimal. **The first round sends the biggest pile, over the
longest distance.**

### Why it is slow on full nodes

Take 2 nodes with 4 ranks each, normally numbered:

    node A: ranks 0 1 2 3        node B: ranks 4 5 6 7

In round 1 (skip 4) rank 0 sends to 4, 1 to 5, and so on: every rank sends
the biggest pile across the network at the same time. On 8 nodes x 20 ranks,
about 147 of the 159 blocks each process sends cross the network, and plain
Träff is 3.7x slower than Intel MPI (234 vs 63 ms at 7 x 20, 16 MiB,
`results/bench_job30804.txt`).

## The extension

### Part 1: round-robin numbering

Number the ranks alternately over the nodes, `rank = local * N + node`:

    node A: ranks 0 2 4 6        node B: ranks 1 3 5 7

Now any skip that is a multiple of N (here 2) stays inside the node:

| Round | Skip | Blocks | Goes to |
|------:|-----:|-------:|---------|
| 1 | 4 (even) | 4 | same node (0 to 4) |
| 2 | 2 (even) | 2 | same node (0 to 2) |
| 3 | 1 (odd)  | 1 | other node (0 to 1) |

The big piles stay inside the node, only the last single block crosses.

### Part 2: product skips

In the small example the normal list happened to contain multiples of N. In
general it does not. On 8 nodes x 20 ranks the normal list is

    halving(160) = 160 80 40 20 10 5 3 2 1

and 20, 10, 5, 3, 2, 1 are not multiples of 8, so these rounds still cross the
network. Product skips build the list from the node structure instead:

    skips = N * halving(n), then halving(N) without its leading N

| Step | | Skips | |
|------|---|---|---|
| A | halving(20), each times 8 | `160 80 40 24 16 8` | multiples of 8: stay inside the node |
| B | halving(8) without the first 8 | `4 2 1` | cross nodes |
| | **product skips** | `160 80 40 24 16 8 \| 4 2 1` | |

Blocks sent per round (s(k-1) - s(k)):

| Round | Normal skip | Blocks | Product skip | Blocks | Where (product) |
|------:|------------:|-------:|-------------:|-------:|-----------------|
| 1 | 80 | 80 | 80 | 80 | inside node |
| 2 | 40 | 40 | 40 | 40 | inside node |
| 3 | 20 | 20 | 24 | 16 | inside node |
| 4 | 10 | 10 | 16 | 8  | inside node |
| 5 | 5  | 5  | 8  | 8  | inside node |
| 6 | 3  | 2  | 4  | 4  | across network |
| 7 | 2  | 1  | 2  | 2  | across network |
| 8 | 1  | 1  | 1  | 1  | across network |
| | | **159** | | **159** | **7 across the network** |

Same 8 rounds and same 159 blocks per process, but only 4+2+1 = **7 blocks
cross the network instead of about 147**. N - 1 is the least any schedule can
send between nodes: every result needs a contribution from each of the other
N - 1 nodes.

**Both parts are needed.** Round-robin numbering alone helps only when halving
skips happen to be multiples of N. Blocks per process crossing the network
(`results/internode.csv`, `figures/internode.png`):

| Layout | Normal numbering | Round-robin only | Round-robin + product skips | Lower bound |
|--------|-----------------:|-----------------:|----------------------------:|------------:|
| 8 x 20 | 146.7 of 159 | 39  | **7** | 7 |
| 7 x 20 | 125.8 of 139 | 34  | **6** | 6 |
| 6 x 20 | 105.1 of 119 | 29  | **5** | 5 |
| 6 x 17 | 89.4 of 101  | 101 | **5** | 5 |
| 5 x 20 | 85.8 of 99   | 24  | **4** | 4 |

At 6 x 17 none of 51 26 13 7 4 2 1 is a multiple of 6, so round-robin
numbering alone sends every block across the network.

**Not the same as "reduce inside the node first".** The hierarchical /
multi-lane approach combines data inside the node and then runs the network
part as a separate step. Product skips are still one Träff schedule: every
rank works in every round, and the heavy rounds just happen to pair ranks on
the same node. Multi-lane is benchmarked as a baseline below.

### Part 3: direct input/output and segmented rounds

With parts 1 and 2 alone the network traffic dropped but the time did not
(281 ms vs Intel's 239 ms at 4 x 20, 64 MiB). The straightforward
implementation copies the whole vector into a rotated work buffer (so that
every range of blocks is contiguous) and copies the result back at the end.
With 20 ranks sharing a node's memory bandwidth, these two copies cost as much
as the communication.

- **Direct input/output:** the first reduce-scatter round sends from the input
  and reduces into the work buffer as data arrives, and the allgather receives
  straight into the output. A range of blocks wraps around the end of the
  vector at most once, and both ranks of an exchange name the same blocks, so
  both cut the message at the same place into at most two pieces.
- **Segmented rounds** (`traff_segment_bytes`): each reduce-scatter round is
  sent in pieces, and one piece is reduced while the next arrives.

4 x 20, 64 MiB (`results/direct_job31612.txt`):

| Version | Time |
|---------|-----:|
| Product skips, rotated copies | 281 ms |
| Product skips, direct input/output | 188 ms |
| Product skips, direct, 512 KiB segments | **174 ms** |
| Intel MPI ring (best library) | 235 ms |

Segmenting with the copies still in place gave only 2-8%
(`results/seg4_job31593.txt`). The old form stays available
(`traff_rotated = 1`, benchmark rows `*-rot`).

### Summary of the extension

1. **Round-robin numbering:** decides which skips stay inside a node.
2. **Product skips:** make the big rounds use those skips, so network traffic
   is the minimum, N - 1 blocks per process.
3. **Direct input/output and segmenting:** turn the lower traffic into real
   speedup.

## Results

Cluster: Xeon E5-2630 v4 nodes (2 x 10 cores), 40 Gb/s InfiniBand, Intel MPI
2018.2, fabrics shm:ofa. compute07 does not accept MPI launches, so the runs
use compute00 to compute06 (at most 7 nodes). Times are the median of the
slowest rank in ms, MPI_DOUBLE / MPI_SUM, 16 B to 64 MiB. Every layout was run
in two separate jobs; the jobs agree within 1-11% at 16 and 64 MiB.
"Best library" is the faster of Intel's default and its forced ring
(`I_MPI_ADJUST_ALLREDUCE=8`), which is the fastest of the twelve Intel
algorithms at 1 MiB and above (`results/libalgs_job31517.txt`).

### Correctness

1 to 40 ranks on two nodes, every skip list, every nodes x ranks split, direct
and rotated forms, segment sizes 0, 8, 40 and 8192 bytes: identical to
MPI_Allreduce / MPI_Reduce_scatter, and the byte counters match the closed
forms (`results/check_2x20_job30800.txt`, `results/check_2x20_job31545.txt`,
`results/direct_job31612.txt`).

### Measured network traffic

InfiniBand `port_xmit_data` summed over 6 nodes around 25 calls at 16 MiB,
idle traffic subtracted, against the bytes counted by the benchmark
(`results/ibcount_job31625.txt`):

| Layout | Version | Measured MiB per node and call | Counted | Ratio |
|--------|---------|------:|------:|-----:|
| 6 x 20 | normal numbering | 567 | 561 | 1.01 |
| 6 x 20 | round-robin only | 157 | 155 | 1.01 |
| 6 x 20 | **product skips** | **27.2** | 26.7 | 1.02 |
| 6 x 20 | multi-lane | 27.2 | 26.7 | 1.02 |
| 6 x 17 | round-robin only | 546 | 539 | 1.01 |

Product skips send about 21x less over the network than plain Träff, and the
measured bytes match the counts within 1-2%.

### Time at 64 MiB: ours vs Intel MPI

"Ours" = product skips, direct input/output, 512 KiB segments.

| Layout | Ours | Best Intel | Speedup |
|--------|-----:|-----------:|--------:|
| 4 x 20 | 174 ms | 239 ms | **1.37x** |
| 5 x 20 | 178 ms | 238 ms | **1.34x** |
| 6 x 20 | 176 ms | 244 ms | **1.39x** |
| 7 x 20 | 171 ms | 230 ms | **1.35x** |
| 6 x 17 | 141 ms | 145 ms | 1.03x |
| 7 x 17 | 142 ms | 143 ms | 1.01x |
| 6 x 10 | 119 ms | 130 ms | 1.09x |
| 7 x 10 | 120 ms | 130 ms | 1.09x |
| 6 x 4  | 110 ms | 123 ms | 1.12x |
| 7 x 4  | 109 ms | 124 ms | 1.14x |
| 4 x 1  | 60 ms | 81 ms | 1.35x |
| 5 x 1  | 54 ms | 83 ms | 1.52x |
| 6 x 1  | 72 ms | 83 ms | 1.15x |
| 7 x 1  | 62.8 ms | 83.4 ms | 1.33x |

- **One rank per node** is what the paper tested: the circulant algorithm is
  1.15-1.52x faster than the best library algorithm, as in the paper.
- **Full nodes (20 per node)** is the new case: plain Träff is 3.7x slower
  than the library, ours is **1.34-1.39x faster**.

### Time at 64 MiB: all versions

| Layout | Round-robin only | Product, rotated | Product, direct | Product, direct, 512 KiB seg. | Multi-lane | Best Intel |
|--------|-----:|-----:|-----:|-----:|-----:|-----:|
| 4 x 20 | | 281 | 188 | 174 | | 239 |
| 5 x 20 | 294 | 280 | 191 | 178 | 220 | 238 |
| 6 x 20 | 297 | 287 | 188 | 176 | 219 | 244 |
| 7 x 20 | 298 | 287 | 194 | 171 | 219 | 230 |
| 6 x 17 | 695 | | 166 | 141 | | 145 |
| 6 x 10 | 237 | 166 | 131 | 119 | 182 | 130 |
| 6 x 4  | 114 | 141 | 114 | 110 | 168 | 123 |

On full nodes ours is also 1.23-1.28x faster than the multi-lane
composition.

Sources: `results/s3_summary_5n6n.txt`, `results/s3_5n_job31614.txt`,
`results/s3_5n_job31620.txt`, `results/s3_6n_job31618.txt`,
`results/s3_6n_job31621.txt`, `results/s3_7n_job31613.txt`,
`results/s3_7n_job31707.txt`, `results/s3_7n_shared_job3162[34].txt`,
`results/direct_job31612.txt`. 7 x 20 is from two jobs on seven exclusive
nodes (`s3_7n_job31613`, `s3_7n_job31707`), which also repeated 7 x 17,
7 x 10, 7 x 4 and 7 x 1; the other 7-node rows add two earlier runs that
shared compute06 with another user's single-core job (`place=scatter`), and
all four agree within 7%.

![Results](figures/results.png)

### Where it does not win

| Message size | Faster | By |
|--------------|--------|---:|
| 64 MiB, full nodes | **ours** | 1.34-1.39x |
| 64 MiB, 17 ranks per node | about equal | 1.01-1.03x |
| 16 MiB | about equal | within ~15% |
| around 1 MiB | Intel ring | 1.2-1.6x |
| 4 KiB and below | Intel default | 1.1-3x |

### Cost model

A fitted model T = alpha R + b_inter I + b_intra A + mu M per ranks-per-node
(`scripts/fit.py`, `results/fit_coefficients.csv`) has a median error of
9-14%. The skip lists it picks for small vectors at 5 x 20 (one round fewer
than product) were measured 3-10% slower than product skips, so the round term
of the model is too simple.

## Layout

    src/skips.c     skip sequences: halving, pow2, sqrt, full, product, explicit list
    src/traff.c     reduce-scatter and allreduce for any datatype and commutative op
    src/topo.c      node detection and renumbered communicators (block, round-robin)
    test/check.c    comparison with the MPI library, all sequences and node splits
    bench/bench.c   timing against MPI_Allreduce and a multi-lane composition
    tools/linkcost.c   exchange cost between pairs of ranks, intra- and inter-node
    scripts/internode.py   traffic per round for any layout, model-chosen skips, chart
    scripts/plot.py        timing table and figure from one or more benchmark outputs
    scripts/fit.py         fitted cost model per ranks-per-node, model-chosen skips
    scripts/summary.py     tables over repeated jobs (median of job medians, spread)
    scripts/figures.py     four-panel results figure (figures/results.png, .pdf)
    scripts/job_*.pbs      PBS jobs used on the cluster
    docs/PAPER_SUMMARY.md  notes on the original paper (algorithm, proofs, lower bounds)
    results/, figures/     outputs

## Build and run

    module load intel-2018
    make MPICC=mpiicc

    mpirun -np 12 ./check -v            # prints the sequences and each case
    mpirun -np 160 -machinefile hosts ./bench_allreduce
    mpirun -np 16 ./bench_allreduce -N 4 -S 4096     # 4 emulated nodes on one machine

    python3 scripts/internode.py 8x20 5x20 7x20 --rounds
    python3 scripts/internode.py 8x20 5x20 7x20 --plot figures/internode.png

    python3 scripts/plot.py results/bench_job30804.txt --table
    python3 scripts/summary.py results/s3_5n_job*.txt results/s3_6n_job*.txt
    python3 scripts/figures.py --bench results/s3_6n_job31618.txt results/s3_6n_job31621.txt \
        --ib results/ibcount_job31625.txt --out figures/results.png

On the cluster: `qsub scripts/job_check.pbs` (correctness), `job_linkcost.pbs`,
`job_bench.pbs` and `job_repeat.pbs` (first benchmark and its repeat),
`job_libalgs.pbs` (every forced Intel algorithm), `job_direct.pbs`,
`job_s3_5n.pbs`, `job_s3_6n.pbs`, `job_s3_7n.pbs`, `job_s3_7n_shared.pbs`
(main experiments), `job_ibcount.pbs` (InfiniBand counters).
