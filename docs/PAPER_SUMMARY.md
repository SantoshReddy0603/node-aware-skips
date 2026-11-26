# Study notes: Träff, "Optimal, Non-pipelined Reduce-scatter and Allreduce Algorithms"
arXiv:2410.14234 (v4, 13 Feb 2025). Read from the arXiv HTML version, which has no experiments section. The journal version (ACM TOPC 12(4), Art. 10, 2025, DOI 10.1145/3760789) adds experiments: allreduce/reduce-scatter at 32x1 and 36x1 processes vs native MPI, and all-to-all vs native, direct, Bruck and two skip variants.

## 1. Problem
- p processes, each holds a vector of m elements split into p blocks. Reduce-scatter: process r ends with W[r] = sum over all processes i of V_i[r]. Allreduce: everyone ends with the whole summed vector.
- Model: one-ported, but one send and one receive can happen at once (MPI_Sendrecv).
- Lower bounds: at least ceil(log2 p) rounds; each process must send and receive p-1 blocks in reduce-scatter (2(p-1) for allreduce).
- Older options: ring / fully connected (p-1 rounds, bad for small blocks), hypercube/butterfly (log2 p rounds but clean only for power-of-two p), pipelined trees (bandwidth/latency penalties).
- Goal: any p, ceil(log2 p) rounds, p-1 blocks. Operator must be commutative.

## 2. Skip sequence
Start s = p. Repeat: s_next = ceil(s/2), until s = 1. Let q = ceil(log2 p).
| p | skips | jump per round | blocks sent per round |
|---|-------|----------------|-----------------------|
| 5 | 5,3,2,1 | 3,2,1 | 2,1,1 (=4) |
| 6 | 6,3,2,1 | 3,2,1 | 3,1,1 (=5) |
| 8 | 8,4,2,1 | 4,2,1 | 4,2,1 (=7) |
| 22 | 22,11,6,3,2,1 | 11,6,3,2,1 | 11,5,3,1,1 (=21) |
Blocks per round = s_prev - s_next; the sum telescopes to p-1.

## 3. Reduce-scatter (process r)
```
R[i] = V[(r+i) mod p]   for i = 0..p-1      // offset i = "i steps ahead of me"
W = R[0]
s = p
while s > 1:
    s_prev = s;  s = ceil(s/2)
    to   = (r + s) mod p
    from = (r - s) mod p
    send   R[s .. s_prev-1]           to   'to'
    recv   T[0 .. s_prev-s-1]         from 'from'    (simultaneous: MPI_Sendrecv)
    W    += T[0]
    R[i] += T[i]   for i = 1 .. s_prev-s-1
```
Idea: R[i] is a partial sum destined for process (r+i) mod p. It is sent once, when i falls in [s, s_prev). The receiver sees it at offset i - s. Offsets stay contiguous, so no reshuffling. R[0] is never sent.

Worked example p=5, r=0:
- Round 1 (s=3): send V0[3],V0[4] to 3; receive V2[0],V2[1] from 2. W=V0[0]+V2[0]; R[1]=V0[1]+V2[1].
- Round 2 (s=2): send R[2]=V0[2] to 2; receive V3[0] from 3. W += V3[0].
- Round 3 (s=1): send R[1] to 1; receive V4[0]+V1[0] from 4. W = sum of all V_i[0].
Sent 2+1+1 = 4 = p-1 blocks.

## 4. Why it is correct
Invariant: before a round, R[i] (i < s) is a partial sum over a subtree rooted at i; the subtrees are disjoint and together cover all p inputs. Each round hangs the subtree at j in [s_next, s_prev) onto j - s_next. At the end R[0] covers everything. This works whenever every 0 < i < p is a sum of distinct skips (Corollary 2). Halving with round-up satisfies that, but so do other sequences.

## 5. Allgather and allreduce
Allgather = reduce-scatter run backwards, with the skips in reverse order (a stack). For each popped (s_prev, s): send R[0..s_prev-s-1] to r-s, receive R[s..s_prev-1] from r+s. Finally W[(r+i) mod p] = R[i].
Allreduce = reduce-scatter + allgather: 2*ceil(log2 p) rounds, 2(p-1) blocks sent/received, p-1 reductions.
Cost: T = alpha*ceil(log2 p) + (beta+gamma)*(p-1)/p*m for reduce-scatter (alpha latency, beta per element transfer, gamma per element reduction); allreduce adds an allgather of alpha*ceil(log2 p) + beta*(p-1)/p*m.

## 6. Commutativity
The reduction order is set by the skips, not rank order, so a commutative operator is required (MPI_SUM, MAX etc.). Floating-point sums can differ slightly from MPI_Allreduce, so compare with a tolerance. Fully connected skips (p, p-1, ..., 1) can handle non-commutative operators, at p-1 rounds.

## 7. The open question we will test
Paper: it is an "open, experimental question, which sequence of skips may perform best in practice". Sequences named in the paper:
- halving with round-up (the main algorithm), ceil(log2 p) rounds
- Bruck-style powers of two, ceil(log2 p) rounds
- fully connected p, p-1, ..., 1, p-1 rounds
- square-root scheme s_k = p - k*ceil(sqrt p) then halving, about sqrt(p) rounds

## 8. Other remarks
- Same template with concatenation as the operator gives round-optimal all-to-all (no details in the paper).
- Special cases: scatter, gather, reduce.
- Doubling/halving can cause latency contention on clustered systems (cites Träff & Hunold, CLUSTER 2020).
- Companion paper: Träff, Hunold, Funk, Vardas, "Uniform algorithms for reduce-scatter and (most) other collectives for MPI", IEEE CLUSTER 2023.

## References to cite
Träff 2410.14234; Träff et al. CLUSTER 2023; Bruck et al. IEEE TPDS 1997; Rabenseifner & Träff EuroPVM/MPI 2004; Patarasuk & Yuan JPDC 2009; Chan et al. CCPE 2007; Thakur, Rabenseifner, Gropp IJHPCA 2005 (for the baselines).
