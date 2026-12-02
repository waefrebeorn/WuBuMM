# Never run two engine instances at once: the fallbacks are silent

Measured today, by accidentally doing it:

    R2X: staging reserve failed, staying immediate
    H3: H3_VK_F16 alloc failed - staying on the FP32 path

A second `h3vk2_pi_tiled_t82` while the first was still resident (27.2 GB working set, 19.55 GB image) did not
fail loudly - it **silently disabled both optimisations this session built** and continued on the FP32 path with
immediate BAR uploads. Any timing from that run is meaningless, and the latent it produces is not comparable.

**Rule: one engine instance at a time, verified with nvidia-smi and a process check before launching.** Both of
this session's headline numbers were re-checked for exactly these strings and are clean:

    _q_t82.log  (T=82, compute 16.30 s/block)   no fallbacks
    _q_wt.log   (T=7,  compute 0.195 s/block)   no fallbacks

The MSYS symptom is also distinctive and worth recognising: `fork: retry: Resource temporarily unavailable` and
`child_copy: cygheap read copy failed` mean the shell could not fork, not that the engine crashed.

## And the quadratic term found from the two clean points

| M | compute/block | FLOPs/block (linear layers only) | TFLOP/s |
|---|---|---|---|
| 909 | 0.195 s | 0.631 TF | **3.23** |
| 9,309 | 15.983 s | 6.457 TF | **0.40** |

Compute time grew **82x** for a **10.2x** growth in linear-layer work. The extra ~8x is a term that scales roughly
as M^2 and is not in the linear FLOPs: attention. At M=9,309 a full score matrix is 9,309^2 = 86.7M entries =
**347 MB per head at fp32**, against **408 MiB of free VRAM** measured during the run. 56 heads of that cannot be
resident, so either the attention is materialising per head and thrashing, or it is tiled but with a tile schedule
that collapses at this length.

The VKPROF device ledger (H3_VK_TIME=1) names which shader owns the 16 s; that is the next measurement.
