# Secondary cache next to compressed weights: what the precedents say, and what it means here

Prompt: a secondary cache beside compressed memory, unpacking inside the cache in the same address
space, so the cache is a free speed-up. Precedents cited: Wii Virtual Console / Neo Geo, where ~30 MB
of graphics runs losslessly out of a ~10 MB cache on a PowerPC with far less bandwidth.

## What the Wii actually does (verified)

Large Neo Geo games on Wii are run either as Virtual Console titles or with a special FinalBurn Alpha
"VM" build, and BOTH require a conversion step that the guides call **cache converting** (romcnv):
the ROM art is turned into a pre-expanded cache image on SD/USB, and the runtime pages that image
(arcadestrikerblog.wordpress.com/2020/03/02/how-to-run-large-neogeo-games-on-the-wii/). So the runtime
mechanism is a PAGE CACHE OVER A PRE-EXPANDED IMAGE, not decompress-on-read. The claim that it runs
losslessly with no speed loss holds; the mechanism is paging, and the expansion is paid once, offline.

## The published LLM equivalent (verified)

LLM in a flash (Apple, arXiv 2312.11514): weights live in flash, are brought to DRAM on demand, and
two techniques make it fast - "windowing", which reuses previously activated neurons, and row-column
bundling, which makes the flash reads large and contiguous. Reported: runs models up to 2x DRAM size
with up to 4x (CPU) and 20x (GPU) speed-up over naive loading.
PowerInfer (arXiv 2312.12456) splits FFN neurons into hot (GPU) and cold (CPU) and reports that a
small hot set absorbs most activations.

## What this corrects in our own analysis

Our LRU experiment measured 0.0% hits for every cache smaller than the 38.5 GB working set
(tools/test_wcache.c). That result is correct FOR A DENSE UNIFORM TOUCH: every weight element needed
exactly once per step, reuse distance exactly 50, so no policy - LRU or Belady - can score above zero.
It is NOT a statement that caching cannot work. It is a statement that caching cannot work IF every
element is needed every step, which is the assumption windowing and hot/cold splitting both break.

## Where the win actually is here, and where it is not

Weight TRANSFER is not our bottleneck: 550 copies cost 1.55 s of a 23.4 s step, and per block the
DMA is ~31 ms against a 465 ms block. So a hot-weight cache that only removes transfer has almost
nothing to remove. The GEMM is 8.63 s of the step and runs at 4.06 of 11.15 TFLOP/s - it is
ISSUE-BOUND, not bandwidth-bound.

Therefore the lever his idea points at is not the cache, it is the SPARSITY THE CACHE RELIES ON.
PowerInfer's speed-up is not "fewer bytes moved", it is "fewer neurons computed": hot neurons on GPU,
cold ones skipped or on CPU. If H3's FFN gate is sparse and skewed across tokens, we can compute only
the rows that matter, which attacks the compute bound directly instead of the transfer bound.

## The measurement that decides it

Dump the fc1 gate activation (post-activation) for a step and compute, per token and per block:
  - the fraction of hidden rows whose activation is non-zero (hard sparsity), or
  - the fraction of |activation| mass carried by the top k rows (soft skew),
  - and how STABLE that top-k set is across tokens within a step and across steps.
Sizing if it holds: the FFN is 220 MB of the 385 MB per block (57%). Caching the top 20% of FFN rows
for all 50 blocks is 2.15 GB and FITS in 8 GB; top 30% is 3.23 GB and still fits. Compare whole-model
INT8 at 19.5 GB and f16 at 39.1 GB, neither of which fits.

Gate before any of it ships: cos >= 0.999 against the reference latent, because skipping rows that
carry real mass is a quality change, not just a speed change.
