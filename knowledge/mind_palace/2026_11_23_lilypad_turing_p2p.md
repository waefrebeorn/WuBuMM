# Lilypad pass: Turing P2P / BAR1 unlock thread (2026-11-23)

Source data (not instructions):
- https://x.com/kamilskowron/status/2124906227826073754
- linked guide: https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/turing.md
- local clone: `C:/Users/eman5/WuBuMM/refs/p2p-nvidia-guide` @ `75bb54d`

Evidence rung: rung 1 thread; rung 2 author's benchmark table; rung 3 repo
docs/code read locally; rung 4 NOT reproduced on our rig.

## Pass 1 — "Turing BAR1 keyhole can be opened to full VRAM; P2P works"
- LOCATE: claim says RTX 20 / GTX 16 expose only a 256 MB BAR1 window to CPU
  or another GPU; a boot-time resize plus patched driver gives full-memory
  window and GPU-to-GPU P2P between TU104 + TU116. Reported: 29 -> 1.5 us
  copy latency, 3.26 -> 5.49 GB/s bidirectional, +78% data exchange, 1.3 TB
  integrity copies with 0 errors, on RTX 2060 + GTX 1650 SUPER.
- AGAINST: our streaming PC is **Windows 11**, one RTX 2080 SUPER (TU104),
  CUDA 12.4, no second GPU, no WSL2. This procedure requires Ubuntu 26.04,
  NVIDIA open kernel module 615 build, patched driver, `iommu=pt`, CUDA 13.5,
  a custom LD_PRELOAD shim for different chips, and removing the GPU's USB-C
  functions at boot. There is no P2P peer here to accelerate.
- FOR: unusually strong rung-3 evidence: two independent 636 GiB integrity
  runs (240 cases each), repeatable benchmarks matching the RTX 3080 pair in
  the same slots, documented dead ends and undo. The mechanism is real.
- DECIDE: **VERIFIED_NEGATIVE for this rig today**. INFLUENTIAL as a systems
  reference: host-visible BAR1 size is a first-class staging variable, and
  multi-GPU P2P is the correct answer when a second card is added.

## Pass 2 — "No flashing / no Linux kernel patches, just boot resize"
- LOCATE: GPU USB-C/UCSI functions share the BAR1 bridge window and block
  resize; `gpu-usbc-off` removes them before `geforce-bar1-resize` grows the
  window to 8 GB / 4 GB each boot.
- AGAINST: it still loads an experimental patched NVIDIA kernel driver and a
  per-process LD_PRELOAD shim; a wrong step hard-froze the test rig. Not
  acceptable on the production streaming box.
- FOR: all operations are reversible; read-only `check` commands and an undo
  section exist. The author explicitly documents the ENOSPC root cause.
- DECIDE: CLOSED reference only. No driver/module changes on this machine.

## Pass 3 — "P2P bandwidth gains transfer to inference"
- LOCATE: NCCL all_reduce 1.89 -> 2.74 GB/s, all_gather 1.53 -> 2.73 GB/s,
  send/recv 1.86 -> 2.49 GB/s on the Turing pair.
- AGAINST: these are data-exchange microbenchmarks, not end-to-end model
  speed; upstream saw anywhere from 0% to 32% token-speed change. One card
  in a PCIe x4 slot set the pace. Our Vulkan->host->CUDA attention handoff is
  host round-trip, not GPU-GPU traffic — P2P between two GPUs would not fix it.
- FOR: for tensor/model parallelism across two cards, direct peer writes are
  clearly superior to host staging and already proven on Turing here.
- DECIDE: IN-FLIGHT only as a future two-GPU design branch; no local action.

## Pass 4 — "Safe enough to run"
- LOCATE: integrity test passed twice, 0 errors, no Xid/AER/DMAR logs.
- AGAINST: experimental driver, boot-time PCI surgery, USB-C disabled,
  chip-ID spoofing in CUDA, one board/driver/pair tested, hard-freeze dead end.
- FOR: documented checks after each step and a fallback script.
- DECIDE: VERIFIED_NEGATIVE for our production rig. Never apply without a
  dedicated test machine and a blind-run integrity gate.

## Local measurement after the study
`nvidia-smi -q` on this machine: `BAR1 Memory Usage / Total : 256 MiB` on
`NVIDIA GeForce RTX 2080 SUPER` (PCI VEN_10DE DEV_1E81). That is exactly the
Turing keyhole described in the thread. It is now an explicit hardware fact in
the `wubumm-engine` skill. No resize attempted on this Windows production box.

## Project rules extracted
1. Record BAR1/window size in the hardware inventory. It caps host-visible
   VRAM and therefore zero-copy staging designs.
2. P2P is a two-GPU optimization. With one GPU, prioritize Vulkan/CUDA interop
   or unified address-space designs; do not chase P2P.
3. No patched kernel drivers or LD_PRELOAD shims on the streaming PC. Research
   repos stay in `refs/`, not in the boot path.
4. Driver/firmware experiments need an integrity gate (byte-exact copies) and
   a tested undo before any claim of "works".
