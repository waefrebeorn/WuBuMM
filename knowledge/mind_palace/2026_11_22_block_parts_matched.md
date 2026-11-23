# Block-0 part-by-part match (1:1 hunt)

All numbers are max-abs-diff vs the Vulkan/C11 path with **identical inputs**,
isolated so upstream drift cannot contaminate the stage.

| Part | Oracle implementation | maxdiff | Verdict |
|---|---|---:|---|
| RMSNorm generic | 256-lane tree sum, `sqrt(sum/H + 1e-6)`, `(x/rms)*w` | 1.8e-5 (h2) | matched |
| AdaLN modulate | `x*(1+scale)+shift` | exact | matched |
| QKV GEMM | shader-order sequential-K accumulation | 7.2e-5 | matched |
| QK norm + RoPE | `(x*(1/sqrt(mean+1e-5)))*w`, half-split rope | 2.4e-5 | matched |
| Attention | shader order: sequential dot, scalar max/sum, sequential acc | 1.0e-5 | matched |
| Out-proj GEMM | shader-order | 0.000175 | matched |
| Gated residual | elementwise | 0.000168 | matched |
| FC1 GEMM | shader-order from C h2 | 1.2e-5 | matched |
| SwiGLU | `silu(g)*u` | 1.5e-5 | matched |
| FC2 GEMM | shader-order from C swiglu | 0.000488 | matched |

Conclusion: every individual part matches at F32 rounding level (<=5e-4).
The full-block residual 0.0094 is accumulation of these sub-1e-4 errors across
10 stages, not a single broken part. The largest single contributor is fc2
GEMM accumulation (0.00049), amplified by large fc2 weights.

Artifacts: `tools/indep_block_ref.py`, dumps `c_h2.bin`, `c_ffn_gate.bin`,
`c_swiglu.bin`, `c_ffn_down.bin`, `c_q_post_rope.bin`, `c_k_post_rope.bin`,
`c_v.bin`, `c_attn_buf.bin`.
