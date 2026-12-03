/* cuda_h3_attn_flash_bn16.cu — the SAME flash-attention kernel as cuda_h3_attn_flash.cu, compiled a
 * second time with a 16-wide K/V block and exported under a different symbol.
 *
 * Why: the BN sweep measured BN=16 at 201.2 ms vs BN=64's 370.3 ms (1.84x, standalone bench) and
 * 608.08 vs 777.72 ms/block end to end - but a 16-wide K/V block re-associates the online-softmax
 * partial sums, so the output is correct yet not byte-identical (cos 1.000000238, maxabs 1.392e-01).
 *
 * Rather than choosing between 22% and exactness, compile BOTH and let the caller ask for the one it
 * wants (H3_ATTN_FAST=1 selects this one). The kernel body is not duplicated anywhere: it is the same
 * source, included with two macros set, so the two variants can never drift apart.
 *
 * H3F_BN is #ifndef-guarded in the parent file, so the define below wins; the exported entry point is
 * renamed by macro before the include, so both objects link cleanly.
 */
#define H3F_BN 16
#define cuda_h3_attn_device_flash cuda_h3_attn_device_flash_bn16
#define h3_attn_flash_kernel h3_attn_flash_kernel_bn16
#include "cuda_h3_attn_flash.cu"
