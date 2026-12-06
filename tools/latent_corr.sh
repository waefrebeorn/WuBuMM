#!/usr/bin/env bash
# tools/latent_corr.sh — spatial coherence of a saved H3 latent, in shell + awk (no Python).
#
# A correctly denoised latent has strongly correlated neighbours. A latent whose adjacent-token
# correlation sits at ~0 is white noise, which is what the DWD head then renders as a tile mosaic.
#
# usage: latent_corr.sh <latent.f32> <channels> <T> <H> <W>
# layout written by wubumm_h3_engine: [channels][T][H][W], float32, little endian.
set -u
f=${1:?latent file}
C=${2:?channels}
T=${3:?T}
H=${4:?H}
W=${5:?W}
SKIP=${SKIP:-4}   # wubumm_h3_engine writes [int32 C][int32 T][int32 H][int32 W] ahead of the floats

od -An -tf4 -v "$f" | awk -v C="$C" -v T="$T" -v H="$H" -v W="$W" -v SKIP="$SKIP" '
{ for (i = 1; i <= NF; i++) v[++n] = $i }
END{
  want = SKIP + C * T * H * W;
  if (n != want) { printf "size mismatch: %d floats, expected %d (header %d)\n", n, want, SKIP; exit 1 }

  # index of (c,t,h,w) in 1-based awk array
  # idx = ((c*T + t)*H + h)*W + w + 1

  # ---- token mean vector m[c] over every (t,h,w) token --------------------------------
  # Raw neighbour distance alone has misled me three times: a latent that collapsed to a single
  # constant vector scores a beautifully low distance while rendering a uniform lattice. Centre
  # first, then also report how much the tokens differ from their mean.
  for (c = 0; c < C; c++) m[c] = 0;
  nt = 0;
  for (c = 0; c < C; c++)
    for (t = 0; t < T; t++)
      for (h = 0; h < H; h++)
        for (w = 0; w < W; w++) {
          m[c] += v[SKIP + ((c*T + t)*H + h)*W + w + 1];
          if (c == 0) nt++;
        }
  for (c = 0; c < C; c++) m[c] /= nt;

  dx = 0; nx = 0; dy = 0; ny = 0; sp = 0; raw = 0;
  for (c = 0; c < C; c++)
    for (t = 0; t < T; t++)
      for (h = 0; h < H; h++)
        for (w = 0; w < W; w++) {
          a = SKIP + ((c*T + t)*H + h)*W + w + 1;
          d = v[a] - m[c];
          sp += d * d; raw += v[a] * v[a];
          if (w + 1 < W) { e = v[a+1] - m[c]; dx += (d-e)*(d-e); nx++; }
          if (h + 1 < H) { e = v[a+W] - m[c]; dy += (d-e)*(d-e); ny++; }
        }

  rx = sqrt(dx/nx); ry = sqrt(dy/ny);
  spread = (raw > 0) ? sqrt(sp/raw) : 0;

  printf "latent %dx%dx%dx%d\n", C, T, H, W;
  printf "  neighbour distance along W: ||a-b||/||a|| = %.4f   (centred; 0 = identical, 1.41 = orthogonal)\n", rx;
  printf "  neighbour distance along H: ||a-b||/||a|| = %.4f\n", ry;
  printf "  pairs: %d along W, %d along H\n", nx, ny;
  printf "  token spread: %.4f   (rms deviation from the mean token / rms token; < 0.10 = COLLAPSED)\n", spread;
  if (spread < 0.10)  verdict = "COLLAPSED (all tokens identical - renders a uniform lattice)";
  else if (rx > 1.0)  verdict = "WHITE (spatially incoherent)";
  else if (rx > 0.75) verdict = "rough";
  else                verdict = "coherent";
  printf "  VERDICT: %s\n", verdict;
}'
