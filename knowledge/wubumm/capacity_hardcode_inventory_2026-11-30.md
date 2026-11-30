# Capacity hardcode inventory (project-wide, vendored trees excluded)

Auditor: `tools/audit_capacity_limits.py` (`--tsv` writes a diffable row per hit).
Criteria it guards: all models must load / all media must make / all prompts must load /
all resolutions must load or scale load.

TOTAL: **647** hits in our own code.

| group | count |
|---|---|
| prompt: fixed array | 283 |
| model: tensor dim literal | 257 |
| prompt: MAX_* macro | 72 |
| prompt: len guard | 9 |
| capacity: magic size literal | 5 |
| media: resolution literal | 5 |
| prompt: truncation | 5 |
| media: W/H macro | 4 |
| media: frame ceiling | 4 |
| model: layer count | 2 |
| capacity: magic byte budget | 1 |

## Hot files

- `h3vk2_safetensors_v2.c` -- 43
- `h3_qwen3vl_textenc_gpu.c` -- 25
- `src\wubumm_qwen3vl_textenc.c` -- 21
- `src\wubumm_qwen3vl_4b_textenc.c` -- 21
- `h3vk2_staging_dit.c` -- 18
- `h3_qwen3vl_textenc_fast.c` -- 13
- `src\wubumm_h3_control.h` -- 12
- `tools\compare\c_kokoro_bert_st.c` -- 12
- `tools\h3_fread_pipeline.c` -- 11
- `h3vk2_video_conditioned.c` -- 10
- `src\wubumm_clipproj_textenc.c` -- 9
- `tools\wubumm_plan.c` -- 9

## Ones that produce a WRONG ARTIFACT instead of a failure

- `tools\music3_cfg_test.c:23` -- #define MAX_FRAMES 2600
- `tools\music3_generate.c:28` -- #define MAX_FRAMES 2600  /* ~30 seconds */
- `tools\music3_generate.c:105` -- if (max_frames > MAX_FRAMES) {
- `tools\music3_generate.c:109` -- max_frames, MAX_FRAMES);
- `tools\test_dav_full.c:13` -- if (frames > 0) {
- `tools\test_dav_isolate.c:40` -- if (frames > 0) {
- `tools\test_dav_simple.c:21` -- if (frames > 0) {
- `tools\test_dav_small.c:25` -- if (frames > 0) {
- `h3_qwen3vl_textenc_gpu.c:114` -- if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }
- `h3vk2_safetensors_v2.c:975` -- if (seq_len > 0) {
- `h3vk2_safetensors_v2.c:1045` -- if (seq_len > 0) {
- `h3vk2_staging_dit.c:290` -- if (text_len > 0) {
- `h3vk2_video_conditioned.c:213` -- if (text_len > 0 && text_embeddings) {
- `legacy\h3vk2_safetensors.c:673` -- if (text_len > 0) {
- `src\wubumm_qwen3vl_4b_textenc.c:194` -- if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }
- `src\wubumm_qwen3vl_textenc.c:84` -- if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }
- `tools\e2e_music3.c:166` -- if (audio_len > 0) {
- `h3_qwen3vl_textenc_gpu.c:114` -- if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }
- `h3vk2_safetensors_v2.c:384` -- if (text_len > total_tokens) text_len = total_tokens;
- `h3vk2_safetensors_v2.c:418` -- if (text_len > total_tokens) text_len = total_tokens;
- `src\wubumm_qwen3vl_4b_textenc.c:194` -- if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }
- `src\wubumm_qwen3vl_textenc.c:84` -- if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }
