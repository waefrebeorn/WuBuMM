"""Generate 30s music + create video from audio, all in one script."""
import os, sys, time, subprocess, wave, struct
os.environ.pop('PYTHONPATH', None)

import torch
import torch.nn.functional as F
import numpy as np
from scipy.io import wavfile

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT_DIR   = r"D:/WuBuMM_build/music_output"
os.makedirs(OUT_DIR, exist_ok=True)
WAV_PATH  = os.path.join(OUT_DIR, "music3_30s.wav")
MP4_PATH  = os.path.join(OUT_DIR, "music3_30s_video.mp4")

AUDIO_CODE_OFFSET   = 151675
SEMANTIC_VOCAB_SIZE = 16384
AUDIO_END_TOKEN_ID  = 151670
AUDIO_CFG_TOKEN_ID  = 151654
_MAX_AUDIO_FRAMES   = 9000
_AR_CFG_SCALE       = 1.5
_AR_CFG_TOP_K       = 50
_AR_SAMPLING_TOP_K  = 50
_FRAME_RATE         = 25.0

def log(msg):
    print(msg, flush=True)

# ── Step 1: Load and generate music ────────────────────────────────────
def generate_music():
    log("[1] Loading tokenizer...")
    from transformers import Qwen2Tokenizer
    tokenizer = Qwen2Tokenizer.from_pretrained(f"{MODEL_DIR}/tokenizer")
    log(f"    OK (vocab={tokenizer.vocab_size})")

    log("[2] Loading LLM (Qwen3ForCausalLM, CPU)...")
    t0 = time.time()
    from transformers import Qwen3ForCausalLM
    llm = Qwen3ForCausalLM.from_pretrained(
        f"{MODEL_DIR}/language_model",
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    llm.eval()
    log(f"    Loaded in {time.time()-t0:.1f}s (device={llm.device})")
    lm_head = llm.lm_head
    text_embeds_fn = llm.model.embed_tokens

    log("[3] Loading RVQ depth decoder...")
    t0 = time.time()
    from diffusers import MiniMaxMusic3RVQDepthDecoder
    rvq = MiniMaxMusic3RVQDepthDecoder.from_pretrained(
        f"{MODEL_DIR}/rvq_depth_decoder",
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    rvq.eval()
    num_codebooks = rvq.config.num_codebooks
    audio_vocab   = rvq.config.audio_vocab_size
    log(f"    Loaded in {time.time()-t0:.1f}s (codebooks={num_codebooks})")

    log("[4] Loading condition encoder...")
    t0 = time.time()
    from diffusers import MiniMaxMusic3ConditionEncoder
    cond_enc = MiniMaxMusic3ConditionEncoder.from_pretrained(
        f"{MODEL_DIR}/condition_encoder",
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    cond_enc.eval()
    log(f"    Loaded in {time.time()-t0:.1f}s")

    log("[5] Loading flow-matching transformer...")
    t0 = time.time()
    from diffusers import MiniMaxMusic3Transformer1DModel
    transformer = MiniMaxMusic3Transformer1DModel.from_pretrained(
        f"{MODEL_DIR}/transformer",
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    transformer.eval()
    log(f"    Loaded in {time.time()-t0:.1f}s")

    log("[6] Loading scheduler...")
    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(f"{MODEL_DIR}/scheduler")
    log("    OK")

    log("[7] Loading vocoder...")
    t0 = time.time()
    from diffusers import AutoencoderKLMiniMaxMusic3
    vocoder = AutoencoderKLMiniMaxMusic3.from_pretrained(
        f"{MODEL_DIR}/vocoder",
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    vocoder.eval()
    log(f"    Loaded in {time.time()-t0:.1f}s")

    # ── Helpers ──────────────────────────────────────────────────────────
    def _sample_top_k(logits, generator):
        values = torch.nan_to_num(logits.float(), nan=-1e9, posinf=1e9, neginf=-1e9)
        top_k = min(_AR_SAMPLING_TOP_K, values.shape[-1])
        threshold = torch.topk(values, top_k, dim=-1).values[..., -1, None]
        values = values.masked_fill(values < threshold, -float("inf"))
        probs = torch.nan_to_num(F.softmax(values, dim=-1), nan=0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sample_device = generator.device if generator is not None else probs.device
        return torch.multinomial(probs.to(sample_device), 1, generator=generator).squeeze(-1).to(probs.device)

    def _generate_depth_codes(last_hidden, semantic_code, generator):
        last_hidden = last_hidden.to(rvq.device)
        semantic_code = semantic_code.to(rvq.device)
        sequence = [rvq.projection(last_hidden).unsqueeze(1)]
        code_embed = text_embeds_fn(semantic_code + AUDIO_CODE_OFFSET)
        sequence.append(rvq.projection(code_embed).unsqueeze(1))
        codes = [semantic_code]
        hidden_parts = []
        for index in range(1, num_codebooks):
            hidden = rvq(torch.cat(sequence, dim=1))[:, -1]
            hidden_parts.append(hidden[:1])
            logits = rvq.audio_heads[index - 1](hidden)
            conditional, unconditional = logits[:1].float(), logits[1:2].float()
            logits = unconditional + (conditional - unconditional) * _AR_CFG_SCALE
            code = _sample_top_k(logits, generator).repeat(2)
            codes.append(code)
            if index < num_codebooks - 1:
                embed = rvq.audio_embeddings(code + (index - 1) * audio_vocab)
                sequence.append(rvq.projection(embed).unsqueeze(1))
        return torch.stack(codes, dim=1), torch.cat(hidden_parts, dim=-1)

    def _clean_caption(caption):
        import re
        _SPECIAL_TAG_RE = re.compile(r"<\|([^|]*)\|>")
        def _rewrite_special_tag(match):
            inner = match.group(1).strip()
            parts = inner.split(None, 1)
            return f"{parts[0]} is {parts[1]}" if len(parts) == 2 else inner
        text = _SPECIAL_TAG_RE.sub(_rewrite_special_tag, caption)
        lines_out = []
        for line in text.splitlines():
            line = re.sub(r"^\s{0,3}#{1,6}\s+", "", line)
            line = re.sub(r"^\s*[*+-]\s+", "", line)
            line = re.sub(r"^\s*\*\s+", "", line)
            while "**" in line:
                updated = re.sub(r"\*\*([^*]+)\*\*", r"\1", line)
                if updated == line: break
                line = updated
            line = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", line)
            lines_out.append(line.rstrip())
        text = "\n".join(lines_out)
        text = re.sub(r"^\s*[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)
        text = text.replace("\u2022 ", "").replace("    ", "")
        return re.sub(r"\n{2,}", "\n", text)

    def _normalize_lyrics(lyrics):
        import re
        _LEADING_TAGS_RE = re.compile(r"^[ \t]*((?:\[[^\]]+\][ \t]*)+)")
        output = []
        for line in lyrics.split("\n"):
            match = _LEADING_TAGS_RE.match(line)
            output.append(match.group(1).strip() if match else line)
        text = "\n".join(output)
        text = text.replace("] ", "]\n").replace(" [", "\n[")
        text = text.replace(" ^ ", "\n")
        text = re.sub(r"\[([^\]]+)\]", lambda m: f"[{m.group(1).lower()}]", text)
        return f"[start]\n{text}"

    # ── Build prompt ────────────────────────────────────────────────────
    log("\n[8] Building prompt...")
    prompt_text = (
        "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate, building gently through each section. "
        "Soft female lead vocals, close and breathy, with stacked harmonies in the chorus. "
        "Fingerpicked guitar and soft piano throughout; brushed drums and upright bass enter in the chorus; "
        "gentle string pad swells in the bridge."
    )
    lyrics_text = """[verse 1]
Morning light filtering through the pine
Every quiet street is yours and mine
The world is waking up to something new
And every morning I wake up to you

[chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right

[verse 2]
Golden rays across the kitchen floor
I keep finding reasons to love you more
The coffee warm the radio plays
We are living in the best of days

[chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right

[bridge]
And when the evening comes down slow
We'll watch the sky put on its show
Every star a wish we made
Every moment won't fade

[chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right

[outro]
Morning light filtering through the pine
Every quiet street is yours and mine"""

    CAPTION_START, CAPTION_END = "<|caption_start|>", "<|caption_end|>"
    LYRICS_START, LYRICS_END   = "<|lyrics_start|>", "<|lyrics_end|>"
    IM_START, IM_END           = "<|im_start|>", "<|im_end|>"
    AUDIO_START                = "<|audio_start|>"

    text = (
        f"{IM_START}{CAPTION_START}{_clean_caption(prompt_text)}{CAPTION_END}"
        f"{LYRICS_START}{_normalize_lyrics(lyrics_text)}{LYRICS_END}"
        f"{IM_END}{AUDIO_START}"
    )
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"].to(llm.device)
    log(f"    Prompt: {input_ids.shape[1]} tokens")

    uncond_ids = input_ids.clone()
    uncond_ids[:, 1:-2] = AUDIO_CFG_TOKEN_ID
    text_ids = torch.cat((input_ids, uncond_ids), dim=0).to(llm.device)

    # ── Autoregressive generation ───────────────────────────────────────
    log(f"\n[9] Autoregressive generation (target 30s = {int(30*_FRAME_RATE)} frames)...")
    device = llm.device

    text_embeds = text_embeds_fn(text_ids)
    output = llm.model(inputs_embeds=text_embeds, use_cache=True)
    past_key_values = output.past_key_values
    last_hidden = output.last_hidden_state[:, -1]

    vocab_mask = torch.ones(llm.config.vocab_size, dtype=torch.bool, device=device)
    vocab_mask[AUDIO_CODE_OFFSET:AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE] = False
    vocab_mask[AUDIO_END_TOKEN_ID] = False

    max_frames = min(int(30 * _FRAME_RATE), _MAX_AUDIO_FRAMES)
    generator = torch.Generator(device=device).manual_seed(7)

    frame_hiddens = []
    t0 = time.time()
    total_start = t0

    for frame_index in range(max_frames + 1):
        logits = lm_head(last_hidden).float()
        logits = logits.masked_fill(vocab_mask, -float("inf"))
        conditional, unconditional = logits[0:1], logits[1:2]
        guided = unconditional + (conditional - unconditional) * _AR_CFG_SCALE
        threshold = torch.topk(conditional, _AR_CFG_TOP_K, dim=-1).values[..., -1, None]
        guided = guided.masked_fill(conditional < threshold, -float("inf"))
        guided = guided.masked_fill(vocab_mask.unsqueeze(0), -float("inf"))
        sampled = _sample_top_k(guided, generator)

        if int(sampled.item()) == AUDIO_END_TOKEN_ID:
            log(f"    Early stop at frame {frame_index} (END token)")
            break

        semantic_code = sampled - AUDIO_CODE_OFFSET
        frame_codes, depth_hidden = _generate_depth_codes(
            last_hidden, semantic_code.repeat(2), generator
        )
        if frame_index > 0:
            frame_hiddens.append(torch.cat((last_hidden[:1], depth_hidden), dim=-1))
            if len(frame_hiddens) >= max_frames:
                break

        feedback = text_embeds_fn(frame_codes.to(device))
        output = llm.model(inputs_embeds=feedback, past_key_values=past_key_values, use_cache=True)
        past_key_values = output.past_key_values
        last_hidden = output.last_hidden_state[:, -1]

        if frame_index % 50 == 0:
            elapsed = time.time() - t0
            log(f"    Frame {frame_index}/{max_frames} ({elapsed:.1f}s, {elapsed/(frame_index+1):.2f}s/frame)")

    total_ar_time = time.time() - t0
    log(f"    Generated {len(frame_hiddens)} frames in {total_ar_time:.1f}s")

    if not frame_hiddens:
        log("ERROR: No frames generated!")
        return False

    frame_hiddens = torch.stack(frame_hiddens, dim=1).float()
    log(f"    Frame hiddens: {list(frame_hiddens.shape)}")

    # ── Condition encoding ──────────────────────────────────────────────
    log("\n[10] Condition encoding...")
    t0 = time.time()
    condition = cond_enc(frame_hiddens)
    condition = condition.to(transformer.dtype)
    log(f"    Condition: {list(condition.shape)} in {time.time()-t0:.1f}s")

    # ── Flow matching denoising ─────────────────────────────────────────
    log(f"\n[11] Flow matching denoising...")
    num_channels = transformer.config.in_channels
    _CHUNK_FRAMES = 200
    _CHUNK_HOP    = 100
    total_frames  = frame_hiddens.shape[1]

    chunk_starts = (
        [0] if total_frames <= _CHUNK_FRAMES
        else list(range(0, total_frames - _CHUNK_HOP, _CHUNK_HOP))
    )
    log(f"    {len(chunk_starts)} chunks")

    _OVERLAP_LATENT_LENGTH = 172
    _CROP_LEFT_LATENT      = 86
    _CROP_RIGHT_LATENT     = 344 - 86
    hop_length = 512

    latent_chunks = []
    previous_latent    = None
    previous_condition = None

    noise_gen = torch.Generator(device=device).manual_seed(7)

    for k, chunk_start in enumerate(chunk_starts):
        chunk_end = min(chunk_start + _CHUNK_FRAMES, total_frames)
        chunk_hidden = frame_hiddens[:, chunk_start:chunk_end]

        chunk_cond = cond_enc(chunk_hidden).to(transformer.dtype)
        overlap = 0
        if previous_condition is not None:
            overlap = min(previous_condition.shape[1], chunk_cond.shape[1])
            chunk_cond[:, :overlap] = previous_condition[:, :overlap]

        latents = torch.randn(
            (1, num_channels, chunk_cond.shape[1]),
            generator=noise_gen, device=device, dtype=chunk_cond.dtype,
        )

        if overlap > 0 and previous_latent is not None:
            noise_prompt = latents[..., :overlap].clone()
            for i, t_val in enumerate(scheduler.timesteps):
                time_value = t_val.to(latents.dtype)
                latents[..., :overlap] = (
                    (1.0 - (1.0 - 1e-6) * time_value) * noise_prompt +
                    (time_value * previous_latent[..., :overlap])
                )
                timestep = t_val.expand(latents.shape[0]).to(latents.dtype)
                transformer.to(device)
                with torch.no_grad():
                    cond_pred = transformer(
                        hidden_states=latents, timestep=timestep,
                        encoder_hidden_states=chunk_cond, return_dict=False,
                    )[0]
                    uncond_pred = transformer(
                        hidden_states=latents, timestep=timestep,
                        encoder_hidden_states=torch.zeros_like(chunk_cond),
                        return_dict=False,
                    )[0]
                velocity = uncond_pred + (cond_pred - uncond_pred) * 3.0
                latents = scheduler.step(velocity, t_val, latents, return_dict=False)[0]
        else:
            for i, t_val in enumerate(scheduler.timesteps):
                timestep = t_val.expand(latents.shape[0]).to(latents.dtype)
                transformer.to(device)
                with torch.no_grad():
                    cond_pred = transformer(
                        hidden_states=latents, timestep=timestep,
                        encoder_hidden_states=chunk_cond, return_dict=False,
                    )[0]
                    uncond_pred = transformer(
                        hidden_states=latents, timestep=timestep,
                        encoder_hidden_states=torch.zeros_like(chunk_cond),
                        return_dict=False,
                    )[0]
                velocity = uncond_pred + (cond_pred - uncond_pred) * 3.0
                latents = scheduler.step(velocity, t_val, latents, return_dict=False)[0]

        if overlap > 0 and previous_latent is not None:
            latents[..., :overlap] = previous_latent[..., :overlap]

        overlap_start = max(0, latents.shape[-1] - 2 * _OVERLAP_LATENT_LENGTH)
        overlap_end   = max(overlap_start, latents.shape[-1] - _OVERLAP_LATENT_LENGTH)
        previous_latent    = latents[..., overlap_start:overlap_end]
        previous_condition = chunk_cond[:, overlap_start:overlap_end]

        latent_chunks.append(latents.cpu())
        log(f"    Chunk {k+1}/{len(chunk_starts)} done")

    log("    Denoising complete")

    # ── Vocoder decode ──────────────────────────────────────────────────
    log("\n[12] Vocoder decode...")
    waveform_chunks = []
    for ci, latents in enumerate(latent_chunks):
        latents = latents.to(vocoder.device)
        with torch.no_grad():
            waveform = vocoder(latents).float()
        left  = 0 if ci == 0 else _CROP_LEFT_LATENT * hop_length
        right = 0 if ci == len(latent_chunks) - 1 else _CROP_RIGHT_LATENT * hop_length
        waveform_chunks.append(waveform[..., left:waveform.shape[-1] - right])
        log(f"    Chunk {ci+1}/{len(latent_chunks)} ({waveform.shape[-1]} samples)")

    audios = torch.cat(waveform_chunks, dim=-1).clamp(-1.0, 1.0)
    log(f"    Total: {audios.shape[-1]} samples ({audios.shape[-1]/44100:.1f}s)")

    # ── Save ────────────────────────────────────────────────────────────
    log("\n[13] Saving WAV...")
    audio_np = audios[0].cpu().numpy()
    wavfile.write(WAV_PATH, 44100, audio_np.astype(np.float32))
    dur = len(audio_np) / 44100
    log(f"    Saved: {WAV_PATH}")
    log(f"    Duration: {dur:.1f}s")
    log(f"    Max amplitude: {np.abs(audio_np).max():.4f}")
    log(f"\n=== MUSIC DONE ({time.time()-total_start:.1f}s total) ===")
    return True


# ── Step 2: Create video from WAV ──────────────────────────────────────
def create_video():
    log("\n[14] Creating video from audio...")
    if not os.path.exists(WAV_PATH):
        log(f"ERROR: WAV file not found at {WAV_PATH}")
        return False

    # Get audio duration
    with wave.open(WAV_PATH, 'rb') as wf:
        n_frames = wf.getnframes()
        sr = wf.getframerate()
        dur_s = n_frames / sr
    log(f"    Audio: {n_frames} samples @ {sr}Hz = {dur_s:.1f}s")

    # Create a static image with visualization
    # Use ffmpeg to create video with audio + static frame
    log("    Generating video with ffmpeg...")

    # Create a simple visual: generate frames using ffmpeg's lavfi
    # We'll create a video with a waveform visualization overlay
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi",
        "-i", f"color=c=0x1a1a2e:s=1280x720:r=30:d={dur_s:.2f}",
        "-i", WAV_PATH,
        "-filter_complex",
        # Draw waveform on the video
        f"[0:a]showwavespic=s=1280x720:colors=white@0.3:scale=50:peak=0.9[mwave];"
        f"[0][mwave]overlay=0:0[vid]",
        "-map", "[vid]",
        "-map", "1:a",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        MP4_PATH,
    ]
    log(f"    Running: {' '.join(cmd[:8])}...")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        log(f"    ffmpeg error: {result.stderr[-500:]}")
        # Fallback: just mux audio with static image
        log("    Falling back to simple mux...")
        cmd2 = [
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", f"color=c=0x1a1a2e:s=1280x720:r=30:d={dur_s:.2f}",
            "-i", WAV_PATH,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            MP4_PATH,
        ]
        result2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=300)
        if result2.returncode != 0:
            log(f"    Fallback also failed: {result2.stderr[-500:]}")
            return False
        log("    Video created (simple mux)")

    if os.path.exists(MP4_PATH):
        sz = os.path.getsize(MP4_PATH)
        log(f"    Video saved: {MP4_PATH} ({sz/1e6:.1f} MB)")
        return True
    else:
        log("    Video file not created!")
        return False


# ── Main ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    total_t0 = time.time()
    music_ok = generate_music()
    if music_ok:
        video_ok = create_video()
        if video_ok:
            log(f"\n=== ALL DONE ({time.time()-total_t0:.1f}s total) ===")
            log(f"Audio:  {WAV_PATH}")
            log(f"Video:  {MP4_PATH}")
        else:
            log("\n=== MUSIC DONE, VIDEO FAILED ===")
    else:
        log("\n=== MUSIC GENERATION FAILED ===")
