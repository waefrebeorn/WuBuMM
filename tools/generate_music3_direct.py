"""
Direct Music3 generation — loads all components manually, runs on GPU,
produces 30 seconds of audio.
"""
import os, sys, time
os.environ.pop('PYTHONPATH', None)

import torch
import torch.nn.functional as F
import numpy as np
from scipy.io import wavfile
from transformers import Qwen2Tokenizer, Qwen3ForCausalLM

# ── Paths ────────────────────────────────────────────────────────────────
MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT_DIR   = r"D:/WuBuMM_build/music_output"
os.makedirs(OUT_DIR, exist_ok=True)

AUDIO_CODE_OFFSET   = 151675
SEMANTIC_VOCAB_SIZE = 16384
AUDIO_END_TOKEN_ID  = 151670
AUDIO_CFG_TOKEN_ID  = 151654
_MAX_AUDIO_FRAMES   = 9000
_AR_CFG_SCALE       = 1.5
_AR_CFG_TOP_K       = 50
_AR_SAMPLING_TOP_K  = 50
_FRAME_RATE         = 25.0

# ── Load tokenizer ──────────────────────────────────────────────────────
print("[1] Loading tokenizer...")
from transformers import Qwen2Tokenizer
tokenizer = Qwen2Tokenizer.from_pretrained(f"{MODEL_DIR}/tokenizer")
print("    OK")

# ── Load LLM ────────────────────────────────────────────────────────────
print("[2] Loading language model...")
t0 = time.time()
llm = Qwen3ForCausalLM.from_pretrained(
    f"{MODEL_DIR}/language_model",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True,
)
llm.eval()
print(f"    Loaded in {time.time()-t0:.1f}s (device: {llm.device})")

lm_head = llm.lm_head
text_embeds_fn = llm.model.embed_tokens

# ── Load RVQ depth decoder ──────────────────────────────────────────────
print("[3] Loading RVQ depth decoder...")
from diffusers import MiniMaxMusic3RVQDepthDecoder
t0 = time.time()
rvq = MiniMaxMusic3RVQDepthDecoder.from_pretrained(
    f"{MODEL_DIR}/rvq_depth_decoder",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True,
)
rvq.eval()
num_codebooks = rvq.config.num_codebooks
audio_vocab   = rvq.config.audio_vocab_size
print(f"    Loaded in {time.time()-t0:.1f}s (codebooks={num_codebooks}, audio_vocab={audio_vocab})")

# ── Load condition encoder ──────────────────────────────────────────────
print("[4] Loading condition encoder...")
from diffusers import MiniMaxMusic3ConditionEncoder
t0 = time.time()
cond_enc = MiniMaxMusic3ConditionEncoder.from_pretrained(
    f"{MODEL_DIR}/condition_encoder",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True,
)
cond_enc.eval()
print(f"    Loaded in {time.time()-t0:.1f}s")

# ── Load flow-matching transformer ──────────────────────────────────────
print("[5] Loading flow-matching transformer...")
from diffusers import MiniMaxMusic3Transformer1DModel
t0 = time.time()
transformer = MiniMaxMusic3Transformer1DModel.from_pretrained(
    f"{MODEL_DIR}/transformer",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True,
)
transformer.eval()
print(f"    Loaded in {time.time()-t0:.1f}s")

# ── Load scheduler ──────────────────────────────────────────────────────
print("[6] Loading scheduler...")
from diffusers import FlowMatchEulerDiscreteScheduler
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
    f"{MODEL_DIR}/scheduler",
)
print("    OK")

# ── Load vocoder ────────────────────────────────────────────────────────
print("[7] Loading vocoder...")
from diffusers import AutoencoderKLMiniMaxMusic3
t0 = time.time()
vocoder = AutoencoderKLMiniMaxMusic3.from_pretrained(
    f"{MODEL_DIR}/vocoder",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True,
)
vocoder.eval()
print(f"    Loaded in {time.time()-t0:.1f}s")

# ── Helper: sample top-k ────────────────────────────────────────────────
def _sample_top_k(logits, generator):
    values = torch.nan_to_num(logits.float(), nan=-1e9, posinf=1e9, neginf=-1e9)
    top_k = min(_AR_SAMPLING_TOP_K, values.shape[-1])
    threshold = torch.topk(values, top_k, dim=-1).values[..., -1, None]
    values = values.masked_fill(values < threshold, -float("inf"))
    probs = torch.nan_to_num(F.softmax(values, dim=-1), nan=0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    sample_device = generator.device if generator is not None else probs.device
    return torch.multinomial(probs.to(sample_device), 1, generator=generator).squeeze(-1).to(probs.device)

# ── Helper: generate depth codes for one frame ──────────────────────────
def _generate_depth_codes(last_hidden, semantic_code, generator):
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

# ── Build prompt ────────────────────────────────────────────────────────
print("\n[8] Building prompt...")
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
The coffee's warm the radio plays
We're living in the best of days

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
            if updated == line:
                break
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

text = (
    f"{IM_START}{CAPTION_START}{_clean_caption(prompt_text)}{CAPTION_END}"
    f"{LYRICS_START}{_normalize_lyrics(lyrics_text)}{LYRICS_END}"
    f"{IM_END}{AUDIO_START}"
)
input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
print(f"    Prompt: {input_ids.shape[1]} tokens")

# Unconditional (CFG)
uncond_ids = input_ids.clone()
uncond_ids[:, 1:-2] = AUDIO_CFG_TOKEN_ID
text_ids = torch.cat((input_ids, uncond_ids), dim=0).to(llm.device)

# ── Autoregressive generation ───────────────────────────────────────────
print(f"\n[9] Autoregressive generation (target: 30s = {int(30 * _FRAME_RATE)} frames)...")
device = llm.device

text_embeds = text_embeds_fn(text_ids)
output = llm.model(inputs_embeds=text_embeds, use_cache=True)
past_key_values = output.past_key_values
last_hidden = output.last_hidden_state[:, -1]

vocab_mask = torch.ones(llm.config.vocab_size, dtype=torch.bool, device=device)
vocab_mask[AUDIO_CODE_OFFSET:AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE] = False
vocab_mask[AUDIO_END_TOKEN_ID] = False

max_frames = min(int(30 * _FRAME_RATE), _MAX_AUDIO_FRAMES)
generator = torch.Generator(device=device).manual_seed(42)

frame_hiddens = []
t0 = time.time()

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
        print(f"    Early stop at frame {frame_index} (END token)")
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

    if frame_index % 100 == 0:
        elapsed = time.time() - t0
        print(f"    Frame {frame_index}/{max_frames} ({elapsed:.1f}s, {elapsed/(frame_index+1):.2f}s/frame)")

total_ar_time = time.time() - t0
print(f"    Generated {len(frame_hiddens)} frames in {total_ar_time:.1f}s")

if not frame_hiddens:
    print("ERROR: No frames generated!")
    sys.exit(1)

frame_hiddens = torch.stack(frame_hiddens, dim=1).float()
print(f"    Frame hiddens: shape={list(frame_hiddens.shape)}")

# ── Condition encoding ──────────────────────────────────────────────────
print("\n[10] Condition encoding...")
frame_hiddens_dev = frame_hiddens.to(cond_enc.device)
t0 = time.time()
condition = cond_enc(frame_hiddens_dev)
condition = condition.to(transformer.dtype)
print(f"    Condition: shape={list(condition.shape)} in {time.time()-t0:.1f}s")

# ── Flow matching denoising (chunked) ───────────────────────────────────
print(f"\n[11] Flow matching denoising...")
num_channels = transformer.config.in_channels
_CHUNK_FRAMES = 200
_CHUNK_HOP    = 100
total_frames  = frame_hiddens.shape[1]

chunk_starts = (
    [0] if total_frames <= _CHUNK_FRAMES
    else list(range(0, total_frames - _CHUNK_HOP, _CHUNK_HOP))
)
print(f"    Chunks: {len(chunk_starts)}")

_OVERLAP_LATENT_LENGTH = 172
_CROP_LEFT_LATENT      = 86
_CROP_RIGHT_LATENT     = 344 - 86
hop_length = 512

latent_chunks = []
previous_latent    = None
previous_condition = None

noise_gen = torch.Generator(device=device).manual_seed(42)

for k, chunk_start in enumerate(chunk_starts):
    chunk_end = min(chunk_start + _CHUNK_FRAMES, total_frames)
    chunk_hidden = frame_hiddens_dev[:, chunk_start:chunk_end]

    # Condition for this chunk
    chunk_cond = cond_enc(chunk_hidden).to(transformer.dtype)
    overlap = 0
    if previous_condition is not None:
        overlap = min(previous_condition.shape[1], chunk_cond.shape[1])
        chunk_cond[:, :overlap] = previous_condition[:, :overlap]

    # Initialize latents with noise
    latents = torch.randn(
        (1, num_channels, chunk_cond.shape[1]),
        generator=noise_gen, device=device, dtype=chunk_cond.dtype,
    )

    # Blend overlap
    if overlap > 0 and previous_latent is not None:
        noise_prompt = latents[..., :overlap].clone()
        for i, t in enumerate(scheduler.timesteps):
            time_value = t.to(latents.dtype)
            latents[..., :overlap] = (
                (1.0 - (1.0 - 1e-6) * time_value) * noise_prompt +
                (time_value * previous_latent[..., :overlap])
            )
            timestep = t.expand(latents.shape[0]).to(latents.dtype)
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
            latents = scheduler.step(velocity, t, latents, return_dict=False)[0]
    else:
        for i, t in enumerate(scheduler.timesteps):
            timestep = t.expand(latents.shape[0]).to(latents.dtype)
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
            latents = scheduler.step(velocity, t, latents, return_dict=False)[0]

    # Update previous
    if overlap > 0 and previous_latent is not None:
        latents[..., :overlap] = previous_latent[..., :overlap]

    overlap_start = max(0, latents.shape[-1] - 2 * _OVERLAP_LATENT_LENGTH)
    overlap_end   = max(overlap_start, latents.shape[-1] - _OVERLAP_LATENT_LENGTH)
    previous_latent    = latents[..., overlap_start:overlap_end]
    previous_condition = chunk_cond[:, overlap_start:overlap_end]

    latent_chunks.append(latents.cpu())
    print(f"    Chunk {k+1}/{len(chunk_starts)} done ({chunk_start}-{chunk_end} frames)")

print(f"    Denoising complete")

# ── Vocoder decode ──────────────────────────────────────────────────────
print("\n[12] Vocoder decode...")
waveform_chunks = []
for chunk_index, latents in enumerate(latent_chunks):
    latents = latents.to(vocoder.device)
    with torch.no_grad():
        waveform = vocoder(latents).float()
    left  = 0 if chunk_index == 0 else _CROP_LEFT_LATENT * hop_length
    right = 0 if chunk_index == len(latent_chunks) - 1 else _CROP_RIGHT_LATENT * hop_length
    waveform_chunks.append(waveform[..., left:waveform.shape[-1] - right])
    print(f"    Decoded chunk {chunk_index+1}/{len(latent_chunks)} ({waveform.shape[-1]} samples)")

audios = torch.cat(waveform_chunks, dim=-1).clamp(-1.0, 1.0)
print(f"    Total: {audios.shape[-1]} samples ({audios.shape[-1]/44100:.1f}s)")

# ── Save WAV ────────────────────────────────────────────────────────────
print(f"\n[13] Saving WAV...")
audio_np = audios[0].cpu().numpy()
out_path = f"{OUT_DIR}/music3_30s.wav"
wavfile.write(out_path, 44100, audio_np.astype(np.float32))
print(f"    Saved: {out_path}")
print(f"    Duration: {len(audio_np)/44100:.1f}s")
print(f"    Max amplitude: {np.abs(audio_np).max():.4f}")
print(f"\n=== MUSIC GENERATION COMPLETE ===")
