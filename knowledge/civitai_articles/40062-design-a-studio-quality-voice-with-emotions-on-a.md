# Design a Studio Quality Voice with Emotions on a 🥔

Introduction:If you don't already know me, my passion is building workflows. I spend countless hours trying to find the best ways to accomplish generation, upscaling, detailing, and more. If you have uploaded a workflow on this site, odds are I've looked at it. When a custom node pack comes out, I study the example workflows. Then I try to build the best possible workflows I can, in the hope that people will not only be able to generate the highest quality images out there, but also learn from my process, just as I have learned from the workflows created by those before me.

(me waiting 20 minutes after a generation)

Girl speaks: "That's right.. harder" as if she is a dead corpse 🙄

"oh baby, you are so amazing" as if she is placing a dinner order 🥱

"why is there a cat in the room with me?" 🤔

I wanted to control HOW my characters speak. Not just the words. A line that starts sad and turns angry halfway through. A voice I designed myself, saying whatever I script, with the feeling changing during the conversation.

So I started installing TTS packs.

Three different IndexTTS packs. All three crashed on the current transformers 😠

Fish Speech. Could not load its own FFmpeg DLLs 😡

Fixed it. Bland. Very bland 🥱

Then one pack quietly downgraded protobuf, and tensorflow, onnx and a handful of other packs went down with it 🤬😡😠

Forget this (PG response). I'm building it so it installs clean and runs on what ComfyUI already has.

So I got to work...What it does
Basically everything you'll ever need voice wise. create a voice, edit an existing one, make an emotional script, make any voice sound like another, and best of all, it runs on a potato🥔 , so almost anyone can use it. Read all about it below:

Cancel your ElevenLabs subscription

LC Voice Studio is really several workflows in one. You do one step, save it, then move on to the next.

Voice Design + Shape 🎙️🦜

Maya1 designs a voice from the words it was trained on: sex, age, accent, pitch, timbre, tone, intensity, pacing. Anything else makes it babble, so those are dropdowns, with 8 tested presets on top.

Maya1 by Maya Research (Apache-2.0) https://huggingface.co/maya-research/maya1

The scripts are not the final dialogue. They move through feelings on purpose (&lt;laugh&gt;, &lt;sigh&gt;, &lt;whisper&gt;, etc.), because every clone of that voice inherits the range of this one take. A flat take = a flat voice forever.

check listens to each take with Whisper and tries the next seed when Maya reads the description out loud instead of the script (yes, it does that).

Load Voice: You can load an existing audio track, trim it to 15-20 seconds, then use LC Voice Shaper 🦜 to change and use that.

LC Voice Shaper 🦜 moves pitch and voice size separately, so deeper sounds like a bigger person, not a slowed down tape. Tremble and breathiness are what make a voice old.

Save it with a name and it lands in models/voices, ready to cast.

Emotion Editor 🎨

Drag a dot on a pad (valence: how pleasant, arousal: how much energy) and click named emotions to blend them.

💾 save emotion keeps the feeling by name as a tiny file. No audio. Each emotion works for every speaker. Script 🗣️

Write an entire multi-character script out with emotional responses in one shot

One LC Load Voice per speaker, chained on one wire. The name on the node is the name in the script.

IndexTTS-2 reads the script. Every line gets its own voice and emotion mix, and the feeling can switch mid-line:

[Alice|sad] I'm fine. [angry:0.9] I said I'm fine![Bob|bitter,rate:slow] Sure you are. [pause:600ms] Sure.

Edit one line and only that line renders again.

A mistake in the script (a missing name, [happy 1.5] instead of [happy:1.5]) stops with an error that tells you exactly what to fix.

Post Processing 🎛️

This one is huge. It takes the dialogue from a machine sound and gives it depth and clarity: noise clean up, a room (or a phone, radio, megaphone), loudness leveling for video or broadcast, and a 3-band EQ.

Voice Clone 🔁

You want emotions? You want them to sound like them? I got you 👍🏼

One-shot voice copy: the words, timing and feeling of one recording, in another voice. Act a line yourself, then give it a designed voice.

Audio🔉 from Video 🎞️

Pulls a voice out of a video: the soundtrack gets split into speech, sound effects and music, you crop the lines you want on a waveform, clean it, and save it as a voice.

💡 A clean speech stem clones much better than dialogue with music under it.

audio_only on LC Load Video reads the soundtrack and just the middle frame, so a 26 s clip takes 2 GB of RAM in place of 24 GB.

So that's fixed. What's next?

Making it easy to load and work: TTS packs and your ComfyUI 😠Every TTS model drags its own wish list in with it, and they all want different versions of the same things:

transformers: each model is written against a different version. Upgrade for one, break the other.

librosa: pulls in numba, which pins numpy.

faster-whisper: brings ctranslate2 and onnxruntime (and onnxruntime-gpu fighting with it).

omegaconf, diffusers, accelerate, soundfile, torchaudio, protobuf, etc.

Two of the nicest audio libraries out there (Praat and pedalboard) are GPL. My packs are MIT. That doesn't mix.

One pip install and something else in your setup stops loading 🙏

If this sounds familiar, it's the same fight I had getting sound effects (MMAudio) into video on a 6 GB card:

read about it here: A Video With Sound on a 6 GB Card in Minutes, not Hours? Pass the Popcorn 🍿

How we got around it (Claude assisted)My standing rule: nothing gets installed that can change what's already in your ComfyUI.

Copy only what runs, from the original repos

IndexTTS-2, Maya1's decoder (SNAC), ChatterBox VC (the voice changer), the speech / sfx / music splitter and RIFE live inside the pack, inference code only, with their licenses and the exact revision they came from.

Credit to Shmuel Ronen's TTS-Audio-Suite. It was the base I started testing on, and the IndexTTS-2 and ChatterBox code came from it:

https://github.com/diodiogod/TTS-Audio-Suite

Maya1 got its own loader. No remote code, no Maya1 node pack, no snac package. Same seed = the exact same audio as the original.

IndexTTS-2 comes out bit-identical to the original at 16 kHz.

Audio Separate's Hybrid Demucs (Meta) moved in too. It used to need torchaudio, and torchaudio has to match your exact torch and CUDA build. Install the wrong one and pip happily swaps your torch to make it fit. Ask anyone whose ComfyUI suddenly stopped seeing their GPU after a node install 🙃 Same stems as before, down to the last sample.

Replace the heavy stuff with what's already there

librosa got ported to plain numpy / scipy. Same results (the time stretch differs by an amount nobody can hear).

Whisper runs on transformers, which ComfyUI already has, instead of faster-whisper.

Reading, writing and resampling audio: PyAV, scipy and the standard library. No soundfile, no torchaudio.

omegaconf, diffusers and onnx in the voice changer became a few small stand-ins with the same parameter names, so the original checkpoint loads as is.

Voice Shaper got rebuilt on the WORLD vocoder (MIT) instead of the GPL libraries.

The two added files

pyworld: the WORLD vocoder behind Voice Shaper. Small, MIT, and it doesn't care what torch you have.

imageio-ffmpeg: an ffmpeg for the video nodes when you don't have one on PATH (most portable installs don't). If you already have ffmpeg, yours gets used first.

Both install with the pack. Neither touches torch.

The tests:

All 48 nodes load with librosa, numba, soundfile, torchaudio, faster-whisper, ctranslate2, diffusers, accelerate, etc. blocked, and IndexTTS-2 still speaks a script with a mid-line emotion switch.

The models download on first use, and a copy you already have (from TTS-Audio-Suite, for example) gets reused instead of downloaded again.

What it takes 💻Not everyone has a 5090, so I ran the whole thing on my laptop: RTX 5060 Laptop, 8 GB VRAM, 64 GB RAM. Every step, one after the other, the way you would use it.

8 GB works. Maya1 is the tight one at 7.7 GB of the 8.

6 GB: Voice Design probably won't fit. Everything after it should.

16 GB of RAM covers it.

On a small card the voice models make room for each other, so you don't have to unload anything between steps.

(Same steps on my 5090: Voice Design 62 s, Dialogue 8 s. The laptop holds up just fine.)

Limitations:IndexTTS-2 is about an 8 GB download the first time.

English scripts only for now (numbers, dates, etc. get read out the English way).

🗑️ in, 🗑️ out: the voice clip sets the range. About 30 seconds of one person with some life in it. A short flat clip gives a flat speaker.

Voice Clone: past 3 passes it starts to smear, and it takes one target voice.

IndexTTS-2 is under bilibili's model license. Commercial use is fine, just don't use it to train other commercial AI models.

SummaryDesign a voice, give it feelings, script a cast, clean it up, clone a performance, or pull a voice out of a video. One workflow, one pack.

Two tiny packages come along with it, and nothing in your setup gets downgraded.

Runs on an 8 GB card.

The take you design the voice from decides everything after it. Spend your time there.

Get my nodes HEREGet the workflow HERE

Please comment and let me know what you think.

Instagram: https://www.instagram.com/synth.studio.models/

Ko-fi ☕: https://ko-fi.com/lonecatone

This represents many hours of work. If you enjoy it, please 👍like, 💬 comment, and feel free to ⚡tip

"True Nothing is. Permitted Everything is"- Yoda Auditore, Assassin's Wars

Article assistance by Claude
