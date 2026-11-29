# Beauty of rain [MiniMax H3]

_query: MiniMax H3_

Beauty of rain [MiniMax H3]https://civitai.com/models/1747192/beauty-of-rain

Trigger Word: b3@ut1f0ll_r@in
Model: MiniMax H3
The inference graph is contained within the video examples
diffusion-pipe was used for training

A few words about MiniMax H3As soon as minimax came out, the internet went crazy. For the first time, an open model with native support for video references has appeared. Before that, it was only in seedance. Discussions on which is better than fl2va or ref2va did not subside on the forums, as it suddenly turned out that these weights are interchangeable. An incredible amount of accelerating Lora appeared instantly. Major players such as NVIDIA have entered the race. Amid all this madness, I decided to let go of the situation and wait a bit. I used to be the first to figure out the technology and post some kind of lora as quickly as possible, but my colleagues from the civitai RED category were always ahead of me. In general, such a rapid development of AI and specifically video generation makes you think. But for some reason, it seems to me that sooner or later technology will run into a blank wall and progress will stagnate, as happened with smartphones. But when exactly this will happen, no one knows. But it's incredibly interesting to watch.

The training process  My first attempt to train lora on minimax h3 was a dataset with oiia cat. Then I was teaching without an adapter and I had problems with audio and video synchronization. The cats were spinning, but the sound had a life of its own. I tried to train with different parameters, but the result did not suit me and I decided not to publish lora. After some time, adapters for training appeared and I repeated my experiment with the beauty of rain dataset. The video descriptions had to be converted to the minimax h3 format, as it turned out to be very sensitive to the industrial format. And to my surprise, I got amazing results the first time.

Training configsdataset

resolutions = [512]
enable_ar_bucket = true
min_ar = 0.5
max_ar = 2.0
num_ar_buckets = 9

frame_buckets = [1, 17, 34, 68, 102, 136]

num_repeats = 8

[[directory]]
path = '/home/beauty_of_rain_dataset_24fps/videos'
resolutions = [512]train

output_dir = '/home/rain_h3_ref2va'
dataset = '/home/dataset.toml'

epochs = 70
micro_batch_size_per_gpu = 1
image_micro_batch_size_per_gpu = 8
pipeline_stages = 1
gradient_accumulation_steps = 1
gradient_clipping = 1
warmup_steps = 10

eval_every_n_epochs = 1
eval_before_first_step = true
eval_micro_batch_size_per_gpu = 1
eval_gradient_accumulation_steps = 1

save_every_n_epochs = 1
checkpoint_every_n_minutes = 60
activation_checkpointing = 'unsloth'
partition_method = 'parameters'
save_dtype = 'bfloat16'
caching_batch_size = 1
steps_per_print = 1
video_clip_mode = 'single_beginning'
blocks_to_swap = 48
compile = true

[model]
type = 'minimax_h3'
diffusion_model = '/home/ComfyUI/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors'
vae = '/home/ComfyUI/models/vae/minimax_h3_video_vae_fp16.safetensors'
audio_vae = '/home/ComfyUI/models/vae/minimax_h3_audio_vae_fp32.safetensors'
text_encoders = [
    {path = '/home/ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors', type = 'minimax'}
]
dtype = 'bfloat16'
timestep_sample_method = 'uniform'
shift = 8
image_shift = 1
# Ref2VA training adapter (v3) preserves distillation — use either cfg or adapter, NOT both.
merge_adapters = ['/home/training_adapters/minimax_h3_ref2va_training_adapter_v3.safetensors']

[adapter]
type = 'lora'
rank = 32
dtype = 'bfloat16'

[optimizer]
type = 'adamw_optimi'
lr = 5e-5
betas = [0.9, 0.99]
weight_decay = 0.01
eps = 1e-8
