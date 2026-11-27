# FlashGen A/B: H3_LORA=flashgen uses the downloaded 4-step LoRA with base schedule.
import os, sys
os.environ['H3_LORA'] = 'flashgen'
# The runner loads MiniMaxH3TurboSampler which uses [1.0, 0.973, 0.9231, 0.8, 0.0]
# The FlashGen schedule [1.0, 0.7, 0.4, 0.15, 0.0] requires injecting sigmas into
# the custom sampler node (MiniMaxH3TurboSampler currently hard-codes its sigmas).
# Next: modify sampler to accept optional sigmas from env H3_SIGMAS.
print('FlashGen A/B prep complete. H3_LORA=flashgen set.')
