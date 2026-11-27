import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

import transformers
print(f"transformers: {transformers.__version__}")

from transformers import HybridCache
print("HybridCache OK")

from transformers.masking_utils import create_causal_mask
print("masking_utils OK")

from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
print("Qwen2VLVideoProcessor OK")

# Try importing the Wan2GP pipeline
from models.minimax_h3.pipeline import MiniMaxH3Pipeline
print("MiniMaxH3Pipeline OK")
