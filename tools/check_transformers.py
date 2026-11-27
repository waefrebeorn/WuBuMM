import transformers
print(f"transformers version: {transformers.__version__}")
from transformers import HybridCache
print("HybridCache OK")
try:
    from transformers.masking_utils import create_causal_mask
    print("masking_utils OK")
except Exception as e:
    print(f"masking_utils: {e}")
