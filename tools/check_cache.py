import transformers
print(f"transformers version: {transformers.__version__}")
# Check if HybridCache exists in any submodule
try:
    from transformers.cache_utils import HybridCache
    print("Found in cache_utils")
except:
    pass
try:
    from transformers.generation import HybridCache
    print("Found in generation")
except:
    pass
# List all cache-related items
import transformers.cache_utils as cu
cache_items = [x for x in dir(cu) if 'Cache' in x or 'cache' in x]
print(f"Cache items: {cache_items}")
