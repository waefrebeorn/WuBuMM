import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

# Patch sys.modules to avoid problematic imports
import types

# Create stub modules for problematic imports
for mod_name in ['transformers.masking_utils', 'transformers.modeling_rope_utils']:
    full = f'transformers.{mod_name}'
    if full not in sys.modules:
        m = types.ModuleType(full)
        setattr(m, 'create_causal_mask', lambda *a, **kw: None)
        setattr(m, 'create_masks_for_generate', lambda *a, **kw: None)
        setattr(m, 'dynamic_rope_update', lambda *a, **kw: None)
        setattr(m, 'rope_config_validation', lambda *a, **kw: None)
        sys.modules[full] = m

# Also patch models.minimax_h3 to avoid importing handler/main/text_encoder
minimax_h3_mod = types.ModuleType('models.minimax_h3')
sys.modules['models.minimax_h3'] = minimax_h3_mod

# Now load transformer.py directly
spec = __import__('importlib.util').util.spec_from_file_location(
    'transformer', 'D:/code/Wan2GP/models/minimax_h3/transformer.py')
transformer_mod = __import__('importlib.util').util.module_from_spec(spec)

# Patch relative imports
import importlib
sys.modules['models.minimax_h3.transformer'] = transformer_mod

try:
    spec.loader.exec_module(transformer_mod)
    print("transformer.py loaded OK")
except Exception as e:
    print(f"Error loading transformer.py: {e}")

# Check key classes
if hasattr(transformer_mod, 'DiTBlock'):
    print("DiTBlock OK")
if hasattr(transformer_mod, 'MiniMaxH3Transformer'):
    print("MiniMaxH3Transformer OK")
