"""Benchmark: baseline LoRA vs lightx2v v1.0, same seed/prompt/steps."""
import importlib.util, sys, time

spec = importlib.util.spec_from_file_location("run", "D:/engines/ComfyUI/wubu_h3_run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module.__self__ if False else None
# load module without running main
import types
src = open("D:/engines/ComfyUI/wubu_h3_run.py").read()
src = src.replace('sys.exit(main())', 'pass')
mod = types.ModuleType("h3run")
exec(compile(src, "wubu_h3_run.py", "exec"), mod.__dict__)

CAPTION = ("Shot 1 (0-5s): A calm lake at dawn, slow camera push across still water, "
           "morning mist rising, birds calling softly. "
           "overall_soundscape: gentle water lapping, distant birdsong. "
           "non_diegetic_music: soft ambient piano, warm and contemplative.")

def bench(lora_name: str, tag: str):
    mod.LORA = lora_name
    graph = mod.build_api_graph(CAPTION, 5.0, 20260822, 0.2, 6)
    for nid, e in graph.items():
        if e["class_type"] == "ResolutionSelector":
            e["inputs"] = {"aspect_ratio": "16:9 (Widescreen)", "megapixels": 0.2, "multiple": 32}
        elif e["class_type"] == "CLIPLoaderGGUF":
            e["inputs"]["clip_name"] = mod.TE
            e["inputs"]["type"] = "minimax"
        elif e["class_type"] == "MiniMaxH3TurboLoRA":
            e["inputs"]["lora_name"] = lora_name
            e["inputs"]["strength"] = 1.0
            e["inputs"]["low_vram"] = False
    import urllib.request, json as J, shutil, time as T
    from pathlib import Path
    req = urllib.request.Request(mod.HOST + "/prompt",
        data=J.dumps({"prompt": graph}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            pid = J.load(r)["prompt_id"]
    except urllib.error.HTTPError as exc:
        print(f"[{tag}] /prompt rejected {exc.code}:", exc.read().decode()[:800])
        return None
    print(f"[{tag}] queued {pid}")
    t0 = T.time()
    while True:
        with urllib.request.urlopen(f"{mod.HOST}/history/{pid}") as r:
            hist = J.load(r)
        if pid in hist:
            break
        T.sleep(10)
    wall = T.time() - t0
    outputs = hist[pid]["outputs"]
    status = hist[pid].get("status", {})
    files = []
    for node_out in outputs.values():
        for key, items in node_out.items():
            if isinstance(items, list):
                files.extend(i for i in items if "filename" in i)
    if not files:
        print(f"[{tag}] FAIL wall={wall:.0f}s status={J.dumps(status)[:300]}")
        return None
    from pathlib import Path
    outdir = Path("D:/engines/h3_bench"); outdir.mkdir(parents=True, exist_ok=True)
    for item in files:
        sub = item.get("subfolder", "")
        url = f"{mod.HOST}/view?filename={item['filename']}&subfolder={sub}&type={item.get('type','output')}"
        dest = outdir / f"{tag}_{item['filename']}"
        with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
        print(f"[{tag}] saved {dest}")
    print(f"[{tag}] WALL {wall:.0f}s")
    return wall

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    lora = ("minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors"
            if which == "baseline" else "lightx2v/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors")
    w = bench(lora, which)
    print("RESULT:", which, w)
