"""A/B bench: current turbo stack vs Euler+BongTangent@12 (RES4LYF).
Usage: python bong_bench.py   (server must be up)
"""
import json, os, sys, time
sys.path.insert(0, "D:/engines/ComfyUI")
import urllib.request

HOST = "http://127.0.0.1:8188"
PROMPT = ("Shot 1 (0-5s): A calm lake at dawn, slow camera push across still water, "
          "morning mist rising. overall_soundscape: gentle water lapping.")

# Build base graph via the existing runner machinery
os.environ.setdefault("H3_STEPS", "4")
import importlib
spec = importlib.util.spec_from_file_location("runner", "D:/engines/ComfyUI/wubu_h3_run.py")
runner = importlib.util.module_from_spec(spec)
# prevent main() execution; we only need build_api_graph/finalize pieces
runner.__name__ = "runner"
spec.loader.exec_module(runner)

def submit(graph):
    req = urllib.request.Request(HOST + "/prompt",
        data=json.dumps({"prompt": graph}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)["prompt_id"]

def wait(pid):
    t0 = time.time()
    while True:
        with urllib.request.urlopen(f"{HOST}/history/{pid}") as r:
            h = json.load(r)
        if pid in h:
            return time.time() - t0, h[pid].get("status", {})
        time.sleep(4)

base = runner.build_api_graph(PROMPT, 5.0, 20260822, 0.2, 4)
for nid, e in base.items():
    if e["class_type"] == "SaveVideo":
        e["inputs"]["filename_prefix"] = "bong_base"
runner.splice_h3_cache(base)
dt, st = wait(submit(base))
print(f"[baseline turbo-4] {dt:.1f}s status={st.get('status_str')}")

# Bong variant: swap scheduler node to RES4LYF beta sampler chain.
bong = runner.build_api_graph(PROMPT, 5.0, 20260822, 0.2, 12)
# find sampler + sigmas nodes feeding SamplerCustomAdvanced
sca = next(nid for nid, e in bong.items() if e["class_type"] == "SamplerCustomAdvanced")
sampler_src = bong[sca]["inputs"]["sampler"]
sigmas_src = bong[sca]["inputs"]["sigmas"]
model_src = bong[sca]["inputs"]["model"]
# add ClownsharKSampler_Beta: model + latent_image -> LATENT
latent_src = bong[sca]["inputs"]["latent_image"]
bong["clown_sampler"] = {
    "class_type": "ClownsharKSampler_Beta",
    "inputs": {"model": model_src, "latent_image": latent_src,
               "sampler_name": "linear/euler", "scheduler": "bong_tangent",
               "steps": 12, "steps_to_run": -1, "denoise": 1.0, "cfg": 1.0,
               "seed": 20260822, "eta": 1.0, "sampler_mode": "standard",
               "bongmath": True},
    "_meta": {"title": "BongTangent12"},
}
bong[sca]["inputs"]["latent_image"] = ["clown_sampler", 0]
# neutralize old noise/sampler/sigmas links by pointing them to dummy outputs of the
# clown node? SamplerCustomAdvanced requires all inputs; keep them but their results
# are unused after we bypass... simplest: leave them connected (they still execute).
for nid, e in bong.items():
    if e["class_type"] == "SaveVideo":
        e["inputs"]["filename_prefix"] = "bong_test"
runner.splice_h3_cache(bong)
dt2, st2 = wait(submit(bong))
print(f"[bong tangent-12] {dt2:.1f}s status={st2.get('status_str')}")
