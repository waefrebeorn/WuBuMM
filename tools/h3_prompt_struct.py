"""h3_prompt_struct.py — emit MiniMax H3's native structured prompt from a scene record.

Why this exists: H3 is not conditioned on prose. It is conditioned on a three-field record, and the
reference implementation always feeds it that way (WanGP models/minimax_h3/prompt_enhancer.py):

    integrated_multimodal_description: [Shot 1] <chronological audiovisual timeline>
    overall_soundscape: <diegetic sound>
    non_diegetic_music: <score>

Our scenes were plain sentences. Feeding a structured-prompt model unstructured text is a
distribution shift on every take at once, and it shows up as the model falling back on its own
coarse priors -- which is what a posterised, contour-heavy frame looks like.

The conversion is deliberately literal: the scene's own look/event/motion text is kept, only the
envelope (field names, [Shot 1], the cast lock, the sound fields) is added, so an A/B against the
old prompt changes one thing at a time.

usage:
  python tools/h3_prompt_struct.py build/obama/SCENES_LOCAL.json --outdir build/obama/prompts_struct
  python tools/h3_prompt_struct.py build/obama/SCENES_LOCAL.json --only S07 --print
"""
import argparse
import json
import os

CAST = ("The same man in every shot: early thirties, long dark wavy hair, full beard, "
        "a crown of thorns on his head, wearing an open hospital gown. His face and hair are "
        "identical to the reference frame. Shot on 35mm film, shallow depth of field, "
        "natural skin texture with visible pores and fine vellus hair, soft graduated shadows, "
        "specular highlights on the skin, individual strands of hair, photographic realism.")

# Why no negative phrasing: H3 (and diffusion text conditioning generally) is conditioned on what
# you name, not on what you forbid. The earlier cast lock here said "no illustration, no
# posterisation, no cartoon shading" and the takes came back cel-shaded -- naming the unwanted
# style is the most reliable way to summon it. Say what the frame IS instead.

# Diegetic beds per scene kind, so the audio field is not left empty (an empty field is itself a
# distribution shift). The film's own soundtrack replaces this audio at assembly time.
SOUND = {
    "void": "A low room tone with a faint electrical hum, no music.",
    "interior": "Close interior room tone, quiet wood and cloth sounds, distant traffic through glass.",
    "basement": "Damp concrete room tone, a single flashlight click, water dripping slowly.",
    "exterior": "Wide outdoor air, soft wind through leaves, distant birds, no music.",
    "crowd": "A murmur of many voices far off, footsteps on concrete, a door closing.",
}


def sound_for(scene: dict) -> str:
    look = (scene.get("look") or "").lower()
    for key in ("basement", "void", "crowd", "exterior"):
        if key in look:
            return SOUND[key]
    return SOUND["interior"]


def build(scene: dict, duration: float) -> str:
    look = (scene.get("look") or "").strip().rstrip(".")
    event = (scene.get("event") or "").strip().rstrip(".")
    motion = (scene.get("motion") or "").strip()
    # the motion field is already a timeline ("0.0-1.2 ...; 1.2-2.6 ..."), so it becomes the
    # chronological description verbatim rather than being paraphrased
    timeline = f"{look}. {event}."
    if motion:
        beats = "; ".join(b.strip().rstrip(".") for b in motion.split(";") if b.strip())
        timeline += f" Timeline: {beats}."
    return (
        f"integrated_multimodal_description: [Shot 1] {CAST} {timeline}\n"
        f"overall_soundscape: {sound_for(scene)}\n"
        f"non_diegetic_music: none; the finished film carries its own soundtrack.\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--only", default=None, help="single scene id, for a one-take A/B")
    ap.add_argument("--print", dest="do_print", action="store_true")
    a = ap.parse_args()

    data = json.load(open(a.plan, encoding="utf-8"))
    scenes = data["scenes"] if isinstance(data, dict) and "scenes" in data else data
    if a.outdir:
        os.makedirs(a.outdir, exist_ok=True)
    n = 0
    for sc in scenes:
        if a.only and sc["id"] != a.only:
            continue
        dur = float(sc.get("t_out", 5.0)) - float(sc.get("t_in", 0.0))
        text = build(sc, dur)
        if a.do_print:
            print(f"--- {sc['id']} ---")
            print(text)
        if a.outdir:
            path = os.path.join(a.outdir, sc["id"] + ".txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        n += 1
    if a.outdir:
        print(f"wrote {n} structured prompts to {a.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
