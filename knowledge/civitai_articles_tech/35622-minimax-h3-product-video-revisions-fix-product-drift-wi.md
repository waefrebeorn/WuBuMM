# MiniMax H3 Product Video Revisions: Fix Product Drift Without Starting Over

_query: MiniMax H3_

MiniMax H3 Product Video Revisions: Fix Product Drift Without Starting Over
For ecommerce and client work, a visually impressive first generation is not the finish line. The useful question is whether you can correct a drifted label, changed product shape or unstable final frame without losing the part of the clip that already works.

This guide is a practical MiniMax H3 revision checklist for product videos. It focuses on the most expensive problems in commercial iteration: the product changes between shots, a feature becomes unclear, or the final hero frame is not usable.

Diagnose the failure before rewriting the whole prompt
Do not add more adjectives to every line. First classify the failure.

Product silhouette or proportions: Give the product image a dedicated geometry-control role.Label, logo or packaging layout: Name the exact layout and prohibit changes.Material or finish: Keep it in the product lock; simplify the style line.Drift after a cut: Reduce shots and repeat the lock at the affected cut.Unusable final frame: Reserve the last 1.5–2 seconds for a stable composition.
The goal is not to make the prompt longer. It is to make the model's responsibilities less ambiguous.

Revision rule 1: one reference, one job
For a product ad, give the product its own reference role. Do not ask a lifestyle image, fashion image and product packshot to all control the same object.

&lt;Subject 1&gt; is the product from Image 1. Preserve its exact silhouette, material finish, colorway, label layout, logo placement and visible hardware in every shot.  &lt;Subject 2&gt; is the environment and lighting direction from Image 2. It controls the setting only. It must not alter &lt;Subject 1&gt;.  &lt;Video 1&gt;, if supplied, controls camera pace only. It must not replace, resize or redesign &lt;Subject 1&gt;.

This structure is especially important in fashion, skincare, footwear, bags and consumer electronics, where a small shape change can make the item unusable for approval.

Revision rule 2: repeat the lock at the risky shot
If the product is correct in the opening shot but drifts after the cut, do not only add a global product-lock line. Put the constraint beside the exact beat that fails.

[0–4 seconds] Establish the approved product from Image 1 in a static hero shot.  [4–8 seconds] Cut to a macro detail. Keep the same product silhouette, label layout and material finish from Image 1. Show only [one feature].  [8–12 seconds] Return to a three-quarter view. The product is identical to Image 1; do not add a second product, new hardware or new text.

Local constraints are easier to audit because every transition has a commercial rule attached to it.

Revision rule 3: cut the shot budget before adding style
A short product clip does not need a montage. For a 10–15 second commercial, start with three or four beats:

Product heroOne visible feature or material detailOne lifestyle or use momentFinal approved frame
If the product starts mutating, remove a beat first. A simple clip with an accurate, usable product is more valuable than a fast sequence with five inconsistent versions of it.

Revision rule 4: separate product truth from visual atmosphere
Use two lists when the art direction is strong:

PRODUCT LOCK: Exact black anodized finish, rounded rectangular body, single silver dial, front label position and proportions from Image 1.  VISUAL DIRECTION: Cool studio lighting, slow lateral camera movement, restrained reflections and a clean premium background.

The first list defines what the product is. The second defines how it is photographed. Combining both into one broad sentence gives the model room to reinterpret the object as part of the style.

Revision rule 5: turn the final frame into an approval checkpoint
The final frame should do three jobs:

show the approved product clearlybe stable enough for a client to reviewleave space for editorial copy added outside the generation, if needed
Use a direct instruction:

[12–15 seconds] Settle into the approved final product composition. Hold for the final two seconds. Keep the product fully readable. Do not generate new text, a new logo or a new product variation.

For actual product claims, price, legal copy and final brand text, use the approved post-production workflow. Do not depend on generated microcopy staying accurate.

A compact revision prompt
Use this when the first generation is close but the product drifts:

Keep the successful camera rhythm and overall lighting from the prior version. Correct only the product continuity.  Image 1 controls the exact product: silhouette, dimensions, colorway, material finish, label layout, logo placement and visible hardware. The product must remain identical across every shot.  [Shot 1] Product hero. One slow camera move. [Shot 2] One feature detail. Re-state the Image 1 product lock. [Shot 3] Final three-quarter hero frame. Hold for two seconds.  AVOID: product deformation, a second product, altered packaging, changed hardware, invented copy, blurred final frame and extra cuts.

Keep the part that worked. Change only the reference ownership, the risky beat and the end-frame rule.

Client review before the next render
Ask the client to approve these before producing variants:

Which product photo is the source of truth?Which detail must be visible in the final cut?Which claims and words are approved for post-production?Which aspect ratio is the real deliverable?Is the final frame a packshot, a lifestyle frame or an end card?
This moves feedback from “make it feel more premium” to decisions that can be tested in a generation.

Start from a product-video brief
For the full client brief template, including approval rules and deliverable fields:

Read the MiniMax H3 Product Video Brief Template →

For prompt examples and a prompt workspace:

Open the MiniMax H3 prompt workspace →

MiniMax3.org is an independent project and is not affiliated with or endorsed by MiniMax.
