# ComfyUI - Non functioning LORAs when using ANIMA (fix)

_query: ComfyUI_

This is just a small post so i have a copy of the solution.
ComfyUI users while using ANIMA models may encounter an issue where their installed LORAs will for all intents and purposes, load, function, and execute perfectly, but will have either no effect on the image, or do something entirely different from what they are supposed to.

So after 2 days of debugging: If you want to understand the issue itself, i recommend reading the documentation on the second link, but in essence its a mismatch of transformer block numbers between anima versions.
Many UIs/clients automatically remap the blocks. ComfyUI apparently doesnt.

https://github.com/shin131002/ComfyUI-Anima-Remap is a node pack (supposedly only for nvidia users).
You use it's nodes manually. In particular "Node 1: Anima LoRA Tag Loader (Auto Remap)" how it works is detailed on the github page.

https://github.com/INuBq8/ComfyUI-Anima-LoRA-ControlNet-Patch is an actual patch. It adds no new nodes and you dont need to change anything about your workflows. The only feedback you will see about it's existence will be in your control panel, i.e,:
[INFO] [Anima LoRA/ControlNet Patch] 28-block LoRA on 40-block Anima host: remapped 1040 target keys (480 keys dropped, no destination block) (up).

Its also worth reading the documentation on this second link, because it explains the entire problem and why its happening in the first place.

So thats that.
Both are installed the same way: unzip and copy into your ComfyUI/Custom_Nodes directory
and the only difference i could see is that the nodepack had a much stronger effect (loras seemed stronger), but i think that was due to the fact that it has several more weight adjustment settings.

Thanks to @Johnsmithsomehing for the info and thanks to @Mraclet for his help with finding what the problem was in the first place. Cheers guys. Have fun and be good ( ˘ ³˘)♥
