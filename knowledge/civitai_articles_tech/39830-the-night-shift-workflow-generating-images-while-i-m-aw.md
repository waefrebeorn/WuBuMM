# The Night Shift Workflow: Generating Images While I'm Away

_query: workflow_

My GPU used to sleep when I did. Now it works the night shift, and I wake up to a finished series instead of a blinking cursor.For months my ComfyUI sessions followed the same sad schedule.

I'd get home, load the character, and start writing prompts at nine. One image, check it, tweak it, queue the next. By eleven I was tired, the series was half done, and I went to bed. The PC went to sleep with me.

So the expensive part of my setup, an RTX 3060 that can render all night, spent most of every 24 hours doing nothing. And the cheap part, my evenings, was the bottleneck for everything.

The fix was almost embarrassing. I stopped generating during the evening. I started planning in the evening and let the card generate while I slept.

Nine of the twelve looks from one queue, one character. I wrote the list after dinner, pressed Queue once before bed, and this was waiting for me in the morning.

Your evening is the expensive partDo the math on a normal night. If every image takes you two minutes of thinking, typing and checking, plus the render, twelve images cost you most of an evening. And most of that time you're not deciding anything. You're waiting for a progress bar so you can type the next line.

The GPU doesn't need you to wait with it. It needs instructions. If you hand it all the instructions at once, it can work through them while you do literally anything else, sleep included.

That's the whole idea of the night shift: you do the thinking, the machine does the hours.

Write the shift before you leaveA night shift only works if the list is complete before you walk away. Nobody's there at 3 a.m. to fix a vague line.

I split every list into three parts:

Prefix: who she is. The trigger and anything true in every frame. For this series, just naomiruivawoman,

The shots: one line per image, each about one thing. Here, one outfit and one place per line.

Suffix: the look of the whole series, identical in every frame: editorial fashion photography, natural skin texture.

How the list for this series is built: the prefix and suffix are written once, the middle changes one line at a time.

Because the prefix and suffix never change, the series holds together: same woman, same photographic look, twelve different moments of her life. And writing line twelve takes as long as writing line one.

Run one test shot before bed. Always.This is the rule I learned the hard way, and it cost me a full night.

I once copied a list out of a PDF. The long prompts had hard line breaks in the middle, and I didn't notice. The list read every broken half as its own shot. Only a few lines still started with the trigger, so the rest came out as other women, an empty street, and one perfectly sharp photo of a stone wall. I woke up to a folder of very expensive nonsense.

Now, before I leave, I render only the first line. One image, two minutes. I check the face, the clothes, the framing. If it's right, I release the rest of the list and go to bed. If something's wrong, I fix the list once, and every later frame inherits the fix.

Two minutes of checking protects eight hours of rendering.

Make the morning easyThe night shift is only worth it if the morning is fast. Three small habits make the difference:

Name the files by the series. In ComfyUI's Save Image node, set a filename prefix like naomi_wardrobe_. In the morning you know exactly what the folder is.

Keep the list in the same order as the files. Image 4 is line 4. When one frame misses, you know which line to fix without guessing.

Choose from the series, not the frame. Look at all of them small, side by side, before you open any one. You're picking a set.

The real morning check for this series: 13 files from 12 lines. One wardrobe miss, and one hidden line break that turned "close-up" into a shot of its own. Two lines to rerun, not the whole night.

Yes, the line-break trap got me again on this very series. Line 9 had a break before "close-up", so file 10 is a macro of her skin that nobody asked for, and every file after it moved one number down. Because the list and the files were in the same order, I found it in ten seconds.

Then rerun only the lines that missed. If the PC restarted halfway, you don't start over: you pick up from the shot where it stopped.

How I run my night shiftsDoing all of this by hand still meant pressing Queue for every line. So I built the night shift into my own Krea 2 workflow.

I paste the whole list into one box. The prefix and suffix have their own fields, so I write them once. Lines that start with # are skipped, so I can leave notes like # evening looks inside the list. I can tell it to render only the first shot as a test, and if a run stops halfway, I tell it to skip the shots that are already done and continue from there.

To be straight about the limits: it won't write the list for you, and it won't pick your best frame. Krea 2 can still miss a hand, misread a pose or open a jacket you wanted closed, so you still review every image in the morning. It needs ComfyUI and an NVIDIA card with 12 GB of VRAM (mine is a 3060), and your PC has to stay on. It removes the part where you sit and babysit the queue.

From the studio · Batch Prompt List for Krea 2 is the workflow behind my night shifts. Paste a list, set your prefix and suffix once, test one shot, queue the whole series and walk away. Comes with a ready Krea 2 Turbo setup, a start-here guide, and Mila as a free demo character. $6.99, one-time. No subscription, runs on your own PC. Get the workflow →

Plan at night, choose in the morningThe best change wasn't the images. It was my evenings. I spend twenty minutes writing a list, two minutes checking a test shot, and the rest of the night is mine. In the morning, with coffee, I choose.

Your GPU is already in your room. Give it a shift.

If your PC worked all night for you, what series would you queue first? Tell me below. I read every comment.

Get the next free character first: follow ARCHIPROMPT on Gumroad. All my tools are at archprompts.gumroad.com.
