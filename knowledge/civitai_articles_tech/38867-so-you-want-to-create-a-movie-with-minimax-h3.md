# So... you want to create a movie with MiniMax H3

_query: MiniMax H3_

If you have rendered video locally, you already know the problem. It fits in one word: consistency.

A single clip is easy. You have no real expectations, you let the model do its job, and with some luck the result looks good. A movie is different. The moment one shot has to follow another, everything you got for free in a single clip becomes something you have to control.

Why a simple dialogue is hard (I2V not possible)Watching a dialogue scene is effortless. Two people talk, the camera switches from person A to person B and back, and you never think about it.

Now try to render it. You don't want the same angle over and over, so you change the camera. Somewhere in the conversation, person A hands person B a prop. You cut to the other angle, and the prop is gone. Or it is back in A's hand. Or it has turned into something else.

In a short exchange you can work around this. Once a dialogue runs longer than about 20 seconds and spans several shots, keeping it consistent gets hard. Image-to-video alone doesn't save you either: if the next shot is another reference-heavy shot with its own characters, props and location, a single start image is not enough to carry everything over.

On my machine a 20 second clip takes around 4.5 hours to render, so "just try again" is not a plan.

[Blooper scene test]

Two things made the biggest difference for me.

Solution 1: Start from where the last shot endedUse the last frame of the previous shot as the first keyframe of the next one. The model starts from the exact state the scene was left in: who stands where, who holds what, how the light falls. It is the cheapest fix and it helps a lot.

Solution 2: Blockouts in BlenderFor shots with several characters, props or a camera move, I use a rough blockout made in Blender. Plain capsules for people, simple boxes for the set, and the camera move I actually want. I render that as a clay preview and give it to MiniMax H3 as a reference, telling it to follow the camera, the positions and the timing, but not the look. The look comes from the character and location sheets.

[Picture 6: capsule blockout next to the final render]

The capsules don't need heads or limbs. The model gets the geometry of the environment, the camera motion, the people and the props from the blockout, and adds the acting from the prompt. One of my shots is a 12 second orbit around five characters, with a door opening and someone walking in and sitting down. With the blockout it came out right on the first render.

I only wanted to write promptsGood movies come from good scenography. Before scenography you need two things: a shot list and the requirements for every shot. And before those, you need a story.

I started with an idea and used Claude to help me write it out. Then Claude started asking questions. A lot of questions, about the lore and the background of my protagonist. My story turned out to have gaps, and it didn't flow. Answering those questions, we ended up with flashbacks and hidden elements that only get revealed later.

My whole intention was to make a movie with just prompting. This is what I ended up being:

1. Development (story and vision)

Book writer

Screenplay writer

Creative producer

Story consultant

2. Pre-production (visual and audio)

Scene director

Storyboard artist

Concept artist

Set designer

Outfit designer

Character designer

Voice casting director

3. Production

Cinematographer

Lighting director (the gaffer)

Actor and voice actor

Set decorator and prop master

4. Post-production

Film editor

VFX artist

Film composer

Re-recording mixer

That is 19 jobs. A studio spreads them over hundreds of people. With AI tools you are a solo studio, and none of the jobs disappear. They just change shape.

What those jobs look like with AIConcept and costume designer: generating character sheets and location references. These are the images every later shot depends on. [Picture 1–4: character sheets] [Picture 5: room reference]

Cinematographer and set designer: building the 3D capsule blockouts that lock camera angles, positions and timing.

Director and actors: writing the scene prompts, with the action, the facial expressions and the camera cues.

Voice designer and actors: recording lines yourself, or creating a voice per character with AI voice synthesis and having the model perform the lines.

Editor, colorist and sound designer: assembling the clips, matching the color between shots, and layering music and foley in an editor.

Discipline equals freedomI am not going to cover how Higgsfield and similar platforms do things. This is about what you can do yourself, with tools that are free and run locally wherever possible.

The idea of this chapter is simple: everything you fix before rendering is something the model no longer has to guess. The stricter your preparation, the more freedom you have in the shot itself.

Character design: Ask Claude, or another strong AI assistant, to help you describe the character. Then turn that into a character sheet: character A wearing outfit X on a blank background, with three or four separate views (face close-up, front, side, back) and sometimes the props. With a good prompt, MiniMax H3 Image can render this at 8MP or 16MP. Before H3 Image I used GPT Image 2 in ChatGPT for these.

Outfit design: This goes together with character design. If anything about the outfit changes, make a new character sheet.

Prop design: The same as a character sheet, but for one prop seen from different angles.

Environment design: Write an exhaustive prompt so the environment is complete. Always use the same camera look, and always the same aspect ratio as your movie. If the movie is 21:9, the image is 21:9.

Voice design: ElevenLabs can create a voice from a description. You only need one high quality sample of 10 to 15 seconds per character for the whole movie, because MiniMax H3 takes the timbre from the sample and performs the lines itself.

Sound effects: MiniMax H3 covers a lot on its own, and some of the sounds it invents are good. You just need to name them in the prompt, for example: hammer clangs, coal crackling in the hearth.

Camera: For simple shots, keywords like [zoom], [static], [orbit] and [following] are enough.

Advanced camera: This is where a prompt runs out. You need a Blender blockout, paired with a well written prompt that supports it.

MiniMax H3MiniMax H3 is currently one of the best open-weight video models, and the reason is that it listens to its references. What it renders from them is astonishing. But it only works if the references exist, which is why pre-production matters and why I listed the steps above.

MiniMax H3 ImageThe newest addition is MiniMax H3 Image. I tested it for both scenes and characters, and the results are just as astonishing. It builds a scene from multiple references. It changes outfits from a reference. It places several people at the correct positions from a blockout, which gives you a start frame that already matches the shot. I have no words for how good this is.

[Image: references + blockout → H3 Image start frame]

BlenderI had never used Blender, and to this day I have no idea how to use it. So I asked Claude to build an animated blockout for me, from the shot description and the durations. It costs some tokens. But when the blockout is right, the errors in positioning, movement and camera work in the MiniMax H3 render drop significantly.

Movie qualityThere are not many 4K upscale options for MiniMax H3, so I stick to a fixed 2016 × 864. That is 21:9, both sides are multiples of 32, and it is mathematically 2K (2.02K). For YouTube this is good enough.

Just like in the real film industry, a shot is never perfect on the first try. To be precise: I have spent three days on eight consistent seconds. On Civitai you see a lot of lower resolution videos, and those are easy. Here we are talking about consistent scenes in 2K.

Seed huntingSeed hunting is how you get there without paying full price for every attempt. It is a two-stage render: a cheap first pass to find a good seed, and a second pass that raises the resolution and the audio quality of exactly that result, without losing what the first pass sampled. I call the first pass development and the second pass production.

Development

Set the seed generator in your workflow to fixed, so you always know which seed made which render.

Render the shot at 0.5MP to 0.8MP, fast, with eight seeds. Increase the seed by one each time.

Work out how long the batch takes and go do something else. Groceries, for example.

Come back and review the results.

Production

When you are happy with one or two of the development renders, turn off the video and audio VAE decodes and the video save for the development pass.

Turn on the production pass. It takes the latent from development and refines it to the full resolution, with better audio.

You only spend the expensive render on a shot you have already seen work.

Tips for development vs. productionRun production only when you are away from the computer for a long time, such as while you sleep or while you are at work. When you are actually sitting at your workstation, do fast seed hunting experiments or post-production.

I get that sometimes you are stuck: to start the next shot, you need the last frame of the previous one, and that one is not finished yet. When that happens, work on a different scene that doesn't depend on it.

Your active time is precious. Work smart, and get more done while you are awake.

Some other hard and time consuming scenesThese 3 scenes looks easy, but MiniMax had a hard time with an arrowless bow. These 3 scenes took me 4 days to chain together. Now the post production becomes much easier.

Some Hard Dialogue with Examples
Prop Designing (Yara)
Creature Design
My book and movie: Echoes of the AbyssWhen I was 11, in 1994, I was already watching anime, and I fell in love with one called 3x3 Eyes. It has two protagonists with eternal life: one is the giver of immortality, the other is cursed with it.

In the years since, up to today in 2026, I have watched many movies and shows about immortality, and I collected elements from Frieren, Deadpool, The Old Guard and of course Ajin: Demi-Human. Echoes of the Abyss started as a small story. With the help of Claude it became a storyline, and sooner or later I had a whole book.

The fun part is that the pace of a book is very different from the pace of a movie. A book has words to describe the world. A movie needs more scenes to put the same thing on display.

Frieren is exceptional storytelling in that sense. It is slow, and yet beautiful. The red thread of the story is actually short, and the directors have the freedom to stretch a single event over a whole episode, figuratively speaking. I don't want my scenes to look like the other AI movies on YouTube, which are fast paced and out of breath trying to tell their story in a short time frame. I want to give the viewer something to think about, with a touch of cliffhanger at the end of every episode. I am also playing a lot with backstories and flashbacks.

When it comes out, I will let you know. With my current work schedule and home situation I can only manage 12 to 18 seconds a day. Sometimes I am stuck on a single scene for three days, and some days I experiment with new techniques and no render gets done at all.

So far I am at about 6 minutes of video, and that covers only scenes 2 and 3. Scene 1 needs elements from scenes 2, 5 and 8, for its flashback and rewind effects, so it has to wait.

Anyway... I hope you liked this post. I am looking forward to updating you guys on my work.

Take care, and never stop rendering (both SFW and NSFW, haha).

DisclaimerMy protagonist looks like a Gelfling, but mine is a Thrennling (new race) and it has 5 fingers instead of 4, he is agile and sometimes a bit clumsy. The other people are not Hobbits, they are Gnomes / Gnomish people, dwarflike with pointy ears and are almost human size.
