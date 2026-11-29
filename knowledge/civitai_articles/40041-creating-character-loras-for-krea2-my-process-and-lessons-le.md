# Creating Character LoRAs for Krea2: My Process and Lessons Learned

A follower recently reached out asking about my process for creating LoRAs. I thought it would make for a nice article, so here we go. I want to start by saying that I am an amateur. I only made my first successful LoRA about a month before writing this after several months of failed attempts. Like most things, the process isn't terribly difficult, but finding the right sequence of events takes time. Also, this article shouldn't be your only resource. There is a ton if info on Civitai, Reddit (r/stablediffusion), and other sites around that should be used together.

The first thing you want to start with is good source images. From my experience, I'd recommend around 40 images: approximately 20 headshots and 20 body shots. You want a good variety of lighting, camera angles, poses, and clothing. I've trained with up to 60, and with as few as 30. The key is variety, giving your LoRA trainer a good framework. 

I actually had an AI generate a list of about 75 prompts that I pick and choose from. This helps me get a consistent variety rather than repeatedly generating the same types of images. I also try to remove images that are too similar to one another. Sometimes I find that plain old headshots are helpful, so I'll use a prompt like "headshot of the subject on a neutral background smiling with teeth". Then I'll vary the expression, so instead of 'smiling with teeth' I'll say 'angry' or 'confused with head turned'. 

I generally create my source images at around 1 MP. One thing to watch out for is recurring items. For example, if your inspiration image has a necklace, and you use that image as the basis for several training images, your LoRA may learn that necklace as part of the character. The same applies to other recurring accessories or clothing. Conversely, if your character has a tattoo, you probably want to make sure it's represented consistently.

Where should you get these images? My primary source is Nano Banana either via Gemini chat or Google Flow. Flow is nice as it allows you to set a character image and it's pretty good about sticking to their likeness. You can even change the character's head and body reference while you're generating training images for better variety. You can also experiment with your local model, and then try using an image edit model like Qwen 2.1 to get different headshot varieties. I've had less luck with Qwen/local options for character consistency I believe mainly because of limited GPU resources.

Once you have your images, you need a program to generate the LoRA. Civitai has a LoRA trainer that I haven't used. I like to keep things local when possible, so I use Fizgig. It's not terribly straightforward, but the developer has some good tutorials and the program is being developed quickly. There are a lot of options in Fizgig, most of which you can safely ignore when starting out. I'd strongly recommend watching the creator's tutorials.

A lot of what you can do depends on your hardware. Fizgig runs fine on my RTX 3080 12GB, but I have to train at 0.5 MP. I tried 0.75 MP and 1 MP, but ran out of VRAM with both. A typical training run with 40 images takes me about 90 minutes. If your hardware isn't up to the task, you can always rent a GPU through RunPod or a similar service.

I use Fizgig for image preparation, captioning, and training. Most of my settings are defaults, with a couple of adjustments. I generate a preview every four epochs until epoch 12, then every three epochs after that. I use the same schedule for saves. I initially kept saves conservative to save disk space. I generally end up selecting either epoch 18 or 21 as my final LoRA, based on comparing the preview images.

You don't necessarily have to wait for training to finish before testing. Once you have a save at epoch 10, you can start experimenting. You can also pause training (it pauses at the end of the current epoch) if you're limited by GPU resources and want to generate a few images. I sometimes find that my test prompt needs adjusting, so I'll pause, update the prompt, and resume training.

Once training is finished, I'll generate a couple of headshots and several body shots in different scenarios. I'll occasionally reuse prompts from other characters to see how the new LoRA responds. Sometimes a character needs a little extra prompting, such as specifying a hairstyle or another physical feature.

I've generally had good results with a single training run, although there have been times when I've retrained with additional images and gotten better results.

One thing I've learned is that character LoRAs can be easily influenced by other LoRAs in your generation. If you're combining several LoRAs and your character suddenly doesn't look right, the problem may not be your character LoRA. Other LoRAs were often trained using different people, and they can hijack your character's likeness surprisingly quickly.

For example, if you're running a style LoRA at 1.0 strength, try backing it down to 0.6 or even 0.4. If that helps but you need more character definition, try increasing your character LoRA to 1.2 or 1.4. Experiment with the strengths before assuming your character LoRA needs to be retrained.

Ultimately, good source images are key. But don't underestimate the learning curve. It took me several attempts over a period of months to figure out that both my hardware and I were capable of making good LoRAs. There are almost too many resources out there, and sometimes it's difficult to separate genuinely experienced advice from well-intentioned beginners who are still figuring things out themselves.

My advice is to start with good images, watch the tutorials, experiment, and don't be afraid to make mistakes. You'll learn a lot more by actually training and testing a few LoRAs than by spending weeks trying to understand every option before you begin.
