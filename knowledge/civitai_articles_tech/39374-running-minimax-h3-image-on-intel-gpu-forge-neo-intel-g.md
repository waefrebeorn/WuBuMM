# Running MiniMax H3 Image on Intel GPU(Forge Neo) - Intel GPU で動かすMiniMax H3 Image（Forge Neo）　

_query: MiniMax H3_

DMではなくこちらに書き込みをお願いいたします。なお、捨てアカウント、または客観的に見て捨てアカウントと疑われる方、得に敬意のかけらもないコメントを投稿することだけを目的としたアカウントへの対応は致しません。
Please post your comment here rather than sending a direct message (DM). Furthermore, I will not respond to burner accounts, accounts that appear to be burner accounts, or accounts created solely for the purpose of posting disrespectful comments.

Intel GPU : The "It Actually Moves!" Series
インテルGPUの『こいつ、動くぞ！』シリーズRunning Z-Image Turbo(Forge Neo) - Intel GPU で動かすZ-Image Turbo（Forge Neo）
Running Krea2 (Forge Neo) - Intel GPU で動かすKrea2（Forge Neo）
Running FLUX.2 Klein(Forge Neo) - Intel GPU で動かすFLUX.2 Klein（Forge Neo）
Running MOSS Image (Forge Neo) - Intel GPU で動かすMOSS Image（Forge Neo）
Running Illustrious (Forge Neo) - Intel GPU で動かすIllustrious（Forge Neo）
Running Krea2 （ComfyUI）- Intel GPUで動かすKrea2 (ComfyUI)
Running MiniMax H3 Image (Forge Neo) - Intel GPU で動かすMiniMax H3 Image（Forge Neo）

※この記事の公開後に、ソフトウェア本体や関連ライブラリの修正パッチ・アップデートが公開される場合があります。実際にインストールする際は、各ソフトウェアの公式情報も確認してください。記事執筆時点と現在の仕様が異なる場合がありますので、ご注意ください。
Note: Patches and updates for the software itself and its related libraries may be released after this article is published. Before installing, please check the official sources for each software package to make sure you have the latest information. Please keep in mind that the instructions and specifications in this article may differ from the current versions.

モデルの説明を見ていて、「CUDA必須」という記述に気づいた方も多いと思います。
はい、Intelには残念ながらCUDAがありません。
NVIDIAユーザーの皆さん、どうか笑ってやってください。
CUDAという文明の利器を持たないIntel Arc環境です。当然、CUDA専用の高速化カーネルも使えません。それでも動きました。動いてしまいました。
これはそんな挑戦者の記事です。
でも速いとは言っていません。
とにかく動いたんです！ 😂
Many of you have probably noticed the words "CUDA required" in the model description.
Well, unfortunately, Intel doesn't come with CUDA. What a shame. 😂
To all you NVIDIA users out there: please, feel free to laugh at us.
This is an Intel Arc setup, a humble environment deprived of the wonders of CUDA. Naturally, we can't use any of the CUDA-specific acceleration kernels either.
And yet... it works.
Somehow, against all odds, it actually works.
This is the story of one such foolhardy adventurer who decided to give it a shot.
Now, I'm not claiming it's fast.
But hey...
IT WORKS! 😂

The English version is at the end.

さーて。
MiniMax H3 Image です。

個人的には、マスオさんがちゃぶ台をひっくり返して「やんのか、このハゲ！」とか暴言を吐くぐらいの暴挙だったんですが、これが動きました（笑）

ComfyUIで動かしたい方は、あちらは対応が速いので、パッチが出ていないか確認することをお勧めします。

また、基本構成は Krea 2 (Forge Neo) と同じです。環境構築については、そちらも参考にしてください。
ややこしかったら、Krea 2の記事とこのページをAIに見せて、【細かく解説！】と呪文を唱えると、いい感じにしてくれるはず・・・ですｗ
その際は、既存環境を汚さないよう、細心の注意を払うこと！ と忘れずに伝えてください。

概要：Intel Arc A770 (16GB) × ForgeNEO で MiniMax-H3-Image を動かすまでWindows 11 環境、Intel Arc A770 (16GB) の隔離環境（D:\stable-diffusion-webui\MiniMax H3 Image_ForgeNeo）上で、ForgeNEO（neo ブランチ）と pruna-P-H3-Image-forge-neo 拡張機能を使用し、MiniMax-H3-Image のモデル読み込みから画像生成まで完走した記録です。

起動と生成完走までの道筋1. 依存パッケージ（gguf）の導入GGUF形式のモデルおよびテキストエンコーダを読み込むために必要な gguf パッケージが、隔離環境の venv に入っていませんでした。

ほかのパッケージのバージョン変更を避けるため、依存関係を自動導入しない --no-deps を指定してインストールしました。

コマンドプロンプトで実行：

"D:\stable-diffusion-webui\MiniMax H3 Image_ForgeNeo\venv\Scripts\python.exe" -m pip install --no-deps gguf2. ForgeNEO拡張機能（pruna-P-H3-Image-forge-neo）の導入起動時にモデル認識エラー（Failed to recognize diffusion model...）が発生。

ForgeNEO本体ではなく、拡張機能側でMiniMax-H3-Imageのネイティブバックエンドを有効化する構成だったため、extensions フォルダへクローンしました。

コマンドプロンプトで実行：

git clone https://github.com/aoleg/pruna-P-H3-Image-forge-neo.git "D:\stable-diffusion-webui\MiniMax H3 Image_ForgeNeo\extensions\pruna-P-H3-Image-forge-neo"起動ログに、次の表示が出ることを確認します。

[MiniMax H3] native backend enabled (torch 2.14.1+xpu, MiniMax-H3)これがネイティブバックエンド有効化の目印です。

3. gguf_vision.py の ParameterGGUF エラーGGUFテキストエンコーダ（Qwen3_VL_32B_MiniMax_H3_Q2.gguf）の読み込み時、forge_h3/native/gguf_vision.py の plain_vision 内で、次のエラーが発生しました。

RuntimeError: Creating a Parameter from an instance of type ParameterGGUF requires that detach() returns an instance of the same type...GGUF由来の ParameterGGUF を torch.nn.Parameter に渡す処理で発生したエラーです。

この部分については、ソースコードを確認して原因箇所を調査しました。エラー発生後、再起動して再度試したところ、最終的にはモデルの読み込みと画像生成に成功しています。

ただし、現時点では、このエラーが発生した原因や、再起動後に解消した理由までは特定できていません。

4. ポート 7863 の競合解消と起動・生成テスト再起動時、ポート 7863 が前回のプロセス（PID 22024）に占有されていました。

そのため、該当プロセスを終了してからForgeNEOを起動します。

コマンドプロンプトで実行：

netstat -ano | findstr :7863
taskkill /PID 22024 /F
webui-user.bat※PIDは環境によって異なります。netstat で確認したPIDを指定してください。

実行環境と生成結果実行デバイス

Intel(R) Arc(TM) A770 Graphics（16GB）

ソフトウェア構成

Windows 11

ForgeNEO (neo ブランチ)

PyTorch 2.14.1+xpu

Comfy-Kitchen 0.2.40

pruna-P-H3-Image-forge-neo

テキストエンコーダと拡散モデルは、システムRAM側でのファイル保持・オフロードを交えながら読み込まれ、最終的に画像生成まで完走しました。

生成条件

解像度：1024×1024

Steps：6

モデル：minimax_h3_image_pruned-UD-Q4_K_XL.gguf

テキストエンコーダ：Qwen3_VL_32B_MiniMax_H3_Q2.gguf

VAE：minimax_h3_image_vae_fp16.safetensors

生成時間

1枚目は約1分44秒（104秒）で完了しました。

2枚目以降は約3分前後（181秒、189秒）となりました。

※プロンプトの内容が異なるため、生成時間の差がプロンプトの複雑さによるものか、ほかの要因によるものかは、現時点では切り分けできていません。

Well then. It's MiniMax H3 Image. Personally, it felt like an outrageous stunt on par with Masuo-san flipping a chabudai table and yelling, "You wanna go, baldy?!"—yet it actually worked (lol). If you want to run it on ComfyUI, updates move fast over there, so I recommend checking if a patch has already been released.
※Masuo-san: A character from Sazae-san, a beloved Japanese family sitcom anime that has been running since 1969 (57 years and counting!). Traditionally broadcast on Sunday evenings, it's something generations of Japanese families have grown up watching together. Masuo is generally a mild-mannered, polite, and easygoing family man. So imagining him flipping over a traditional Japanese low dining table and shouting insults is absolutely outrageous. Think of a gentle sitcom dad suddenly going completely berserk!

Also, the basic setup is the same as Krea 2 (Forge Neo). Please refer to that guide for environment setup as well. If it feels complicated, show both the Krea 2 article and this page to an AI and chant the magic spell, "[Explain in detail!]"—it should walk you through it nicely... probably (lol). When you do, don't forget to tell it: "Be extremely careful not to pollute my existing environment!"

Overview: Getting MiniMax-H3-Image Running on Intel Arc A770 (16GB) × ForgeNEO (neo) This is a log of running MiniMax-H3-Image all the way from model loading to image generation on Windows 11 in an isolated Intel Arc A770 (16GB) environment (D:\stable-diffusion-webui\MiniMax H3 Image_ForgeNeo), using ForgeNEO (neo branch) and the pruna-P-H3-Image-forge-neo extension. Steps from Startup to Successful Generation

Installing the Dependency Package ( gguf) The gguf package, which is required to load GGUF-format models and text encoders, was missing from the isolated venv. To avoid altering the versions of other packages, I installed it with --no-deps so dependencies would not be pulled in automatically. Run in Command Prompt: "D:\stable-diffusion-webui\MiniMax H3 Image_ForgeNeo\venv\Scripts\python.exe" -m pip install --no-deps gguf

Installing the ForgeNEO Extension (pruna-P-H3-Image-forge-neo) A model recognition error (Failed to recognize diffusion model...) occurred on startup. Because the native backend for MiniMax-H3-Image is enabled via an extension rather than ForgeNEO core, I cloned it into the extensions folder. Run in Command Prompt: git clone https://github.com/aoleg/pruna-P-H3-Image-forge-neo.git "D:\stable-diffusion-webui\MiniMax H3 Image_ForgeNeo\extensions\pruna-P-H3-Image-forge-neo" Confirm that the following line appears in the startup log: [MiniMax H3] native backend enabled (torch 2.14.1+xpu, MiniMax-H3) This indicates that the native backend is active.

ParameterGGUF Error in gguf_vision.py When loading the GGUF text encoder (Qwen3_VL_32B_MiniMax_H3_Q2.gguf), the following error occurred inside plain_vision in forge_h3/native/gguf_vision.py: RuntimeError: Creating a Parameter from an instance of type ParameterGGUF requires that detach() returns an instance of the same type... This error occurred when passing a GGUF-derived ParameterGGUF into torch.nn.Parameter. For this part, I checked the source code to investigate the cause. After the error occurred, I restarted and tried again, and ultimately succeeded in loading the model and generating images. However, at this point, the exact cause of the error and why it resolved after restarting have not been identified.

Resolving Port 7863 Conflict, Startup, and Generation Test Upon restarting, port 7863 was still occupied by the previous process (PID 22024). Therefore, terminate that process before launching ForgeNEO. Run in Command Prompt: netstat -ano | findstr :7863 taskkill /PID 22024 /F webui-user.bat *The PID will vary depending on your environment. Specify the PID confirmed via netstat. Execution Environment and Generation Results Execution Device Intel(R) Arc(TM) A770 Graphics (16GB) Software Configuration

Windows 11

ForgeNEO (neo branch)

PyTorch 2.14.1+xpu

Comfy-Kitchen 0.2.40

pruna-P-H3-Image-forge-neo The text encoder and diffusion model were loaded using file-backed storage and offloading in system RAM, successfully completing image generation. Generation Settings

Resolution: 1024×1024

Steps: 6

Model: minimax_h3_image_pruned-UD-Q4_K_XL.gguf

Text Encoder: Qwen3_VL_32B_MiniMax_H3_Q2.gguf

VAE: minimax_h3_image_vae_fp16.safetensors Generation Time The first image completed in about 1 minute 44 seconds (104 seconds). Subsequent images took around 3 minutes (181 seconds, 189 seconds). *Because the prompts differed, it has not yet been isolated whether the difference in generation time was due to prompt complexity or other factors.
