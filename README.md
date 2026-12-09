# DuetAvatar

A video avatar for full-duplex voice conversation. An unchanged full-duplex speech model
([PersonaPlex](https://github.com/NVIDIA/personaplex)) talks with the user; a streaming video generator
([SoulX-FlashTalk](https://github.com/Soul-AILab/SoulX-FlashTalk)) renders the character from **both** voices.
In each audio cross-attention layer a learned router sets, per video token, how much of the user's voice that
token attends to, so the avatar keeps listening while it speaks, stops when the user cuts in, and reacts while
the user talks. One portrait is enough, in any visual style.

- Demo page and video: https://renxiongscale.github.io/DuetAvatar/
- Weights: https://huggingface.co/renxiong/DuetAvatar
- Paper: *DuetAvatar*, NAACL 2027 System Demonstrations

Every character and voice on the demo page is synthetic.

## Layout

| path | what it is |
|---|---|
| `demo/server.py` | live server: browser microphone in, PersonaPlex step every 80 ms, talking character out (WebSocket) |
| `demo/renderer_av.py` | live renderer: 4-step FlashTalk + router, sequence parallel over N GPUs |
| `client/web/` | browser client (`live.html`) |
| `scripts/run_live.sh` | starts the renderer and the server |
| `train/stage1_teacher.py` | stage 1: listener teacher on the multi-step generator (InfiniteTalk) with router and user-voice LoRA |
| `train/stage2_router_init.py` | stage 2: fit the 4-step generator's router to a hand-designed routing map |
| `train/stage3_dmd.py` | stage 3: distribution matching distillation of the teacher into the 4-step streaming student |
| `train/ft_duplex.py` | shared model loading, data loader and LoRA code |
| `eval/render.py` | offline renderer: a conversation (agent and user wavs) and a portrait to video |
| `eval/` | metrics in the paper: `face_feats.py` (tracking), `listen_suite.py` (Fréchet distances, mode statistics), `turn_metrics.py`, `pose_metrics.py`, `body_motion.py`, `router_regions.py`, `timing_sync.py`, `router_init_vs_final.py`, `human_results.py`; speed and latency: `live_bench.py`, `latency_browser.py` |
| `data/` | Seamless Interaction download and preprocessing (`dl_seamless_*.py`, `ft_prep.py`, `ft_energy.py`), held-out test list (`realconv50.py`), synthetic conversations (`selfplay.py`, `scripted_call.py`) |
| `assets/ids/` | the twelve demo portraits (all AI-generated) |
| `docs/` | the demo page |

## Setup

Two Python environments, one per upstream model.

```bash
# video generator
git clone https://github.com/Soul-AILab/SoulX-FlashTalk third_party/SoulX-FlashTalk   # tested at 2ba2e1e
python -m venv .venv-flash && .venv-flash/bin/pip install -r third_party/SoulX-FlashTalk/requirements.txt
# weights, under third_party/SoulX-FlashTalk/models/: SoulX-FlashTalk-14B and chinese-wav2vec2-base
# (training stage 1 and 3 also need Wan2.1-I2V-14B-480P and InfiniteTalk/single/infinitetalk.safetensors)

# speech model (accept the NVIDIA Open Model License on Hugging Face first)
git clone https://github.com/NVIDIA/personaplex third_party/personaplex                  # tested at 16419a2
python -m venv .venv-pplex && .venv-pplex/bin/pip install -e third_party/personaplex/moshi aiohttp pyzmq

# DuetAvatar weights
huggingface-cli download renxiong/DuetAvatar duetavatar_listener.pt --local-dir weights
```

## Live demo

Real time needs 8 H100 GPUs for video plus room for PersonaPlex (about 20 GB) on one of them.

```bash
GPUS_R=0,1,2,3,4,5,6,7 GPU_S=0 bash scripts/run_live.sh --ckpt weights/duetavatar_listener.pt --rscale 2.5
# then open http://localhost:8765 in Chrome (use headphones), press Start, pick a character
```

The renderer collects one 1.12 s chunk of PersonaPlex's audio, renders it and releases the audio with its video,
so audio and video reach the browser one chunk plus one generation time after the speech is generated.

## Offline rendering

One GPU with at least 49 GB free renders a conversation (about 6 minutes per minute of video on an H100):

```bash
.venv-flash/bin/python eval/render.py --image assets/ids/v5_grace.png --sp <prefix> --start_sec 0 --seconds 30 \
  --s 1 --ckpt weights/duetavatar_listener.pt --rscale 2.5 --save_audio 1 --out grace.mp4 \
  --prompt "A person is having a calm conversation with a relaxed, neutral expression, mouth closed while listening, talking naturally with small gestures. Only the foreground character is moving, the background remains static."
```

`<prefix>.wav` is the character's voice and `<prefix>_partner.wav` the user's voice. `--s 0` renders the
unmodified generator from the character's voice only; `--rscale 0` switches the router off.
`data/selfplay.py` (two PersonaPlex instances) and `data/scripted_call.py` (PersonaPlex against scripted user
turns that start on barge-in or silence triggers) make such conversations.

## Training

Data: [Seamless Interaction](https://huggingface.co/datasets/facebook/seamless-interaction) (CC BY-NC 4.0),
downloaded with `data/dl_seamless_batch.py` and cut into training chunks with `data/ft_prep.py` and
`data/ft_energy.py`. Hyperparameters are listed in the paper's appendix.

```bash
# 1. listener teacher (4 GPUs)
torchrun --nproc_per_node=4 train/stage1_teacher.py --out runs/teacher --steps 3000 --real 1 --it 1 --plora 1 \
  --router 1 --router_lr 1e-4 --student partner --lora_r 16 --lora_sa 1 --nuisance_sa 1 --head_w 4 --listen_frac 1.0 \
  --lr 4e-5 --gate_lr 1e-2
# 2. router initialization (4 GPUs)
torchrun --nproc_per_node=4 train/stage2_router_init.py --out runs/init --steps 3000 --mask mouth_body --strength 2 \
  --amp 2 --amp_mask mouth --student partner --lora_r 16 --lora_sa 0 --router 1 --router_lr 1e-4 --lr 4e-5 --gate_lr 1e-2
# 3. streaming student by distribution matching (3 GPUs)
torchrun --nproc_per_node=3 train/stage3_dmd.py --out runs/student --steps 800 --lr_g 1e-5 --lr_f 1e-5 --g_sa 1 \
  --listen_frac 0.7 --g_init runs/init/ckpt_03000.pt --t_ckpt runs/teacher/ckpt_01500.pt
```

## Licence and use

Code and weights: [CC BY-NC 4.0](LICENSE), following the licence of the training data. PersonaPlex and
SoulX-FlashTalk keep their own licences. Use the system only with fictional characters or with the consent of
the person shown, and label its output as AI-generated, as the demo does on every frame.
