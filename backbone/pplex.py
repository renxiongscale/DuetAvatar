"""PersonaPlex 7B (NVIDIA; Moshi architecture, weights under the NVIDIA Open Model License) as a streaming
backbone: system prompt (voice prompt + text persona, prefilled and pinned), one LMGen.step per 80 ms frame,
and the hidden states of layers 15/19/23 of 32 (depth 0.5/0.625/0.75) copied out by forward hooks into fixed
buffers, so they survive PersonaPlex's CUDA-graph replay. Used by data/pplex_feats.py (teacher-forced) and
demo/server.py (live). Runs in .venv-pplex (PersonaPlex's moshi fork).
"""
import os

import numpy as np
import torch

REPO = "nvidia/personaplex-7b-v1"
LAYER_FRACS = (0.5, 0.625, 0.75)
PERSONA = "You enjoy having a good conversation."


def moshi_text(words, n, sp, pad=3, epad=0):
    """Agent text stream (n,) in Moshi's convention from Seamless transcript utterances."""
    t = np.full(n, pad, np.int64)
    last = 0
    for utt in words:
        for w in utt["words"]:
            if w.get("start") is None:
                continue
            s = max(last, int(w["start"] * 12.5))
            ids = sp.encode(w["word"].strip())
            if s + len(ids) >= n:
                return t
            if s >= 1 and t[s - 1] == pad:
                t[s - 1] = epad
            t[s:s + len(ids)] = ids
            last = s + len(ids)
    return t


class PPlex:
    def __init__(self, batch, voice="NATF2.pt", persona=PERSONA, layers=None):
        import sentencepiece
        from huggingface_hub import hf_hub_download
        from moshi.models import LMGen, loaders
        from moshi.offline import _get_voice_prompt_dir, wrap_with_system_tags
        self.mimi = loaders.get_mimi(hf_hub_download(REPO, loaders.MIMI_NAME), "cuda")
        self.sp = sentencepiece.SentencePieceProcessor(hf_hub_download(REPO, loaders.TEXT_TOKENIZER_NAME))
        self.lm = loaders.get_moshi_lm(hf_hub_download(REPO, loaders.MOSHI_NAME), device="cuda")
        self.lm.eval()
        L = len(self.lm.transformer.layers)
        self.layers = layers or [int(round(f * L)) - 1 for f in LAYER_FRACS]
        D = self.lm.dim
        self.buf = torch.zeros(len(self.layers), batch, D, device="cuda", dtype=torch.bfloat16)
        def hook(j):
            def fn(_m, _i, o):  # must return None: a returned tensor would replace the layer output
                self.buf[j].copy_((o[0] if isinstance(o, tuple) else o)[:, -1])
            return fn
        for j, li in enumerate(self.layers):
            self.lm.transformer.layers[li].register_forward_hook(hook(j))
        self.gen = LMGen(self.lm, audio_silence_frame_cnt=int(0.5 * self.mimi.frame_rate), sample_rate=self.mimi.sample_rate,
                         device="cuda", frame_rate=self.mimi.frame_rate, use_sampling=True, temp=0.8, temp_text=0.7,
                         top_k=250, top_k_text=25, prefill_system_prompt=True, pin_system_prompt=True, max_pinned_frames=512)
        self.mimi.streaming_forever(1)
        self.gen.streaming_forever(batch)
        self.batch, self.vdir, self._wrap = batch, _get_voice_prompt_dir(None, REPO), wrap_with_system_tags
        self.set_prompt(voice, persona)

    def set_prompt(self, voice, persona):
        """Voice prompt (a voices/*.pt name) and text persona; take effect at the next start()."""
        self.gen.load_voice_prompt_embeddings(os.path.join(self.vdir, voice)) if voice.endswith(".pt") else \
            self.gen.load_voice_prompt(os.path.join(self.vdir, voice))
        if self.gen.voice_prompt_embeddings is not None:  # saved for batch 1: same prompt in every row
            e = self.gen.voice_prompt_embeddings
            self.gen.voice_prompt_embeddings = e.expand(e.shape[0], self.batch, *e.shape[2:]).contiguous()
        self.gen.text_prompt_tokens = self.sp.encode(self._wrap(persona))

    def start(self):
        self.mimi.reset_streaming()
        self.gen.reset_streaming()
        self.gen.step_system_prompts(self.mimi)
        self.mimi.reset_streaming()

    @torch.no_grad()
    def step(self, user, agent=None, text=None):
        """user/agent: [B, 8, 1] codes, text [B] or None (sampled). Returns (tokens, hidden [3, B, D])."""
        tk = self.gen.step(input_tokens=user, moshi_tokens=agent, text_token=text)
        return tk, self.buf
