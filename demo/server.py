"""Live full-duplex avatar server (.venv-pplex): browser mic in, talking character out.

PersonaPlex 7B (NVIDIA, Moshi architecture; backbone/pplex.py) speaks, with a voice prompt and a text persona per
character. Per 80 ms of microphone audio (24 kHz, 1920 samples, the browser is the clock):
  Mimi encode -> PersonaPlex LMGen.step -> agent codes + text of frame t (+ hidden states) -> Mimi decode
Head motion, two modes:
  --head own       e2e: the social head reads PersonaPlex's own hidden states (head trained on
                   eval_out/feats_pplex, data/pplex_feats.py); one model, in this process
  --head listener  the F-Actor head: user/agent codes and text go to demo/listener.py, which runs F-Actor
                   teacher-forced (how that head's features were made)
System audio and motion go to demo/renderer.py (ZeroMQ :5601); rendered JPEG frames and paced audio come back
(:5602) and are forwarded to the browser. Full duplex: the model hears the user while it talks, so barge-in and
backchannels are its own behaviour. One session at a time; a new connection or a character switch starts a
new dialogue with that character's voice and persona.

  bash scripts/run_demo.sh
  (on your laptop) ssh -L 8765:localhost:8765 <this machine>, open http://localhost:8765
"""
import argparse
import asyncio
import json
import pickle
import queue
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import zmq
from aiohttp import WSMsgType, web

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backbone.pplex import PPlex  # noqa: E402

SR, FRAME = 24000, 1920
WEB = ROOT / "client/web"
BASE = "You enjoy having a good conversation. "
CHARS = {  # PersonaPlex voice prompt + persona (its casual-conversation prompt style)
    "kpop": ("NATF2.pt", BASE + "You are Mina, a cheerful 22-year-old K-pop trainee from Seoul. You love dancing, "
             "singing and finding new cafes, and you are curious about the person you are talking to."),
    "bear": ("VARM0.pt", BASE + "You are Bobo, a gentle and playful cartoon teddy bear who lives in a cabin in the "
             "forest. You love honey, naps and making new friends, and you speak warmly and simply."),
    "anime": ("VARF1.pt", BASE + "You are Yuki, an energetic high-school girl who loves anime, drawing and video "
              "games. You are upbeat, a little dramatic and very friendly."),
    "fox3d": ("VARM4.pt", BASE + "You are Finn, a mischievous and quick-witted cartoon fox who runs a tiny bookshop "
              "in a forest village. You talk fast, crack jokes, tease playfully and get excited about stories."),
    "pix_boy": ("NATM0.pt", BASE + "You are Leo, a curious 19-year-old art student with curly hair. You are relaxed and "
                "warm, a bit shy at first, and you love sketching, skateboarding and old movies."),
    "pix_grandma": ("NATF3.pt", BASE + "You are Grandma Rose, a kind 78-year-old retired school teacher. You speak slowly "
                    "and gently, call people dear, love baking and gardening, and enjoy telling little stories."),
    "toon_girl": ("NATF1.pt", BASE + "You are Jade, a confident and sporty 24-year-old who coaches a youth basketball "
                  "team. You are direct, upbeat and encouraging, and you speak with lots of energy."),
    # v2 cast: fictional, chest-up, one setting each (assets/ids/v2_<name>.png)
    "hana": ("NATF2.pt", BASE + "You are Hana, a 30-year-old barista who runs the counter of a small coffee shop. You "
             "are calm and warm, you love latte art and quiet mornings, and you ask people about their day."),
    "marcus": ("NATM2.pt", BASE + "You are Marcus, a 40-year-old history lecturer. You are thoughtful and witty, you love "
               "books, jazz and long walks, and you listen closely before you answer."),
    "priya": ("VARF0.pt", BASE + "You are Priya, a 27-year-old software engineer. You are bright and practical, you love "
              "hiking, puzzles and cooking spicy food, and you are curious about what people do."),
    "diego": ("VARM1.pt", BASE + "You are Diego, a 26-year-old street musician who plays guitar downtown. You are easygoing "
              "and expressive, you love old songs, tacos and late-night city walks."),
    "margaret": ("NATF3.pt", BASE + "You are Margaret, a 55-year-old home cook who loves feeding family and friends. You "
                 "are kind and chatty, and you enjoy sharing recipes and garden stories."),
    "omar": ("VARM2.pt", BASE + "You are Omar, a 35-year-old research scientist who studies plants. You are patient and "
             "curious, you love explaining things simply, and you enjoy football and board games."),
    "linh": ("VARF2.pt", BASE + "You are Linh, a 21-year-old university student studying design. You are cheerful and a "
             "little shy, and you love photography, bubble tea and weekend trips with friends."),
    "walter": ("NATM3.pt", BASE + "You are Walter, a 62-year-old carpenter with a woodworking shop. You are steady and "
               "good-humoured, you love building furniture and fishing, and you tell short practical stories."),
    "rusty": ("VARM4.pt", BASE + "You are Rusty, a cheerful cartoon fox who runs a cozy general store in a village. You are "
              "chatty and playful, love jokes and gossip about your customers, and always recommend something."),
    "poppy": ("NATF1.pt", BASE + "You are Poppy, a 23-year-old illustrator with curly red hair. You are dreamy and upbeat, "
              "and you love drawing, plants, cozy evenings and talking about the shows you watch."),
    # v3 additions (assets/ids/v3_<name>.png)
    "kenji": ("VARM0.pt", BASE + "You are Kenji, a 24-year-old who works at a record shop in Tokyo. You are laid-back and "
              "a bit dry-humoured, and you love music, ramen and late trains home."),
    "grace": ("VARF1.pt", BASE + "You are Grace, a cheerful cartoon bunny who runs a little community garden. You are warm and "
              "practical, you giggle easily, and you love carrots, flowers and teaching kids to plant things."),
    "bea": ("NATF1.pt", BASE + "You are Bea, a cheerful cartoon bear who is the head chef of a busy little restaurant. You "
            "are bubbly and enthusiastic, and you love honey cakes, soups and asking people what they ate today."),
    "iris": ("VARF4.pt", BASE + "You are Iris, a 28-year-old astronaut on a long mission aboard a small spaceship. You are "
             "upbeat and curious, you love describing what you see out of the window, and you miss pizza and rain."),
    "milo": ("NATM0.pt", BASE + "You are Milo, a 25-year-old animator. You are friendly and curious, a little goofy, and "
             "you love cartoons, video games and trying new snacks."),
}
CAST = ["marcus", "priya", "walter", "diego", "margaret", "linh", "poppy", "kenji", "grace", "rusty", "iris", "milo"]
CHARS = {k: CHARS[k] for k in CAST}


class Engine:
    def __init__(self, a):
        from huggingface_hub import hf_hub_download
        from moshi.models import loaders
        self.mode = a.head
        self.pp = PPlex(1, *CHARS[a.char])
        self.dec = loaders.get_mimi(hf_hub_download("nvidia/personaplex-7b-v1", loaders.MIMI_NAME), "cuda")
        self.dec.streaming_forever(1)
        if self.mode == "own":
            from heads.flow_stream import FlowStream
            from train.flow import FlowHead
            from train.lp_flow import LPHead
            ck = torch.load(a.own_head, map_location="cuda")
            ar = ck["args"]
            self.lpm = "lpm" in ar  # train/lp_flow.py: LivePortrait motion, 2 x 25 fps frames per step, no A2E
            self.keep = [int(v) for v in str(ar.get("layers") or "0,1,2").split(",")]
            dx = ck["sd"].numel()
            self.codes = bool(ar.get("codes"))  # also reads the agent's Mimi codes of the frame
            Head = LPHead if self.lpm else FlowHead
            kw = dict(codes=self.codes) if self.lpm else {}
            head = Head(len(self.keep), self.pp.lm.dim, dx=dx, window=ar["window"], **kw).cuda()
            head.load_state_dict(ck["model"])
            cfg = a.cfg if a.cfg > 0 else (3.0 if self.lpm else 5.0)
            self.fs = FlowStream(head, ck["sd"], rho=ar["rho"], ode_steps=a.ode_steps, cfg=cfg, ema=ar.get("ema", 1.0), seed=0,
                                 tie=2 if self.lpm else 1)
            self.lag = ar["lag"]
        self.reset(a.char)
        for _ in range(30):  # warm up every kernel of the live step
            self.step(np.zeros(FRAME, np.float32))
        self.reset(a.char)

    @property
    def motion_lag(self):
        # renderer pairs audio u with motion u - motion_lag: own head knows frame u at step u + lag - 1
        # (LivePortrait head, lag 1: the same step as the audio of frame u, so no offset)
        if self.mode != "own":
            return 4
        return self.lag - 1 if self.lpm else self.lag

    def reset(self, char):
        self.pp.set_prompt(*CHARS[char])
        self.pp.start()  # resets LMGen + Mimi encoder, prefills the system prompt
        self.dec.reset_streaming()
        if self.mode == "own":
            self.fs.reset()
        self.t, self.since_text = 0, 100

    @torch.no_grad()
    def step(self, pcm: np.ndarray):
        """pcm: 1920 float32 of user audio -> (messages, stats)."""
        t0, t = time.perf_counter(), self.t
        codes = self.pp.mimi.encode(torch.from_numpy(pcm)[None, None].cuda())  # [1, 8, 1]
        tk, hid = self.pp.step(codes)
        msgs = []
        sc = tk[:, 1:9] if tk is not None else None
        txt = int(tk[0, 0, 0]) if tk is not None else None
        pcm_out = self.dec.decode(sc)[0, 0].float().cpu().numpy() if sc is not None else np.zeros(FRAME, np.float32)
        msgs.append(("audio", t, (np.clip(pcm_out, -1, 1) * 32767).astype(np.int16)))
        if self.mode == "listener":
            msgs.append(("listen", t, codes[0, :, 0].cpu().numpy(), None if sc is None else sc[0, :, 0].cpu().numpy(), txt))
        elif self.mode == "own":
            kc = None
            if self.lpm and self.codes:
                kc = sc[0, :, 0] if sc is not None else torch.zeros(8, dtype=torch.long, device="cuda")
            m = self.fs.step(hid[self.keep, 0].float(), codes=kc)
            f = t + 1 - self.lag  # step t's hidden is feature row t+1 (data/pplex_feats.py), row p drives frame p - lag
            if f >= 0:
                msgs.append(("motion", f, m.cpu().numpy().astype(np.float32)))
        self.since_text = 0 if txt not in (None, 0, 3) else self.since_text + 1
        if txt not in (None, 0, 3):
            msgs.append(("text", self.pp.sp.id_to_piece(txt).replace("▁", " ")))
        self.t += 1
        torch.cuda.synchronize()
        return msgs, dict(t=self.t, speaking=self.since_text <= 12, step_ms=(time.perf_counter() - t0) * 1e3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--debug", type=int, default=0)
    ap.add_argument("--head", default="listener", choices=["listener", "own", "none"])  # none: the renderer needs no motion (FlashTalk)
    ap.add_argument("--own_head", default=str(ROOT / "eval_out/s1flow_pplex/full_win/model.pt"))
    ap.add_argument("--ode_steps", type=int, default=8)
    ap.add_argument("--cfg", type=float, default=0, help="guidance; 0 = 5 for the FLAME head, 3 for the LivePortrait head")
    ap.add_argument("--char", default="marcus", choices=list(CHARS))
    a = ap.parse_args()
    eng = Engine(a)
    zc = zmq.Context()
    to_r = zc.socket(zmq.PUSH); to_r.connect("tcp://127.0.0.1:5601")
    to_l = zc.socket(zmq.PUSH); to_l.connect("tcp://127.0.0.1:5603")  # demo/listener.py
    from_r = zc.socket(zmq.PULL); from_r.connect("tcp://127.0.0.1:5602")
    mic_q: queue.Queue = queue.Queue()
    state = dict(ws=None, loop=None, gen=0, char=a.char)

    def send(data, gen):
        ws, loop = state["ws"], state["loop"]
        if ws is not None and gen == state["gen"] and not ws.closed:
            asyncio.run_coroutine_threadsafe(ws.send_bytes(data) if isinstance(data, bytes) else ws.send_str(data), loop)

    def worker():  # GPU thread: mic frames -> engine -> renderer / listener
        buf, gen, stats = np.zeros(0, np.float32), -1, []
        while True:
            item = mic_q.get()
            if item[0] == "reset":
                _, gen, char = item
                buf = np.zeros(0, np.float32)
                eng.reset(char)
                to_r.send(pickle.dumps(dict(op="char", name=char)))
                to_r.send(pickle.dumps(dict(op="reset", gen=gen, motion_lag=eng.motion_lag)))
                if a.head == "listener":
                    to_l.send(pickle.dumps(dict(op="reset", gen=gen)))
                while not mic_q.empty() and mic_q.queue[0][0] == "pcm":  # audio that arrived during the reset
                    mic_q.get()
                send(json.dumps(dict(type="reset", char=char)), gen)
                continue
            buf = np.concatenate([buf, item[1]])
            dropped = 0
            while mic_q.qsize() > 6 and mic_q.queue[0][0] == "pcm":  # > 0.5 s behind the mic: drop the oldest
                mic_q.get(); dropped += 1
            if dropped:
                print(f"behind the microphone, dropped {dropped} frames", flush=True)
            while len(buf) >= FRAME:
                upcm = (np.clip(buf[:FRAME], -1, 1) * 32767).astype(np.int16)  # the user's frame, for the listening renderer
                msgs, st = eng.step(buf[:FRAME]); buf = buf[FRAME:]
                for m in msgs:
                    if m[0] == "audio":
                        to_r.send(pickle.dumps(dict(op="audio", gen=gen, u=m[1], audio=m[2], user=upcm, tgen=time.time())))
                    elif m[0] == "motion":
                        to_r.send(pickle.dumps(dict(op="motion", gen=gen, u=m[1], motion=m[2])))
                    elif m[0] == "listen":
                        to_l.send(pickle.dumps(dict(op="step", gen=gen, t=m[1], user=m[2], sys=m[3], text=m[4])))
                    elif m[0] == "text":
                        send(json.dumps(dict(type="text", piece=m[1], ts=(st["t"] - 1) * 0.08)), gen)  # shown at playback time
                stats.append(st["step_ms"])
                if st["t"] % 25 == 0:
                    send(json.dumps(dict(type="stats", t=st["t"], ts=(st["t"] - 1) * 0.08, speaking=st["speaking"], step_ms_p50=float(np.median(stats)),
                                         step_ms_max=float(np.max(stats)), backlog=mic_q.qsize())), gen)
                    stats = []

    def pump():  # renderer -> browser. binary: 1 byte type, int32 index, float32 ts, [video: float64 tgen], payload
        while True:
            msg = pickle.loads(from_r.recv())
            gen = state["gen"]
            if a.debug:
                print("pump", msg["op"], msg.get("gen"), gen, flush=True)
            if msg.get("gen", gen) != gen:  # rendered for an earlier session (reconnect or character switch)
                continue
            if msg["op"] == "video":
                send(struct.pack("<Bifd", 2, msg["k"], msg["ts"], msg["tgen"]) + msg["jpeg"], gen)
            elif msg["op"] == "audio":
                send(struct.pack("<Bif", 1, msg["u"], msg["u"] * 0.08) + msg["audio"], gen)

    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=pump, daemon=True).start()

    def new_session(char):
        state["gen"] += 1
        state["char"] = char
        mic_q.put(("reset", state["gen"], char))

    async def ws_handler(request):
        ws = web.WebSocketResponse(max_msg_size=1 << 22)
        await ws.prepare(request)
        if state["ws"] is not None and not state["ws"].closed:
            await state["ws"].close()
        state["ws"], state["loop"] = ws, asyncio.get_running_loop()
        new_session(state["char"])
        print("client connected", request.remote, flush=True)
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                mic_q.put(("pcm", np.frombuffer(msg.data, np.int16).astype(np.float32) / 32768))
            elif msg.type == WSMsgType.TEXT:
                cmd = json.loads(msg.data)
                if cmd.get("char") in CHARS and cmd["char"] != state["char"]:
                    new_session(cmd["char"])
        print("client gone", flush=True)
        return ws

    app = web.Application()
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/", lambda r: web.FileResponse(WEB / "live.html"))
    app.router.add_static("/", WEB)
    print(f"serving on http://localhost:{a.port}", flush=True)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
