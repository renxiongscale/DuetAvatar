"""Latency variant of eval/live_browser.py: also logs, for every video frame, its system time ts and the wall time
at which PersonaPlex generated the audio it shows (tgen, sent by the server), plus (wall time, played samples) pairs from
the audio player. End-to-end delay of frame ts = wall time when the browser's audio clock reaches ts - tgen.
Writes <out>/latency.json.

Record a live browser session of the demo: headless Chromium opens the real page (client/web/live.html served by
demo/server.py), a wav file plays as the microphone, and the page's video and the agent audio it plays are recorded.

  python3 eval/live_browser.py --wav <user.wav> --seconds 60 --switch_at 40 --switch_to bear --out eval_out/live_browser
writes <out>/session.mp4 (page video, agent audio + user audio mixed) and <out>/timeline.json
"""
import argparse, base64, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
from playwright.sync_api import sync_playwright

TAP = """
(() => {
  window.__lat = []; window.__clk = [];
  const OWS = window.WebSocket;
  window.WebSocket = function (...args) { const w = new OWS(...args);
    w.addEventListener("message", (m) => { if (typeof m.data !== "string") { const dv = new DataView(m.data);
      if (dv.getUint8(0) === 2) window.__lat.push([dv.getFloat32(5, true), dv.getFloat64(9, true), Date.now() / 1000]); } });
    return w; };
  window.WebSocket.prototype = OWS.prototype;
  const OAW = window.AudioWorkletNode;
  window.AudioWorkletNode = function (...args) { const n = new OAW(...args);
    if (args[1] === "player") n.port.addEventListener("message", (m) => { if (m.data && m.data.played !== undefined) window.__clk.push([Date.now() / 1000, m.data.played]); });
    return n; };
  window.AudioWorkletNode.prototype = OAW.prototype;
  const orig = AudioNode.prototype.connect;
  window.__rec = null; window.__chunks = []; window.__t_rec = null;
  AudioNode.prototype.connect = function (dst, ...rest) {
    const r = orig.call(this, dst, ...rest);
    if (dst instanceof AudioDestinationNode && !window.__rec) {
      const md = this.context.createMediaStreamDestination(); orig.call(this, md);
      const rec = new MediaRecorder(md.stream, { mimeType: "audio/webm;codecs=opus" });
      rec.ondataavailable = (e) => window.__chunks.push(e.data);
      rec.start(1000); window.__rec = rec; window.__t_rec = Date.now();
    }
    return r;
  };
  window.__dump = async () => {
    await new Promise((res) => { window.__rec.onstop = res; window.__rec.stop(); });
    const buf = await new Blob(window.__chunks, { type: "audio/webm" }).arrayBuffer();
    let s = ""; const u = new Uint8Array(buf); for (let i = 0; i < u.length; i++) s += String.fromCharCode(u[i]);
    return btoa(s);
  };
})();
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--lead", type=float, default=3.0, help="silence before the user starts talking")
    ap.add_argument("--switch_at", type=float, default=0, help="seconds after Start to switch character (0: never)")
    ap.add_argument("--switch_to", default="bear")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", default="eval_out/live_latency")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    w, sr = sf.read(a.wav, dtype="float32"); w = w.mean(1) if w.ndim > 1 else w
    total = a.seconds + 10
    mic = np.zeros(int(total * sr), np.float32); seg = w[: int((total - a.lead) * sr)]
    mic[int(a.lead * sr): int(a.lead * sr) + len(seg)] = seg
    sf.write(out / "mic.wav", mic, sr, subtype="PCM_16")
    tl = {}
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                                    f"--use-file-for-fake-audio-capture={(out / 'mic.wav').resolve()}%noloop",
                                    "--autoplay-policy=no-user-gesture-required"])
        ctx = b.new_context(viewport={"width": 1280, "height": 1080}, record_video_dir=str(out / "vid"),
                            record_video_size={"width": 1280, "height": 1080})
        ctx.add_init_script(TAP)
        tl["t_video0"] = time.time()
        pg = ctx.new_page()
        pg.goto(f"http://localhost:{a.port}/")
        pg.wait_for_timeout(1500)
        tl["t_start_click"] = time.time()
        pg.click("#start")
        pg.wait_for_function("window.__t_rec !== null", timeout=30000)
        tl["t_rec_ms"] = pg.evaluate("window.__t_rec")
        t_end = time.time() + a.seconds
        if a.switch_at:
            pg.wait_for_timeout(int(a.switch_at * 1000))
            tl["t_switch"] = time.time(); pg.click(f"button[data-char='{a.switch_to}']")
        while time.time() < t_end:
            pg.wait_for_timeout(500)
        tl["stats"] = pg.inner_text("#stats"); tl["caption"] = pg.inner_text("#cap")
        (out / "latency_raw.json").write_text(json.dumps(dict(frames=pg.evaluate("window.__lat"), clock=pg.evaluate("window.__clk"))))
        (out / "agent.webm").write_bytes(base64.b64decode(pg.evaluate("window.__dump()")))
        tl["t_end"] = time.time()
        vid = pg.video.path(); ctx.close(); b.close()
    Path(vid).rename(out / "page.webm")
    (out / "timeline.json").write_text(json.dumps(tl, indent=1))
    # the fake microphone starts with getUserMedia, right after the Start click; the agent recording starts when the
    # player is connected, in the same click handler
    d_rec = tl["t_rec_ms"] / 1000 - tl["t_video0"]; d_mic = tl["t_start_click"] - tl["t_video0"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out / "page.webm"), "-i", str(out / "agent.webm"), "-i", str(out / "mic.wav"),
                    "-filter_complex",
                    f"[1:a]adelay={int(d_rec * 1000)}:all=1[ag];[2:a]adelay={int(d_mic * 1000)}:all=1,volume=0.8[us];"
                    f"[ag][us]amix=inputs=2:normalize=0:duration=longest[a]",
                    "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "25", "-c:a", "aac",
                    "-shortest", str(out / "session.mp4")], check=True)
    print(json.dumps(tl))


def analyse(out):
    R = json.load(open(Path(out) / "latency_raw.json")); F = np.array(R["frames"]); C = np.array(R["clock"])
    C = C[np.argsort(C[:, 0])]; wall, clk = C[:, 0], C[:, 1] / 24000
    keep = np.r_[True, np.diff(clk) > 0]; wall, clk = wall[keep], clk[keep]
    lat = []
    for ts, tgen, _ in F:
        if tgen <= 0 or ts > clk[-1]: continue
        lat.append(np.interp(ts, clk, wall) - tgen)
    lat = np.array(lat); r = dict(frames=len(lat), median=float(np.median(lat)), p10=float(np.percentile(lat, 10)), p90=float(np.percentile(lat, 90)))
    json.dump(r, open(Path(out) / "latency.json", "w"), indent=1); print("latency", r)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--analyse"]: analyse(sys.argv[2])
    else: main(); analyse(Path(next((sys.argv[i + 1] for i, x in enumerate(sys.argv) if x == "--out"), "eval_out/live_latency")))


