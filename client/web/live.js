// Live demo client: mic -> server (80 ms Int16 frames), system audio + JPEG frames back.
// Video frames carry system time ts; a frame is drawn when the audio clock (real audio played) reaches it.
const cv = document.getElementById("cv"), g = cv.getContext("2d");
const statsEl = document.getElementById("stats"), talkEl = document.getElementById("talk"), capEl = document.getElementById("cap");
let ws, ctx, player, played = 0, queued = 0, frames = [], srv = {}, sent = 0, char = "marcus";
let sess = 0, textQ = [], statQ = [], speaking = false;  // captions and the speaking flag wait for the playback clock

document.querySelectorAll("button[data-char]").forEach((b) => b.onclick = () => {
  char = b.dataset.char;
  document.querySelectorAll("button[data-char]").forEach((x) => x.classList.toggle("on", x === b));
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ char }));
});

document.getElementById("start").onclick = async (e) => {
  e.target.disabled = true;
  ctx = new AudioContext({ sampleRate: 24000, latencyHint: "interactive" });
  await ctx.audioWorklet.addModule("live-worklets.js");
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  const mic = new AudioWorkletNode(ctx, "mic-proc");
  ctx.createMediaStreamSource(stream).connect(mic);
  player = new AudioWorkletNode(ctx, "player", { outputChannelCount: [1] });
  player.connect(ctx.destination);
  player.port.onmessage = (m) => { played = m.data.played; queued = m.data.queued; };
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { ws.send(JSON.stringify({ char })); e.target.textContent = "Live"; };
  ws.onclose = () => { statsEl.textContent = "disconnected"; e.target.disabled = false; e.target.textContent = "Start"; };
  mic.port.onmessage = (m) => { if (ws.readyState === 1) { ws.send(m.data); sent++; } };
  ws.onmessage = async (m) => {
    if (typeof m.data === "string") {
      const d = JSON.parse(m.data);
      if (d.type === "text") { textQ.push(d); }
      else if (d.type === "reset") {  // new dialogue (connect or character switch): system time restarts at 0
        sess++; player.port.postMessage("reset"); played = 0; frames.forEach((f) => f.bmp.close()); frames = []; capEl.textContent = ""; textQ = []; statQ = []; speaking = false;
      } else { srv = d; statQ.push(d); }
      return;
    }
    const dv = new DataView(m.data), type = dv.getUint8(0), ts = dv.getFloat32(5, true);
    if (type === 1) {
      const pcm = new Int16Array(m.data.slice(9)), f = new Float32Array(pcm.length);
      for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
      player.port.postMessage(f, [f.buffer]);
    } else if (type === 2) {
      const g0 = sess;
      const bmp = await createImageBitmap(new Blob([m.data.slice(17)], { type: "image/jpeg" }));
      if (g0 !== sess) { bmp.close(); return; }  // decoded after a reset: belongs to the previous dialogue
      frames.push({ ts, bmp });
    }
  };
  requestAnimationFrame(draw);
};

function draw() {
  const clock = played / 24000;  // system time of the audio now playing
  let f = null;
  while (frames.length && frames[0].ts <= clock) { if (f) f.bmp.close(); f = frames.shift(); }
  if (f) {
    if (cv.width !== f.bmp.width || cv.height !== f.bmp.height) {  // portrait FlashTalk frames or square LivePortrait
      cv.width = f.bmp.width; cv.height = f.bmp.height;
      cv.parentElement.style.aspectRatio = `${f.bmp.width} / ${f.bmp.height}`;
      cv.parentElement.style.maxWidth = f.bmp.height > f.bmp.width ? "360px" : "";
      cv.parentElement.style.margin = "0 auto";
    }
    g.drawImage(f.bmp, 0, 0, cv.width, cv.height); f.bmp.close();
  }
  while (textQ.length && textQ[0].ts <= clock) capEl.textContent = (capEl.textContent + textQ.shift().piece).slice(-240);
  while (statQ.length && statQ[0].ts <= clock) speaking = statQ.shift().speaking;
  talkEl.textContent = speaking ? "speaking" : "listening";
  statsEl.textContent = `clock ${clock.toFixed(1)} s   audio buffered ${(queued / 24).toFixed(0)} ms   frames queued ${frames.length}\n` +
    `server step p50 ${(srv.step_ms_p50 || 0).toFixed(0)} ms  max ${(srv.step_ms_max || 0).toFixed(0)} ms  backlog ${srv.backlog ?? "-"}   mic frames sent ${sent}`;
  requestAnimationFrame(draw);
}
