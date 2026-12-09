// AudioWorklet processors for the live demo (context sample rate 24 kHz).

// Microphone -> 1920-sample (80 ms) Int16 frames posted to the main thread.
class MicProc extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Int16Array(1920); this.n = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) {
      for (let i = 0; i < ch.length; i++) {
        this.buf[this.n++] = Math.max(-32768, Math.min(32767, ch[i] * 32768));
        if (this.n === 1920) { this.port.postMessage(this.buf.buffer, [this.buf.buffer]); this.buf = new Int16Array(1920); this.n = 0; }
      }
    }
    return true;
  }
}
registerProcessor("mic-proc", MicProc);

// System audio player. Queue of Float32 chunks; starts once `prebuffer` samples are queued; on underrun it
// outputs silence and the clock (samples of real audio played) stops, so video stays on the audio.
class Player extends AudioWorkletProcessor {
  constructor() {
    super();
    this.q = []; this.off = 0; this.queued = 0; this.played = 0; this.started = false; this.prebuffer = 2880; this.tick = 0;
    this.port.onmessage = (e) => {
      if (e.data === "reset") { this.q = []; this.off = 0; this.queued = 0; this.played = 0; this.started = false; return; }
      this.q.push(e.data); this.queued += e.data.length;
    };
  }
  process(_in, outputs) {
    const out = outputs[0][0];
    if (!this.started && this.queued >= this.prebuffer) this.started = true;
    let i = 0;
    if (this.started) {
      while (i < out.length && this.q.length) {
        const c = this.q[0];
        const k = Math.min(out.length - i, c.length - this.off);
        out.set(c.subarray(this.off, this.off + k), i);
        i += k; this.off += k; this.played += k; this.queued -= k;
        if (this.off === c.length) { this.q.shift(); this.off = 0; }
      }
      if (!this.q.length) this.started = false;  // underrun: re-buffer
    }
    for (; i < out.length; i++) out[i] = 0;
    if (++this.tick % 4 === 0) this.port.postMessage({ played: this.played, queued: this.queued });
    return true;
  }
}
registerProcessor("player", Player);
