// AudioWorklet: downsample mic (browser sampleRate, usually 48kHz) to 16kHz mono
// float32 and post ~200ms frames to the main thread.
class Downsampler extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000; // e.g. 48000/16000 = 3
    this.acc = 0;
    this.out = [];
    this.frame = 3200; // ~200ms at 16kHz
  }

  process(inputs) {
    const input = inputs[0];
    const ch = input && input[0];
    if (!ch) return true;

    let peak = 0;
    for (let i = 0; i < ch.length; i++) {
      const s = ch[i];
      if (s > peak) peak = s; else if (-s > peak) peak = -s;
      this.acc += 1;
      if (this.acc >= this.ratio) {
        this.acc -= this.ratio;
        this.out.push(s);
      }
    }

    // report level for the meter
    this.port.postMessage({ level: peak });

    if (this.out.length >= this.frame) {
      this.port.postMessage({ pcm: Float32Array.from(this.out) });
      this.out = [];
    }
    return true;
  }
}

registerProcessor("downsampler", Downsampler);
