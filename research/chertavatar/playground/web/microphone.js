// The playground's audio context runs at the demo's native 48 kHz.
class Microphone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Int16Array(960);
    this.index = 0;
  }
  process(inputs) {
    const channel = inputs[0][0];
    if (!channel) return true;
    for (const value of channel) {
      this.buffer[this.index++] = Math.max(-32768, Math.min(32767, value * 32768));
      if (this.index === 960) {
        this.port.postMessage(this.buffer, [this.buffer.buffer]);
        this.buffer = new Int16Array(960);
        this.index = 0;
      }
    }
    return true;
  }
}
registerProcessor("microphone", Microphone);
