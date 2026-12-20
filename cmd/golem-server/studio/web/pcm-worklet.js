// Hands the microphone's samples to the page as they come. The context runs
// at 24 kHz, so the browser has already resampled them.
class Tap extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) this.port.postMessage(ch.slice(0));
    return true;
  }
}
registerProcessor("pcm-tap", Tap);
