let _ctx: AudioContext | null = null;

function ctx(): AudioContext {
  if (!_ctx || _ctx.state === "closed") {
    _ctx = new AudioContext();
  }
  return _ctx;
}

/** Two drum beats, so that a Tactics card is heard as something other than a Troop card. */
export function playTacticSound(): void {
  try {
    const ac = ctx();
    for (const delay of [0, 0.17]) {
      const at = ac.currentTime + delay;
      const drum = ac.createOscillator();
      const gain = ac.createGain();
      drum.frequency.setValueAtTime(150, at);
      drum.frequency.exponentialRampToValueAtTime(55, at + 0.16);
      gain.gain.setValueAtTime(0.5, at);
      gain.gain.exponentialRampToValueAtTime(0.001, at + 0.2);
      drum.connect(gain);
      gain.connect(ac.destination);
      drum.start(at);
      drum.stop(at + 0.2);
    }
  } catch {
    // AudioContext unavailable — silently ignore
  }
}

export function playCardSound(): void {
  try {
    const ac = ctx();
    const bufLen = Math.floor(ac.sampleRate * 0.09);
    const buf = ac.createBuffer(1, bufLen, ac.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < bufLen; i++) data[i] = Math.random() * 2 - 1;

    const noise = ac.createBufferSource();
    noise.buffer = buf;

    const lp = ac.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.setValueAtTime(1400, ac.currentTime);
    lp.frequency.exponentialRampToValueAtTime(180, ac.currentTime + 0.09);

    const gain = ac.createGain();
    gain.gain.setValueAtTime(0.4, ac.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ac.currentTime + 0.09);

    noise.connect(lp);
    lp.connect(gain);
    gain.connect(ac.destination);
    noise.start();
    noise.stop(ac.currentTime + 0.09);
  } catch {
    // AudioContext unavailable — silently ignore
  }
}
