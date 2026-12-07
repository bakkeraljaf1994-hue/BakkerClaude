"""
Procedural ambience for «الفانوس تحت الماء» (8 s, 48 kHz stereo WAV).
No samples, no music, no third-party assets: everything is shaped noise.

    0.00 - 3.35 s  underwater: muffled low rumble + sparse bubbles
    ~3.35 s        camera breaks the surface: soft wash, the filter opens
    3.35 - 8.00 s  above water: light cold wind + small waves lapping the posts

Usage:  python make_audio.py [out.wav]      (needs numpy)
"""
import sys
import wave
import numpy as np

SR = 48000
DUR = 8.0
N = int(SR * DUR)
BREACH = 3.35          # seconds; the camera crosses the surface around frame 81
rng = np.random.default_rng(11)


def shaped_noise(n, gain):
    """White noise filtered in the frequency domain by gain(freqs)."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    out = np.fft.irfft(spec * gain(f), n)
    return out / (np.max(np.abs(out)) + 1e-9)


def band(lo, hi, slope=2.0):
    def g(f):
        f = np.maximum(f, 1.0)
        return 1.0 / (1 + (lo / f) ** (2 * slope)) ** 0.5 / (1 + (f / hi) ** (2 * slope)) ** 0.5
    return g


def pink(g):
    return lambda f: g(f) / np.sqrt(np.maximum(f, 20.0))


def smooth_env(points, n):
    """points: [(t, value)] -> linearly interpolated then smoothed envelope."""
    t = np.arange(n) / SR
    ts, vs = zip(*points)
    env = np.interp(t, ts, vs)
    k = int(0.05 * SR)
    return np.convolve(env, np.ones(k) / k, mode="same")


def slow_lfo(n, rate, depth, seed):
    r = np.random.default_rng(seed)
    knots = int(DUR * rate) + 3
    vals = 1 - depth + depth * r.random(knots)
    return np.interp(np.arange(n) / SR, np.linspace(0, DUR, knots), vals)


t = np.arange(N) / SR
under = smooth_env([(0, 1), (BREACH - 0.15, 1), (BREACH + 0.12, 0), (DUR, 0)], N)
air = 1 - under

# --- underwater bed: low, pressured rumble with slow swell
rumble = shaped_noise(N, pink(band(25, 260, 2.5))) * slow_lfo(N, 0.8, 0.45, 1)
rumble_r = shaped_noise(N, pink(band(25, 260, 2.5))) * slow_lfo(N, 0.8, 0.45, 2)

# sparse bubbles (short upward chirps, low-passed)
bubbles = np.zeros(N)
for start in [0.35, 0.9, 1.05, 1.7, 2.3, 2.45, 2.9, 3.1]:
    dur = rng.uniform(0.03, 0.07)
    n0, n1 = int(start * SR), int((start + dur) * SR)
    tt = np.arange(n1 - n0) / SR
    f0 = rng.uniform(300, 600)
    phase = 2 * np.pi * (f0 * tt + 0.5 * f0 * 4 * tt ** 2)
    bubbles[n0:n1] += np.sin(phase) * np.exp(-tt / (dur * 0.35)) * rng.uniform(0.25, 0.5)

# --- surface break: soft broadband wash, brief
wash = shaped_noise(N, band(400, 5000, 1.5))
wash_env = np.exp(-np.maximum(t - BREACH, 0) / 0.18) * (t > BREACH - 0.04)
wash_env *= np.clip((t - (BREACH - 0.04)) / 0.04, 0, 1)

# --- above: wind (cold, airy, gusting) and lapping water
wind_l = shaped_noise(N, pink(band(180, 2600, 1.5))) * slow_lfo(N, 0.6, 0.6, 3)
wind_r = shaped_noise(N, pink(band(180, 2600, 1.5))) * slow_lfo(N, 0.6, 0.6, 4)
lap_src = shaped_noise(N, band(120, 900, 2.0))
trickle = shaped_noise(N, band(1800, 6000, 2.0))
lap_env = np.zeros(N)
tt = 3.0
while tt < DUR:
    a = rng.uniform(0.5, 1.0)
    lap_env += a * np.clip((t - tt) / 0.09, 0, 1) * np.exp(-np.maximum(t - tt - 0.09, 0) / 0.35) * (t >= tt)
    tt += rng.uniform(0.55, 1.1)
lap_env = np.minimum(lap_env, 1.2)

L = (under * (0.38 * rumble + 0.35 * bubbles)
     + air * (0.34 * wind_l + 0.85 * lap_src * lap_env + 0.10 * trickle * lap_env)
     + 0.55 * wash * wash_env)
R = (under * (0.38 * rumble_r + 0.30 * np.roll(bubbles, 240))
     + air * (0.34 * wind_r + 0.75 * np.roll(lap_src * lap_env, 900) + 0.10 * np.roll(trickle * lap_env, 500))
     + 0.55 * wash * wash_env)

st = np.stack([L, R], axis=1)
fade = np.clip(t / 0.25, 0, 1) * np.clip((DUR - t) / 0.12, 0, 1)
st *= fade[:, None]
st *= 10 ** (-4 / 20) / np.max(np.abs(st))          # peak -4 dBFS

out = sys.argv[1] if len(sys.argv) > 1 else "drowned_heirs_ambience.wav"
with wave.open(out, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((st * 32767).astype("<i2").tobytes())
rms = 20 * np.log10(np.sqrt(np.mean(st ** 2)) + 1e-12)
print(f"wrote {out}: {DUR:.2f}s, peak -4.0 dBFS, rms {rms:.1f} dBFS")
