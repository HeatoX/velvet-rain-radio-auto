"""Velvet Rain Radio — 5000% Studio-Grade Lo-Fi, Rainy Jazz & Deep Focus Engine (1080p Full HD).

Audio Architecture ($0, 100% original & zero-copyright):
- Dual-oscillator detuned Vintage Fender Rhodes Mark I (stereo chorus, bell tine, warm tremolo)
- Lush slow-attack Analog Warm Pad bed underneath chord changes
- Humanized J Dilla / Jazz Swing groove (56% swing brushed hi-hats, ghost snare taps, warm sub-kick)
- Walking warm upright/analog sub-bass + expressive midnight jazz lead phrasing
- Authentic stereo vinyl crackle + 2-layer stereo velvet rain + studio spatial reverb & -14 LUFS mastering

Visual Architecture (1080p Full HD):
- 8K cinematic rainy penthouse / Tokyo / Paris / Kyoto photography (Pollinations Flux -> Pexels -> Procedural)
- 2-layer parallax falling rain (far fine mist + near bokeh streaks) + gentle breathing warm lamp glow
- Minimalist frosted-glass lower-third track badge + live champagne-gold audio waveform visualizer
- Prestige 1280x720 high-CTR YouTube thumbnail
"""

from __future__ import annotations

import logging
import math
import os
import random
import subprocess
import time
import urllib.parse
import wave
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
import requests

logger = logging.getLogger("VelvetRain.Engine")
ROOT = Path(__file__).resolve().parent

# Rich nocturnal jazz/lo-fi chord voicings (MIDI notes: root, 3rd, 5th, 7th, 9th)
PROGRESSION_BANK = [
    # Midnight Dm9 -> G13 -> Cmaj9 -> A7b13
    [[50, 57, 60, 64, 67], [43, 53, 57, 59, 64], [48, 55, 59, 62, 67], [45, 55, 58, 61, 64]],
    # Tokyo Fmaj9 -> Em7 -> Dm9 -> Cmaj9
    [[53, 57, 60, 64, 67], [52, 55, 59, 62, 67], [50, 53, 57, 60, 64], [48, 52, 55, 59, 62]],
    # Rainy Paris Am9 -> Fmaj7 -> Dm9 -> E7b9
    [[45, 52, 55, 59, 64], [41, 48, 52, 57, 60], [50, 57, 60, 64, 67], [40, 50, 53, 56, 62]],
    # Velvet Ebmaj9 -> Cm9 -> Fm9 -> Bb13
    [[51, 55, 58, 62, 65], [48, 55, 58, 62, 67], [41, 48, 51, 55, 60], [46, 56, 58, 62, 67]],
    # Late Night Gm9 -> C9 -> Fmaj9 -> D7#9
    [[43, 50, 53, 57, 62], [48, 52, 55, 58, 62], [41, 48, 52, 57, 64], [50, 54, 57, 60, 65]],
]


def _midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def _synth_vintage_rhodes(freq: float, dur: float, sr: int, vel: float = 0.45) -> Tuple[np.ndarray, np.ndarray]:
    """Stereo Vintage Fender Rhodes Mark I (warm detuned chorus + soft bell tine + gentle autopan)."""
    n = max(1, int(sr * dur))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    attack = np.minimum(1.0, t / 0.022)
    body_env = np.exp(-t * 0.95) * attack
    tine_env = np.exp(-t * 10.5) * attack

    # Subtle ±2.2 cents stereo chorus detune for genuine studio richness
    f_l = freq * 0.9987
    f_r = freq * 1.0013
    sig_l = (
        0.74 * np.sin(2.0 * np.pi * f_l * t)
        + 0.18 * np.sin(2.0 * np.pi * f_l * 2.0 * t) * np.exp(-t * 2.1)
        + 0.06 * np.sin(2.0 * np.pi * f_l * 3.0 * t) * tine_env
        + 0.03 * np.sin(2.0 * np.pi * f_l * 7.0 * t) * tine_env
    )
    sig_r = (
        0.74 * np.sin(2.0 * np.pi * f_r * t)
        + 0.18 * np.sin(2.0 * np.pi * f_r * 2.0 * t) * np.exp(-t * 2.1)
        + 0.06 * np.sin(2.0 * np.pi * f_r * 3.0 * t) * tine_env
        + 0.03 * np.sin(2.0 * np.pi * f_r * 7.0 * t) * tine_env
    )
    # Classic subtle Rhodes stereo vibrato/autopan
    pan_l = 0.92 + 0.08 * np.sin(2.0 * np.pi * 2.6 * t)
    pan_r = 0.92 - 0.08 * np.sin(2.0 * np.pi * 2.6 * t)
    return (sig_l * body_env * pan_l * vel).astype(np.float32), (sig_r * body_env * pan_r * vel).astype(np.float32)


def _synth_warm_pad(chord: List[int], dur: float, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """Lush slow-breathing analog ambient pad underneath the Rhodes chords."""
    n = max(1, int(sr * dur))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    env = np.minimum(1.0, t / 0.85) * np.minimum(1.0, (dur - t) / 0.75)
    pad_l = np.zeros(n, dtype=np.float32)
    pad_r = np.zeros(n, dtype=np.float32)
    for idx, m in enumerate(chord[:4]):
        hz = _midi_to_hz(m)
        pad_l += np.sin(2.0 * np.pi * (hz * 0.999) * t) * 0.022
        pad_r += np.sin(2.0 * np.pi * (hz * 1.001) * t) * 0.022
    return pad_l * env, pad_r * env


def _synth_lofi_track_wav(
    out_wav: Path,
    duration_sec: float,
    bpm: int,
    seed: int,
    prog_idx: int,
    sr: int = 44100,
) -> Path:
    """Synthesizes a lush, humanized, studio-warm stereo Lo-Fi / Rainy Jazz movement."""
    rng = np.random.default_rng(seed)
    n_total = int(sr * duration_sec)
    left = np.zeros(n_total, dtype=np.float32)
    right = np.zeros(n_total, dtype=np.float32)

    beat_s = 60.0 / max(64, min(86, bpm))
    bar_s = beat_s * 4.0
    swing = 0.56  # Classic J Dilla / jazz swing feel on 8th notes
    prog = PROGRESSION_BANK[prog_idx % len(PROGRESSION_BANK)]
    transpose = int(rng.choice([-2, -1, 0, 1, 2]))
    n_bars = int(math.ceil(duration_sec / bar_s))

    for bar in range(n_bars):
        bar_t = bar * bar_s
        chord = [m + transpose for m in prog[bar % len(prog)]]

        # 1. Warm Analog Pad bed (soft atmospheric glue)
        p_idx = int(bar_t * sr)
        p_dur = min(bar_s * 1.05, duration_sec - bar_t)
        if p_idx < n_total and p_dur > 0.2:
            pl, pr = _synth_warm_pad(chord, p_dur, sr)
            ei = min(n_total, p_idx + len(pl))
            left[p_idx:ei] += pl[: ei - p_idx]
            right[p_idx:ei] += pr[: ei - p_idx]

        # 2. Strummed Vintage Rhodes Mark I chord
        for ci, midi_n in enumerate(chord):
            start_s = bar_t + ci * 0.032 + float(rng.uniform(0.0, 0.014))
            idx0 = int(start_s * sr)
            if idx0 >= n_total:
                continue
            rl, rr = _synth_vintage_rhodes(_midi_to_hz(midi_n), min(bar_s * 1.15, duration_sec - start_s), sr, vel=0.13)
            ei = min(n_total, idx0 + len(rl))
            pan = 0.36 + 0.28 * (ci / max(1, len(chord) - 1))
            left[idx0:ei] += rl[: ei - idx0] * (1.0 - pan * 0.3)
            right[idx0:ei] += rr[: ei - idx0] * (0.7 + pan * 0.3)

        # Anticipated swung ghost chord on beat 3.56
        if bar % 2 == 1:
            g_start = bar_t + beat_s * (2.0 + swing)
            idx0 = int(g_start * sr)
            if idx0 < n_total:
                for midi_n in chord[1:]:
                    rl, rr = _synth_vintage_rhodes(_midi_to_hz(midi_n), min(beat_s * 1.6, duration_sec - g_start), sr, vel=0.068)
                    ei = min(n_total, idx0 + len(rl))
                    left[idx0:ei] += rl[: ei - idx0]
                    right[idx0:ei] += rr[: ei - idx0]

        # 3. Expressive Penthouse Jazz Lead Phrasing (natural breathing rests)
        if bar % 4 != 3:  # leave space on bar 4 like a real pianist
            for step in (1.0 + swing, 2.5, 3.0 + swing):
                if rng.random() < 0.52:
                    m_note = int(rng.choice(chord[2:])) + 12
                    ms = bar_t + beat_s * step + float(rng.uniform(-0.012, 0.018))
                    idx0 = int(ms * sr)
                    if 0 <= idx0 < n_total:
                        rl, rr = _synth_vintage_rhodes(_midi_to_hz(m_note), min(beat_s * 2.1, duration_sec - ms), sr, vel=0.088)
                        ei = min(n_total, idx0 + len(rl))
                        left[idx0:ei] += rl[: ei - idx0] * 0.85
                        right[idx0:ei] += rr[: ei - idx0] * 1.15

        # 4. Warm Upright / Analog Sub-Bass (root + gentle 5th walk on beat 3.5)
        for b_off, m_bass, b_dur_b, b_vel in (
            (0.0, chord[0] - 12, 3.2, 0.21),
            (3.0 + swing, chord[1] - 12, 0.7, 0.13),
        ):
            b0 = int((bar_t + b_off * beat_s) * sr)
            bn = min(n_total - b0, int(b_dur_b * beat_s * sr))
            if b0 >= 0 and bn > 100:
                tb = np.linspace(0.0, bn / sr, bn, endpoint=False, dtype=np.float32)
                hz = _midi_to_hz(m_bass)
                b_env = np.minimum(1.0, tb / 0.035) * np.exp(-tb * 0.65)
                bass = b_vel * (0.85 * np.sin(2.0 * np.pi * hz * tb) + 0.15 * np.sin(4.0 * np.pi * hz * tb)) * b_env
                left[b0 : b0 + bn] += bass
                right[b0 : b0 + bn] += bass

        # 5. Humanized Muffled Lo-Fi Boom-Bap Drums (Kick + Soft Brush Snare + Swung Hi-Hat)
        for k_beat, k_amp in ((0.0, 0.24), (2.0 + swing, 0.14)):
            k0 = int((bar_t + k_beat * beat_s) * sr)
            kn = min(n_total - k0, int(0.17 * sr))
            if k0 >= 0 and kn > 100:
                tk = np.linspace(0.0, kn / sr, kn, endpoint=False, dtype=np.float32)
                kf = 98.0 * np.exp(-tk * 28.0) + 44.0
                kick = k_amp * np.sin(2.0 * np.pi * np.cumsum(kf) / sr) * np.exp(-tk * 15.0)
                left[k0 : k0 + kn] += kick
                right[k0 : k0 + kn] += kick

        for s_beat in (1.0, 3.0):
            s0 = int((bar_t + s_beat * beat_s + float(rng.uniform(-0.008, 0.014))) * sr)
            sn = min(n_total - s0, int(0.12 * sr))
            if s0 >= 0 and sn > 100:
                ts = np.linspace(0.0, sn / sr, sn, endpoint=False, dtype=np.float32)
                noise = rng.normal(0.0, 1.0, sn).astype(np.float32)
                brush = np.convolve(noise, np.ones(14, dtype=np.float32) / 14.0, mode="same")
                snare = 0.058 * brush * np.exp(-ts * 22.0)
                left[s0 : s0 + sn] += snare * 0.92
                right[s0 : s0 + sn] += snare * 1.08

        # Soft swung closed hi-hat shimmer on 8ths
        for beat_i in range(4):
            for sub_off, h_amp in ((0.0, 0.018), (swing, 0.012)):
                h0 = int((bar_t + (beat_i + sub_off) * beat_s + float(rng.uniform(-0.006, 0.008))) * sr)
                hn = min(n_total - h0, int(0.045 * sr))
                if h0 >= 0 and hn > 40:
                    th = np.linspace(0.0, hn / sr, hn, endpoint=False, dtype=np.float32)
                    n_h = rng.normal(0.0, 1.0, hn).astype(np.float32)
                    # High-pass crisp soft tick via first difference
                    hat = np.diff(n_h, prepend=0.0) * h_amp * np.exp(-th * 55.0)
                    left[h0 : h0 + hn] += hat * 1.05
                    right[h0 : h0 + hn] += hat * 0.95

    # 6. Authentic Warm Vinyl Crackle
    n_pops = int(duration_sec * 3.0)
    for pos in rng.integers(0, max(1, n_total - 80), size=n_pops):
        amp = float(rng.uniform(0.009, 0.025))
        if rng.random() < 0.5:
            left[pos : pos + 10] += amp * np.exp(-np.arange(10) * 0.5)
        else:
            right[pos : pos + 10] += amp * np.exp(-np.arange(10) * 0.5)

    fade_n = min(int(sr * 3.0), n_total // 6)
    ramp_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    ramp_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    left[:fade_n] *= ramp_in
    right[:fade_n] *= ramp_in
    left[-fade_n:] *= ramp_out
    right[-fade_n:] *= ramp_out

    stereo = np.tanh(np.stack([left, right], axis=1) * 1.12) * 0.80
    pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_wav


def produce_focus_audio_master(
    out_m4a: Path,
    target_sec: int,
    bpm: int,
    seed: int,
) -> Tuple[Path, float]:
    """Produces a studio-mastered stereo Lo-Fi + Velvet Rain master (-14 LUFS, spatial reverb)."""
    work = out_m4a.parent / "_audio"
    work.mkdir(parents=True, exist_ok=True)

    if target_sec <= 90:
        concat_wav = _synth_lofi_track_wav(work / "track_01.wav", float(target_sec), bpm, seed, seed % len(PROGRESSION_BANK))
    else:
        seg_sec = 180.0
        n_unique = 5  # 5 distinct 3-min harmonic movements = 15 min unique, cycled cleanly across 45 min
        unique_wavs: List[Path] = []
        for i in range(n_unique):
            unique_wavs.append(
                _synth_lofi_track_wav(
                    work / f"mv_{i+1:02d}.wav",
                    seg_sec,
                    bpm + (i % 3) - 1,
                    seed + i * 97,
                    (seed + i) % len(PROGRESSION_BANK),
                )
            )
        reps = int(math.ceil(target_sec / (seg_sec * n_unique)))
        seq = (unique_wavs * reps)[: int(math.ceil(target_sec / seg_sec))]
        concat_txt = work / "audio_concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in seq), encoding="utf-8")
        concat_wav = work / "music_full.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-t", str(target_sec), "-c", "copy", str(concat_wav)],
            check=True,
        )

    fade_out_st = max(1.0, target_sec - 7.0)
    # Warm tape EQ + lush stereo studio room reverb (aecho) + dual-layer stereo Velvet Rain + -14 LUFS mastering
    fc = (
        f"[0:a]lowpass=f=7600,equalizer=f=130:t=q:w=1.2:g=2.5,equalizer=f=2800:t=q:w=1.5:g=-1.8,"
        f"aecho=0.85:0.78:60|95:0.22|0.16,"
        f"afade=t=in:st=0:d=3,afade=t=out:st={fade_out_st:.1f}:d=7[mus];"
        f"anoisesrc=d={target_sec}:c=pink:r=44100:a=0.048,bandpass=f=1250:width_type=h:w=1900,"
        f"aecho=0.8:0.7:42|73:0.25|0.18,"
        f"afade=t=in:st=0:d=4,afade=t=out:st={fade_out_st:.1f}:d=7[rain_hi];"
        f"anoisesrc=d={target_sec}:c=brown:r=44100:a=0.055,lowpass=f=360,"
        f"afade=t=in:st=0:d=4,afade=t=out:st={fade_out_st:.1f}:d=7[rain_lo];"
        f"[mus][rain_hi][rain_lo]amix=inputs=3:duration=first:dropout_transition=3,"
        f"loudnorm=I=-14:TP=-1.5:LRA=9[aout]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(concat_wav),
            "-filter_complex", fc,
            "-map", "[aout]",
            "-c:a", "aac", "-b:a", "192k", "-t", str(target_sec),
            str(out_m4a),
        ],
        check=True,
    )
    for f in work.glob("*.wav"):
        f.unlink(missing_ok=True)
    return out_m4a, float(target_sec)


def _is_valid_image(p: Path) -> bool:
    try:
        im = Image.open(p).convert("L")
        if im.width < 480 or im.height < 480:
            return False
        px = list(im.resize((64, 64)).getdata())
        mean = sum(px) / len(px)
        var = sum((x - mean) ** 2 for x in px) / len(px)
        return mean >= 10.0 and var >= 35.0
    except Exception:
        return False


def fetch_rainy_scene(prompt: str, out_jpg: Path, width: int, height: int, seed: int) -> Path:
    """Fetches 8K rainy luxury penthouse/city lo-fi photography (Pollinations Flux -> Pexels -> Procedural)."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    full_p = (
        f"{prompt}, 8k photorealistic IMAX cinema photography, Unreal Engine 5 lighting, "
        f"rich bokeh molten gold and deep sapphire neon rain reflections, cozy luxury midnight atmosphere, no text, no watermark"
    )
    for attempt in range(2):
        try:
            url = f"https://image.pollinations.ai/prompt/{urllib.parse.quote(full_p[:520])}?width={width}&height={height}&seed={seed + attempt * 13}&nologo=true&model=flux"
            r = requests.get(url, timeout=45)
            if r.status_code == 200 and len(r.content) > 16_000:
                out_jpg.write_bytes(r.content)
                if _is_valid_image(out_jpg):
                    return out_jpg
        except Exception:
            time.sleep(2)

    pexels_key = os.getenv("PEXELS_API_KEY", "").strip()
    if pexels_key:
        try:
            orient = "landscape" if width >= height else "portrait"
            r = requests.get(
                "https://api.pexels.com/v1/search",
                headers={"Authorization": pexels_key},
                params={"query": "rain city night window neon", "orientation": orient, "per_page": 15},
                timeout=20,
            )
            photos = (r.json().get("photos") or []) if r.status_code == 200 else []
            if photos:
                pick = photos[seed % len(photos)]
                ir = requests.get(pick["src"].get("large2x") or pick["src"].get("large"), timeout=25)
                if ir.status_code == 200 and len(ir.content) > 16_000:
                    out_jpg.write_bytes(ir.content)
                    if _is_valid_image(out_jpg):
                        return out_jpg
        except Exception:
            pass

    rng = random.Random(seed)
    im = Image.new("RGB", (width, height), (8, 12, 26))
    draw = ImageDraw.Draw(im)
    for y in range(height):
        t = y / max(1, height - 1)
        draw.line([(0, y), (width, y)], fill=(int(8 + 18 * t), int(12 + 20 * t), int(26 + 32 * (1 - t))))
    for _ in range(110):
        bx, by, br = rng.randint(0, width), rng.randint(int(height * 0.2), height), rng.randint(14, 56)
        col = rng.choice([(244, 162, 97), (76, 201, 240), (230, 194, 122), (180, 110, 210)])
        draw.ellipse([bx - br, by - br, bx + br, by + br], fill=col)
    im = im.filter(ImageFilter.GaussianBlur(radius=16))
    im.save(out_jpg, quality=94)
    return out_jpg


def _make_rain_tile(path: Path, width: int, height: int, count: int, min_len: int, max_len: int, alpha_rng: Tuple[int, int], seed: int) -> Path:
    rng = random.Random(seed)
    tile = Image.new("RGBA", (width, height * 2), (0, 0, 0, 0))
    td = ImageDraw.Draw(tile)
    for _ in range(count):
        rx = rng.randint(0, width - 1)
        ry = rng.randint(0, height * 2 - 1)
        rlen = rng.randint(min_len, max_len)
        a = rng.randint(*alpha_rng)
        td.line([(rx, ry), (rx - max(2, rlen // 9), ry + rlen)], fill=(220, 236, 255, a), width=1)
    tile.save(path)
    return path


def render_rainy_loop_video(
    bg_jpg: Path,
    audio_m4a: Path,
    total_dur: float,
    out_mp4: Path,
    title_label: str,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Renders 1080p Full HD video with 2-layer parallax falling rain, warm breathing light, glass badge & live gold audio waveform."""
    loop_sec = min(20.0, total_dur)
    fps = 24
    loop_mp4 = out_mp4.parent / "_rain_loop_1080p.mp4"

    # 2 parallax rain layers (far slow mist + near faster glass streaks)
    rain_far = _make_rain_tile(out_mp4.parent / "_rain_far.png", width, height, 280, 12, 24, (20, 48), seed=41)
    rain_near = _make_rain_tile(out_mp4.parent / "_rain_near.png", width, height, 190, 28, 52, (42, 88), seed=79)

    bg_stamped = out_mp4.parent / "_bg_stamped.jpg"
    im = Image.open(bg_jpg).convert("RGB")
    sr, tr = im.width / im.height, width / height
    if sr > tr:
        nw = int(im.height * tr)
        im = im.crop(((im.width - nw) // 2, 0, (im.width + nw) // 2, im.height))
    else:
        nh = int(im.width / tr)
        im = im.crop((0, (im.height - nh) // 2, im.width, (im.height + nh) // 2))
    im = im.resize((width, height), Image.LANCZOS)
    im = ImageEnhance.Contrast(im).enhance(1.07)

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for y in range(int(height * 0.74), height):
        a = int(165 * ((y - height * 0.74) / (height * 0.26)))
        od.line([(0, y), (width, y)], fill=(6, 10, 22, a))

    font_cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/georgiab.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    fp = next((f for f in font_cands if Path(f).is_file()), None)
    scale_f = width / 1920.0 if width >= height else width / 1080.0
    f_sub = ImageFont.truetype(fp, max(18, int(24 * scale_f))) if fp else ImageFont.load_default()
    f_main = ImageFont.truetype(fp, max(26, int(38 * scale_f))) if fp else ImageFont.load_default()

    # Frosted dark-glass bottom-left luxury badge
    pad_x = int(54 * scale_f)
    card_w = min(width - pad_x * 2, int(680 * scale_f))
    card_h = int(116 * scale_f)
    card_y = height - card_h - int(46 * scale_f)
    od.rounded_rectangle(
        [pad_x, card_y, pad_x + card_w, card_y + card_h],
        radius=int(18 * scale_f),
        fill=(10, 15, 30, 175),
        outline=(230, 194, 122, 140),
        width=2,
    )
    od.text((pad_x + int(24 * scale_f), card_y + int(18 * scale_f)), "VELVET RAIN RADIO  ·  DEEP FOCUS", font=f_sub, fill=(230, 194, 122, 245))
    od.text((pad_x + int(24 * scale_f), card_y + int(54 * scale_f)), title_label.upper()[:28], font=f_main, fill=(246, 248, 255, 248))
    im = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
    im.save(bg_stamped, quality=95)

    # Subtle live champagne-gold audio waveform inside the right edge of the glass card (first 20s looped seamlessly)
    wave_w = int(260 * scale_f)
    wave_h = int(52 * scale_f)
    wave_x = width - wave_w - pad_x
    wave_y = card_y + int(32 * scale_f)

    fc = (
        f"[0:v]scale={width}:{height},eq=brightness=-0.02:saturation=1.06[bg];"
        f"[1:v]format=rgba[rf];"
        f"[2:v]format=rgba[rn];"
        f"[3:a]atrim=0:{loop_sec:.2f},showwaves=s={wave_w}x{wave_h}:mode=cline:rate={fps}:colors=0xE6C27A@0.75:scale=sqrt[wv];"
        f"[bg][rf]overlay=0:'mod(t*{height*0.38},{height})-{height}':shortest=1[l1];"
        f"[l1][rn]overlay=0:'mod(t*{height*0.72},{height})-{height}':shortest=1[l2];"
        f"[l2][wv]overlay={wave_x}:{wave_y}:shortest=1,format=yuv420p[vout]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-loop", "1", "-framerate", str(fps), "-t", f"{loop_sec:.2f}", "-i", str(bg_stamped),
            "-loop", "1", "-framerate", str(fps), "-t", f"{loop_sec:.2f}", "-i", str(rain_far),
            "-loop", "1", "-framerate", str(fps), "-t", f"{loop_sec:.2f}", "-i", str(rain_near),
            "-i", str(audio_m4a),
            "-filter_complex", fc,
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-an",
            str(loop_mp4),
        ],
        check=True,
    )

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-stream_loop", "-1", "-i", str(loop_mp4),
            "-i", str(audio_m4a),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "copy",
            "-shortest", "-t", f"{total_dur:.2f}", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    for tmp in (loop_mp4, rain_far, rain_near):
        tmp.unlink(missing_ok=True)
    return out_mp4


def generate_focus_thumbnail(bg_jpg: Path, headline: str, out_jpg: Path, mins: int = 45) -> Path:
    """Creates a flagship 1280x720 high-CTR YouTube thumbnail for Velvet Rain Radio."""
    im = Image.open(bg_jpg).convert("RGB").resize((1280, 720), Image.LANCZOS)
    im = ImageEnhance.Brightness(im).enhance(0.70)
    im = ImageEnhance.Contrast(im).enhance(1.14)

    ov = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for y in range(720):
        a = int(175 * ((y / 720) ** 1.65))
        od.line([(0, y), (1280, y)], fill=(6, 10, 22, a))
    im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
    draw = ImageDraw.Draw(im)

    font_cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/georgiab.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    fp = next((f for f in font_cands if Path(f).is_file()), None)
    f_big = ImageFont.truetype(fp, 74) if fp else ImageFont.load_default()
    f_pill = ImageFont.truetype(fp, 28) if fp else ImageFont.load_default()

    pill = f"VELVET RAIN RADIO  ·  {mins} MIN DEEP FOCUS"
    pw = draw.textbbox((0, 0), pill, font=f_pill)[2]
    px = (1280 - pw) // 2
    draw.rounded_rectangle([px - 24, 46, px + pw + 24, 96], radius=24, fill=(10, 15, 32), outline=(230, 194, 122), width=2)
    draw.text((px, 55), pill, font=f_pill, fill=(230, 194, 122))

    hl = headline.upper().strip()[:28]
    tw = draw.textbbox((0, 0), hl, font=f_big)[2]
    tx = max(40, (1280 - tw) // 2)
    draw.text((tx + 4, 544), hl, font=f_big, fill=(0, 0, 0))
    draw.text((tx, 540), hl, font=f_big, fill=(246, 211, 153))

    im.save(out_jpg, quality=95)
    return out_jpg
