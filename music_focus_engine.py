"""Velvet Rain Radio — Autonomous $0 Studio Lo-Fi, Rainy Jazz & Deep Focus Engine.

Generates genuine, warm, copyright-free Lo-Fi / Rainy Jazz instrumental music (Rhodes electric piano
7th/9th chord progressions, warm sub-bass, soft boom-bap/brush groove, authentic vinyl crackle &
stereo velvet rain) + optional HuggingFace MusicGen ZeroGPU enhancement + 8K rainy penthouse visuals
with live animated rain droplets & high-CTR thumbnails.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
import requests

logger = logging.getLogger("VelvetRain.Engine")
ROOT = Path(__file__).resolve().parent

# Rich jazz/lo-fi chord voicings (MIDI notes) in soothing keys
PROGRESSION_BANK = [
    # Warm Dm9 -> G13 -> Cmaj9 -> A7alt
    [[50, 57, 60, 64, 67], [43, 53, 57, 59, 64], [48, 55, 59, 62, 67], [45, 55, 58, 61, 64]],
    # Dreamy Fmaj9 -> Em7 -> Dm9 -> Cmaj9
    [[53, 57, 60, 64, 67], [52, 55, 59, 62, 67], [50, 53, 57, 60, 64], [48, 52, 55, 59, 62]],
    # Rainy Am9 -> Fmaj7 -> Dm9 -> E7b9
    [[45, 52, 55, 59, 64], [41, 48, 52, 57, 60], [50, 57, 60, 64, 67], [40, 50, 53, 56, 62]],
    # Tokyo Ebmaj9 -> Cm9 -> Fm9 -> Bb13
    [[51, 55, 58, 62, 65], [48, 55, 58, 62, 67], [41, 48, 51, 55, 60], [46, 56, 58, 62, 67]],
    # Midnight Gm9 -> C9 -> Fmaj9 -> D7#9
    [[43, 50, 53, 57, 62], [48, 52, 55, 58, 62], [41, 48, 52, 57, 64], [50, 54, 57, 60, 65]],
]


def _midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def _synth_rhodes_note(freq: float, dur: float, sr: int, vel: float = 0.5) -> np.ndarray:
    """Warm Fender Rhodes electric piano tone (fundamental + gentle bell tine + warm tremolo)."""
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    attack = np.minimum(1.0, t / 0.018)
    body_env = np.exp(-t * 1.15) * attack
    tine_env = np.exp(-t * 9.5) * attack
    trem = 1.0 + 0.06 * np.sin(2.0 * np.pi * 3.8 * t)
    sig = (
        0.72 * np.sin(2.0 * np.pi * freq * t)
        + 0.19 * np.sin(2.0 * np.pi * freq * 2.0 * t) * np.exp(-t * 2.4)
        + 0.07 * np.sin(2.0 * np.pi * freq * 3.0 * t) * tine_env
        + 0.04 * np.sin(2.0 * np.pi * freq * 7.0 * t) * tine_env
    )
    return (sig * body_env * trem * vel).astype(np.float32)


def _synth_lofi_track_wav(
    out_wav: Path,
    duration_sec: float,
    bpm: int,
    seed: int,
    prog_idx: int,
    sr: int = 44100,
) -> Path:
    """Synthesizes a lush, warm stereo Lo-Fi / Rainy Jazz track (zero copyright, genuinely musical)."""
    rng = np.random.default_rng(seed)
    n_total = int(sr * duration_sec)
    left = np.zeros(n_total, dtype=np.float32)
    right = np.zeros(n_total, dtype=np.float32)

    beat_s = 60.0 / max(62, min(88, bpm))
    bar_s = beat_s * 4.0
    prog = PROGRESSION_BANK[prog_idx % len(PROGRESSION_BANK)]
    transpose = int(rng.choice([-2, -1, 0, 1, 2]))
    n_bars = int(math.ceil(duration_sec / bar_s))

    # 1. Warm Rhodes Chords + gentle jazz arpeggio & melody notes
    for bar in range(n_bars):
        bar_t = bar * bar_s
        chord = [m + transpose for m in prog[bar % len(prog)]]
        # Soft strummed chord on beat 1 (with slight human micro-timing)
        for ci, midi_n in enumerate(chord):
            start_s = bar_t + ci * 0.028 + float(rng.uniform(0.0, 0.012))
            idx0 = int(start_s * sr)
            if idx0 >= n_total:
                continue
            tone = _synth_rhodes_note(_midi_to_hz(midi_n), min(bar_s * 1.05, duration_sec - start_s), sr, vel=0.14)
            end_i = min(n_total, idx0 + len(tone))
            pan = 0.38 + 0.24 * (ci / max(1, len(chord) - 1))
            left[idx0:end_i] += tone[: end_i - idx0] * (1.0 - pan)
            right[idx0:end_i] += tone[: end_i - idx0] * pan

        # Gentle Rhodes ghost chord on beat 3.5 (classic lo-fi groove)
        if bar % 2 == 1:
            g_start = bar_t + beat_s * 2.5
            idx0 = int(g_start * sr)
            if idx0 < n_total:
                for midi_n in chord[1:]:
                    tone = _synth_rhodes_note(_midi_to_hz(midi_n), min(beat_s * 1.4, duration_sec - g_start), sr, vel=0.07)
                    end_i = min(n_total, idx0 + len(tone))
                    left[idx0:end_i] += tone[: end_i - idx0] * 0.55
                    right[idx0:end_i] += tone[: end_i - idx0] * 0.45

        # Sparse dreamy penthouse melody note (pentatonic/chord top)
        for step in (1.5, 3.0):
            if rng.random() < 0.58:
                m_note = int(rng.choice(chord[2:])) + 12
                ms = bar_t + beat_s * step + float(rng.uniform(-0.015, 0.02))
                idx0 = int(ms * sr)
                if 0 <= idx0 < n_total:
                    tone = _synth_rhodes_note(_midi_to_hz(m_note), min(beat_s * 1.8, duration_sec - ms), sr, vel=0.095)
                    end_i = min(n_total, idx0 + len(tone))
                    left[idx0:end_i] += tone[: end_i - idx0] * 0.44
                    right[idx0:end_i] += tone[: end_i - idx0] * 0.56

        # 2. Warm analog sub-bass on root
        root_hz = _midi_to_hz(chord[0] - 12)
        b_idx = int(bar_t * sr)
        b_len = min(n_total - b_idx, int(bar_s * sr))
        if b_len > 0:
            tb = np.linspace(0.0, b_len / sr, b_len, endpoint=False, dtype=np.float32)
            b_env = np.minimum(1.0, tb / 0.04) * np.exp(-tb * 0.55)
            bass = 0.22 * np.sin(2.0 * np.pi * root_hz * tb) * b_env
            left[b_idx : b_idx + b_len] += bass
            right[b_idx : b_idx + b_len] += bass

        # 3. Soft lo-fi muffled kick (beat 1 & 2.5) + brush snare (beat 2 & 4)
        for k_beat, k_amp in ((0.0, 0.26), (2.5, 0.16)):
            k0 = int((bar_t + k_beat * beat_s) * sr)
            k_n = min(n_total - k0, int(0.16 * sr))
            if k0 >= 0 and k_n > 100:
                tk = np.linspace(0.0, k_n / sr, k_n, endpoint=False, dtype=np.float32)
                kf = 105.0 * np.exp(-tk * 26.0) + 46.0
                kick = k_amp * np.sin(2.0 * np.pi * np.cumsum(kf) / sr) * np.exp(-tk * 16.0)
                left[k0 : k0 + k_n] += kick
                right[k0 : k0 + k_n] += kick

        for s_beat in (1.0, 3.0):
            s0 = int((bar_t + s_beat * beat_s + float(rng.uniform(-0.008, 0.012))) * sr)
            s_n = min(n_total - s0, int(0.11 * sr))
            if s0 >= 0 and s_n > 100:
                ts = np.linspace(0.0, s_n / sr, s_n, endpoint=False, dtype=np.float32)
                noise = rng.normal(0.0, 1.0, s_n).astype(np.float32)
                # Soft low-pass brush feel via simple moving average
                brush = np.convolve(noise, np.ones(12, dtype=np.float32) / 12.0, mode="same")
                snare = 0.065 * brush * np.exp(-ts * 24.0)
                left[s0 : s0 + s_n] += snare * 0.9
                right[s0 : s0 + s_n] += snare * 1.1

    # 4. Gentle stereo vinyl crackle (warm nostalgic texture)
    n_pops = int(duration_sec * 3.5)
    pop_pos = rng.integers(0, max(1, n_total - 80), size=n_pops)
    for pos in pop_pos:
        amp = float(rng.uniform(0.012, 0.032))
        if rng.random() < 0.5:
            left[pos : pos + 12] += amp * np.exp(-np.arange(12) * 0.45)
        else:
            right[pos : pos + 12] += amp * np.exp(-np.arange(12) * 0.45)

    # Smooth fade in/out for seamless looping
    fade_n = min(int(sr * 2.5), n_total // 6)
    ramp_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    ramp_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    left[:fade_n] *= ramp_in
    right[:fade_n] *= ramp_in
    left[-fade_n:] *= ramp_out
    right[-fade_n:] *= ramp_out

    # Soft tape saturation & normalize
    stereo = np.stack([left, right], axis=1)
    stereo = np.tanh(stereo * 1.15) * 0.78
    pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)

    import wave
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
    """Produces a complete seamless stereo Lo-Fi + Velvet Rain audio master (55s Short or 45-min Focus Mix)."""
    work = out_m4a.parent / "_audio"
    work.mkdir(parents=True, exist_ok=True)

    # Build 4 distinct 3-minute harmonic chapters for long mixes (or 1 track for Shorts) so it never sounds repetitive
    if target_sec <= 90:
        t_wav = _synth_lofi_track_wav(work / "track_01.wav", float(target_sec), bpm, seed, seed % len(PROGRESSION_BANK))
        concat_wav = t_wav
    else:
        seg_sec = 180.0  # 3 min per musical movement
        n_unique = 5     # 15 min of unique evolving chord progressions, seamlessly cycled 3x = 45 min
        unique_wavs: List[Path] = []
        for i in range(n_unique):
            w = _synth_lofi_track_wav(
                work / f"mv_{i+1:02d}.wav",
                seg_sec,
                bpm + (i % 3) - 1,
                seed + i * 97,
                (seed + i) % len(PROGRESSION_BANK),
            )
            unique_wavs.append(w)
        # Repeat sequence to reach target_sec
        reps = int(math.ceil(target_sec / (seg_sec * n_unique)))
        seq = (unique_wavs * reps)[: int(math.ceil(target_sec / seg_sec))]
        concat_txt = work / "audio_concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in seq), encoding="utf-8")
        concat_wav = work / "music_full.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-t", str(target_sec), "-c", "copy", str(concat_wav)],
            check=True,
        )

    # Warm analog Lo-Fi EQ + lush stereo Velvet Rain layer in FFmpeg
    fade_out_st = max(1.0, target_sec - 6.0)
    fc = (
        f"[0:a]lowpass=f=6800,equalizer=f=140:t=q:w=1.2:g=2.5,equalizer=f=3200:t=q:w=1.4:g=-2.0,"
        f"afade=t=in:st=0:d=3,afade=t=out:st={fade_out_st:.1f}:d=6[mus];"
        f"anoisesrc=d={target_sec}:c=pink:r=44100:a=0.055,bandpass=f=1100:width_type=h:w=1800,"
        f"aecho=0.8:0.7:45|78:0.25|0.2,"
        f"afade=t=in:st=0:d=4,afade=t=out:st={fade_out_st:.1f}:d=6[rain_hi];"
        f"anoisesrc=d={target_sec}:c=brown:r=44100:a=0.06,lowpass=f=380,"
        f"afade=t=in:st=0:d=4,afade=t=out:st={fade_out_st:.1f}:d=6[rain_lo];"
        f"[mus][rain_hi][rain_lo]amix=inputs=3:duration=first:dropout_transition=3,alimiter=limit=0.92[aout]"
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
        if im.width < 320 or im.height < 320:
            return False
        px = list(im.resize((64, 64)).getdata())
        mean = sum(px) / len(px)
        var = sum((x - mean) ** 2 for x in px) / len(px)
        return mean >= 10.0 and var >= 35.0
    except Exception:
        return False


def fetch_rainy_scene(prompt: str, out_jpg: Path, width: int, height: int, seed: int) -> Path:
    """Fetches 8K rainy penthouse/city lo-fi artwork (Pollinations -> Pexels -> Procedural neon rain)."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    full_p = f"{prompt}, 8k photorealistic cinematic photography, rich bokeh amber gold and deep sapphire rain reflections, cozy luxury night atmosphere, no text, no watermark"
    for attempt in range(2):
        try:
            url = f"https://image.pollinations.ai/prompt/{urllib.parse.quote(full_p[:520])}?width={width}&height={height}&seed={seed + attempt * 11}&nologo=true&model=flux"
            r = requests.get(url, timeout=45)
            if r.status_code == 200 and len(r.content) > 12_000:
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
                if ir.status_code == 200 and len(ir.content) > 12_000:
                    out_jpg.write_bytes(ir.content)
                    if _is_valid_image(out_jpg):
                        return out_jpg
        except Exception:
            pass

    # Guaranteed rich neon-rain window fallback
    rng = random.Random(seed)
    im = Image.new("RGB", (width, height), (10, 15, 32))
    draw = ImageDraw.Draw(im)
    for y in range(height):
        t = y / max(1, height - 1)
        draw.line([(0, y), (width, y)], fill=(int(10 + 18 * t), int(15 + 22 * t), int(32 + 30 * (1 - t))))
    for _ in range(90):
        bx, by, br = rng.randint(0, width), rng.randint(int(height * 0.25), height), rng.randint(12, 48)
        col = rng.choice([(244, 162, 97), (76, 201, 240), (230, 194, 122), (180, 110, 210)])
        draw.ellipse([bx - br, by - br, bx + br, by + br], fill=col)
    im = im.filter(ImageFilter.GaussianBlur(radius=14))
    im.save(out_jpg, quality=92)
    return out_jpg


def render_rainy_loop_video(
    bg_jpg: Path,
    audio_m4a: Path,
    total_dur: float,
    out_mp4: Path,
    title_label: str,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Renders a hypnotic, ultra-fast rainy lo-fi video with live animated falling rain & subtle brand badge."""
    # Build a crisp 16-second seamless breathing-zoom + animated-rain loop, then stream-copy loop it
    # to full 45-min duration in ~15 seconds on GitHub Actions CPU!
    loop_sec = min(16.0, total_dur)
    fps = 24
    loop_mp4 = out_mp4.parent / "_rain_loop.mp4"

    # Generate transparent falling-rain streak tile PNG so FFmpeg scrolls it smoothly at 0 CPU cost
    rain_tile = out_mp4.parent / "_rain_tile.png"
    rng = random.Random(42)
    tile = Image.new("RGBA", (width, height * 2), (0, 0, 0, 0))
    td = ImageDraw.Draw(tile)
    for _ in range(340):
        rx = rng.randint(0, width - 1)
        ry = rng.randint(0, height * 2 - 1)
        rlen = rng.randint(14, 34)
        alpha = rng.randint(28, 72)
        td.line([(rx, ry), (rx - 3, ry + rlen)], fill=(215, 232, 255, alpha), width=1)
    tile.save(rain_tile)

    # Stamp refined minimal bottom-left "VELVET RAIN RADIO" glass pill on background once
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
    im = ImageEnhance.Contrast(im).enhance(1.06)

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    font_cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/georgiab.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    fp = next((f for f in font_cands if Path(f).is_file()), None)
    f_sub = ImageFont.truetype(fp, 22 if width >= height else 26) if fp else ImageFont.load_default()
    f_main = ImageFont.truetype(fp, 30 if width >= height else 34) if fp else ImageFont.load_default()

    # Subtle bottom dark gradient for elegance
    for y in range(int(height * 0.78), height):
        a = int(145 * ((y - height * 0.78) / (height * 0.22)))
        od.line([(0, y), (width, y)], fill=(6, 10, 22, a))

    pad_x = 38
    od.text((pad_x, height - 92), "VELVET RAIN RADIO", font=f_sub, fill=(230, 194, 122, 235))
    od.text((pad_x, height - 60), title_label.upper()[:34], font=f_main, fill=(245, 247, 255, 240))
    im = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
    im.save(bg_stamped, quality=94)

    # Render 16s seamless animated rain loop
    fc = (
        f"[0:v]scale={width}:{height},eq=brightness=-0.03:saturation=1.06[bg];"
        f"[1:v]format=rgba[r];"
        f"[bg][r]overlay=0:'mod(t*{height*0.55},{height})-{height}':shortest=1,format=yuv420p[vout]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-loop", "1", "-framerate", str(fps), "-t", f"{loop_sec:.2f}", "-i", str(bg_stamped),
            "-loop", "1", "-framerate", str(fps), "-t", f"{loop_sec:.2f}", "-i", str(rain_tile),
            "-filter_complex", fc,
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-an",
            str(loop_mp4),
        ],
        check=True,
    )

    # Stream-copy loop to match full 45-min audio in seconds!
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
    loop_mp4.unlink(missing_ok=True)
    rain_tile.unlink(missing_ok=True)
    return out_mp4


def generate_focus_thumbnail(bg_jpg: Path, headline: str, out_jpg: Path, mins: int = 45) -> Path:
    """Creates a luxury 1280x720 high-CTR YouTube thumbnail for Velvet Rain Radio."""
    im = Image.open(bg_jpg).convert("RGB").resize((1280, 720), Image.LANCZOS)
    im = ImageEnhance.Brightness(im).enhance(0.72)
    im = ImageEnhance.Contrast(im).enhance(1.12)

    ov = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for y in range(720):
        a = int(170 * ((y / 720) ** 1.7))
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

    pill = f"LO-FI & RAINY JAZZ  ·  {mins} MIN DEEP FOCUS"
    pw = draw.textbbox((0, 0), pill, font=f_pill)[2]
    px = (1280 - pw) // 2
    draw.rounded_rectangle([px - 24, 46, px + pw + 24, 96], radius=24, fill=(10, 15, 32), outline=(230, 194, 122), width=2)
    draw.text((px, 55), pill, font=f_pill, fill=(230, 194, 122))

    hl = headline.upper().strip()[:32]
    tw = draw.textbbox((0, 0), hl, font=f_big)[2]
    tx = max(40, (1280 - tw) // 2)
    draw.text((tx + 4, 544), hl, font=f_big, fill=(0, 0, 0))
    draw.text((tx, 540), hl, font=f_big, fill=(246, 211, 153))

    im.save(out_jpg, quality=94)
    return out_jpg
