"""Velvet Rain Radio (@VelvetRainRadio) — Autonomous $0 Cloud Runner."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from music_focus_engine import (
    fetch_pexels_cinema_clips,
    generate_focus_thumbnail,
    produce_focus_audio_master,
    render_real_cinema_video,
)
from sessions_catalog import FOCUS_SESSIONS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("VelvetRain.Runner")

ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / "brain" / "state.json"
TOKEN_FILE = ROOT / "brain" / "youtube_token.json"


def _load_state() -> Dict[str, Any]:
    if STATE_FILE.is_file():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"used_titles": [], "total_published": 0}


def _save_state(state: Dict[str, Any]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _pick_session(state: Dict[str, Any], forced_title: str = "") -> Dict[str, str]:
    if forced_title:
        return {"vibe": "custom", "bpm": "75", "key": "Dm9", "title": forced_title, "short_hl": forced_title[:28], "scene": f"Photorealistic rainy luxury midnight penthouse overlooking glowing city lights, {forced_title}"}
    used = {u.lower().strip() for u in state.get("used_titles", [])}
    fresh = [s for s in FOCUS_SESSIONS if s["title"].lower().strip() not in used] or FOCUS_SESSIONS
    try:
        _gb_p = ROOT / "brain" / "growth_brain.json"
        if _gb_p.is_file():
            _rec = json.loads(_gb_p.read_text(encoding="utf-8")).get("ai_recommendations") or {}
            _win = {w.lower() for s in (_rec.get("topics_to_double_down") or []) for w in re.findall(r"[a-zA-Z]{4,}", str(s))}
            _bad = {w.lower() for s in (_rec.get("angles_to_avoid") or []) for w in re.findall(r"[a-zA-Z]{4,}", str(s))}
            if _win or _bad:
                scored = []
                for item in fresh:
                    tw = {w.lower() for w in re.findall(r"[a-zA-Z]{4,}", f"{item.get('title','')} {item.get('vibe','')} {item.get('scene','')}")}
                    scored.append((max(0.2, 1.0 + 2.2 * len(tw & _win) - 0.8 * len(tw & _bad)), item))
                scored.sort(key=lambda x: x[0], reverse=True)
                top = scored[:5]
                return random.choices([x[1] for x in top], weights=[x[0] for x in top], k=1)[0]
    except Exception:
        pass
    return random.choice(fresh)


def _upload_to_youtube(
    video_path: Path,
    title: str,
    description: str,
    tags: List[str],
    thumbnail_path: Optional[Path] = None,
    privacy: str = "public",
) -> str:
    if not TOKEN_FILE.is_file() or TOKEN_FILE.stat().st_size < 20:
        logger.info("No OAuth token found (%s); skipping YouTube upload.", TOKEN_FILE.name)
        return ""

    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    creds = Credentials.from_authorized_user_file(str(TOKEN_FILE))
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")

    yt = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": title[:98],
            "description": description[:4900],
            "tags": tags[:25],
            "categoryId": "10",  # Music
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
            "embeddable": True,
        },
    }
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    fails = 0
    while resp is None:
        try:
            _, resp = req.next_chunk()
        except Exception as exc:
            fails += 1
            if fails > 6:
                raise
            logger.warning("Upload chunk retry %d: %s", fails, str(exc)[:120])
            time.sleep(5 * fails)

    vid = resp["id"]
    url = f"https://youtu.be/{vid}"
    logger.info("✅ Uploaded to YouTube: %s", url)

    if thumbnail_path and thumbnail_path.is_file():
        try:
            yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(str(thumbnail_path), mimetype="image/jpeg")).execute()
            logger.info("🖼️ Thumbnail applied.")
        except Exception as exc:
            logger.warning("Thumbnail skipped: %s", exc)
    return url


def _notify_telegram(title: str, url: str, mode: str, dur_min: float) -> None:
    tok, cid = os.getenv("TELEGRAM_BOT_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not tok or not cid:
        return
    tag = "🌧️🎧 *VELVET RAIN RADIO — Deep Focus Mix*" if mode == "long" else "☕✨ *VELVET RAIN RADIO — Cozy Rain Short*"
    msg = f"{tag}\n\n🎵 *{title}*\n⏱️ Duración: {dur_min:.1f} min\n"
    if url:
        msg += f"🔗 {url}"
    try:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json={"chat_id": cid, "text": msg, "parse_mode": "Markdown"}, timeout=25)
        if r.status_code != 200:
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json={"chat_id": cid, "text": msg.replace("*", "")}, timeout=25)
    except Exception as exc:
        logger.warning("Telegram error: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Velvet Rain Radio — $0 Cloud Focus Music Runner")
    parser.add_argument("--mode", choices=["long", "short"], default="short")
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--upload-youtube", action="store_true")
    parser.add_argument("--privacy", type=str, default=os.getenv("YOUTUBE_PRIVACY", "public"))
    args = parser.parse_args()

    t0 = time.time()
    state = _load_state()
    sess = _pick_session(state, forced_title=args.title)
    out_dir = ROOT / "output" / f"{args.mode}_{int(t0)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(t0) % 100000
    bpm = int(sess.get("bpm", 75))

    ai_ht = ""
    gb_p = ROOT / "brain" / "growth_brain.json"
    if gb_p.is_file():
        try:
            rec_ht = (json.loads(gb_p.read_text(encoding="utf-8")).get("ai_recommendations") or {}).get("recommended_hashtags") or []
            ai_ht = " " + " ".join(h if str(h).startswith("#") else f"#{h}" for h in rec_ht[:4])
        except Exception:
            pass

    if args.mode == "long":
        target_sec = 45 * 60  # 45 minutes of uninterrupted deep focus
        audio_m4a, dur = produce_focus_audio_master(out_dir / "focus_master.m4a", target_sec, bpm, seed)
        clips = fetch_pexels_cinema_clips(sess.get("vibe", "rainy_jazz"), out_dir / "clips", 1920, 1080, count=6)
        video_mp4, thumb_bg = render_real_cinema_video(clips, audio_m4a, dur, out_dir / "velvet_rain_45m.mp4", sess["short_hl"], 1920, 1080)
        thumb_jpg = generate_focus_thumbnail(thumb_bg, sess["short_hl"], out_dir / "thumb.jpg", mins=45)

        yt_title = f"{sess['title'][:86]} [45 Min]"
        yt_desc = (
            f"🌧️🎧 {sess['title']}\n\n"
            f"45 minutes of original vintage Fender Rhodes jazz, cozy lo-fi beats, and stereo velvet rain mastered for deep focus, studying, coding, reading, and late-night calm.\n\n"
            f"⏱️ CHAPTERS:\n"
            f"00:00 I. First Raindrops & Warm Rhodes\n"
            f"09:00 II. Midnight Window Glow\n"
            f"18:00 III. Deep Flow State\n"
            f"27:00 IV. Velvet Vinyl Horizon\n"
            f"36:00 V. Quiet Late-Night Fade\n\n"
            f"☕ Zero lyrics. Zero distractions. Pure flow state.\n"
            f"✨ Subscribe to @VelvetRainRadio for new 1080p focus sessions every week.\n\n"
            f"#LofiHipHop #RainyJazz #StudyMusic #DeepFocus #VelvetRainRadio #CodingMusic{ai_ht}"
        )
        tags = ["lofi hip hop", "rainy jazz", "study music", "deep focus", "coding music", "coffee shop jazz", "rain sounds", "velvet rain radio", "chillhop", "work music", "45 min lofi"]
        yt_url = _upload_to_youtube(video_mp4, yt_title, yt_desc, tags, thumb_jpg, privacy=args.privacy) if args.upload_youtube else ""
        if args.upload_youtube and TOKEN_FILE.is_file() and not yt_url:
            raise RuntimeError("Failed uploading 45-min Focus Mix to YouTube.")
        _notify_telegram(yt_title, yt_url, "long", dur / 60.0)
        try:
            from music_release_packager import publish_music_release_pack
            publish_music_release_pack(
                root_dir=ROOT,
                source_media=audio_m4a,
                title=sess["title"],
                artist="Velvet Rain Radio",
                genre="Jazz",
                secondary_genre="Lo-Fi / Instrumental",
                language="Instrumental",
                instrumental=True,
                bpm=bpm,
                musical_key=str(sess.get("key", "Dm9")),
                cover_source=thumb_jpg if thumb_jpg.is_file() else None,
                fallback_logo=ROOT / "assets" / "velvet_cover.jpg",
                github_repo="HeatoX/velvet-rain-radio-auto",
                max_duration_sec=210,  # 3:30 radio single optimized for Spotify/Apple Music streams
            )
        except Exception as _me:
            logger.warning("Music release pack hook skipped: %s", _me)
        try:
            from podcast_publisher import publish_podcast_episode
            publish_podcast_episode(
                root_dir=ROOT,
                source_media=audio_m4a,
                title=yt_title,
                description=yt_desc,
                duration_sec=dur,
                youtube_url=yt_url,
                config={
                    "slug": "velvet-rain-radio",
                    "title": "Velvet Rain Radio — Rainy Jazz & Lo-Fi Deep Focus",
                    "author": "Velvet Rain Radio",
                    "description": "45-minute uninterrupted sessions of warm Fender Rhodes jazz, cozy lo-fi beats, and stereo rain engineered for deep focus, coding, studying, and late-night calm.",
                    "category": "Music",
                    "language": "en-us",
                    "email": "pablogonzalez1515@gmail.com",
                    "github_repo": "HeatoX/velvet-rain-radio-auto",
                    "pages_base": "https://heatox.github.io/velvet-rain-radio-auto",
                    "website": "https://www.youtube.com/@VelvetRainRadio",
                },
            )
        except Exception as _pe:
            logger.warning("Podcast hook skipped: %s", _pe)
    else:
        target_sec = 55
        audio_m4a, dur = produce_focus_audio_master(out_dir / "short_master.m4a", target_sec, bpm, seed)
        clips = fetch_pexels_cinema_clips(sess.get("vibe", "rainy_jazz"), out_dir / "clips_s", 1080, 1920, count=4)
        video_mp4, _ = render_real_cinema_video(clips, audio_m4a, dur, out_dir / "velvet_rain_short.mp4", sess["short_hl"], 1080, 1920)

        yt_title = f"{sess['short_hl'].title()} — Cozy Rainy Lo-Fi 🌧️🎧 #Lofi #Shorts"
        yt_desc = (
            f"🌧️ Take a 55-second breath with {sess['short_hl'].title()}.\n"
            f"🎧 Full 45-minute Deep Focus sessions on @VelvetRainRadio.\n\n"
            f"#Lofi #RainyJazz #StudyBeats #VelvetRainRadio #Shorts{ai_ht}"
        )
        tags = ["lofi", "rainy jazz", "study beats", "cozy rain", "velvet rain radio", "shorts"]
        yt_url = _upload_to_youtube(video_mp4, yt_title, yt_desc, tags, None, privacy=args.privacy) if args.upload_youtube else ""
        if args.upload_youtube and TOKEN_FILE.is_file() and not yt_url:
            raise RuntimeError("Failed uploading Rainy Short to YouTube.")
        _notify_telegram(yt_title, yt_url, "short", dur / 60.0)

    state.setdefault("used_titles", []).append(sess["title"])
    state["total_published"] = int(state.get("total_published", 0)) + 1
    _save_state(state)
    logger.info("✨ Velvet Rain Radio %s complete in %.1fs", args.mode, time.time() - t0)


if __name__ == "__main__":
    main()
