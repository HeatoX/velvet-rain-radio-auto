"""Autonomous $0 Music Royalties Packager (WAV 16-bit 44.1kHz + 3000x3000 Cover + Metadata).

Builds a distributor-ready release ZIP for RouteNote (free), DistroKid, or TuneCore
(Spotify, Apple Music, TikTok Sound, Amazon Music, YouTube Content ID), uploads it to
GitHub Releases (`music-releases`), and sends a 1-click download link to Telegram.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

import requests
from PIL import Image, ImageOps

logger = logging.getLogger("MusicReleasePackager")

RELEASE_TAG = "music-releases"


def _clean_track_title(raw: str) -> str:
    s = re.sub(r"\([^)]*(oficial|official|video|lyric|45\s*min)[^)]*\)", "", raw or "", flags=re.I)
    s = re.sub(r"\[[^\]]*\]", "", s)
    s = re.sub(r"#[^\s]+", "", s)
    s = re.sub(r"[^\w\sáéíóúÁÉÍÓÚñÑüÜ'&\-.,!?]", "", s)
    s = re.sub(r"\s+", " ", s).strip(" -|—:")
    return s[:90] or "Original Track"


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", (text or "track").strip()).strip("_")[:48] or "track"


def _export_studio_wav(source_media: Path, out_wav: Path, max_duration_sec: int = 0) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source_media), "-vn"]
    if max_duration_sec and max_duration_sec > 20:
        fade_out_start = max(10, max_duration_sec - 5)
        cmd += ["-t", str(max_duration_sec), "-af", f"afade=t=in:st=0:d=2,afade=t=out:st={fade_out_start}:d=5"]
    cmd += ["-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(out_wav)]
    subprocess.run(cmd, check=True, timeout=300)
    if not out_wav.is_file() or out_wav.stat().st_size < 50_000:
        raise RuntimeError(f"WAV export failed: {out_wav}")
    return out_wav


def _build_cover_3000(cover_source: Optional[Path], fallback_logo: Optional[Path], out_jpg: Path) -> Path:
    src = cover_source if (cover_source and cover_source.is_file()) else fallback_logo
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    if src and src.is_file():
        img = Image.open(src).convert("RGB")
        sq = ImageOps.fit(img, (3000, 3000), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    else:
        sq = Image.new("RGB", (3000, 3000), (18, 24, 38))
    sq.save(out_jpg, format="JPEG", quality=93, optimize=True)
    return out_jpg


def _ensure_release(repo: str, token: str, tag: str, title: str) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    r = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=headers, timeout=30)
    if r.status_code == 200:
        return r.json()
    cr = requests.post(
        f"https://api.github.com/repos/{repo}/releases",
        headers=headers,
        json={
            "tag_name": tag,
            "name": title,
            "body": "Packs musicales listos para distribuidor (WAV 16-bit 44.1kHz + Portada 3000x3000 + Metadatos para RouteNote / DistroKid / TuneCore).",
            "draft": False,
            "prerelease": False,
        },
        timeout=30,
    )
    cr.raise_for_status()
    return cr.json()


def _upload_asset(repo: str, token: str, release: Dict[str, Any], file_path: Path) -> str:
    upload_base = release["upload_url"].split("{")[0]
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/zip",
    }
    with open(file_path, "rb") as fh:
        up = requests.post(f"{upload_base}?name={file_path.name}", headers=headers, data=fh, timeout=300)
    if up.status_code == 422:
        alt = f"{file_path.stem}_{int(datetime.datetime.now().timestamp())}{file_path.suffix}"
        with open(file_path, "rb") as fh:
            up = requests.post(f"{upload_base}?name={alt}", headers=headers, data=fh, timeout=300)
    up.raise_for_status()
    return up.json()["browser_download_url"]


def _send_telegram_pack(artist: str, clean_title: str, genre: str, zip_url: str, size_mb: float) -> None:
    tok = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    cid = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not tok or not cid:
        return
    msg = (
        f"💿💰 PACK MUSICAL LISTO PARA SPOTIFY / APPLE MUSIC / TIKTOK\n\n"
        f"🎤 Artista: {artist}\n"
        f"🎵 Canción: {clean_title}\n"
        f"🎸 Género: {genre}\n"
        f"📦 Incluye: WAV 16-bit 44.1kHz + Portada 3000x3000 + Metadatos ({size_mb:.1f} MB)\n\n"
        f"⬇️ Descargar ZIP (1 clic): {zip_url}\n"
        f"👉 Súbelo directo a RouteNote (gratis) o DistroKid para cobrar regalías + Content ID."
    )
    try:
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json={"chat_id": cid, "text": msg}, timeout=25)
    except Exception as exc:
        logger.warning("Telegram music pack alert skipped: %s", exc)


def publish_music_release_pack(
    root_dir: Path,
    source_media: Path,
    title: str,
    artist: str,
    genre: str,
    secondary_genre: str = "Pop",
    language: str = "English",
    instrumental: bool = True,
    bpm: int = 75,
    musical_key: str = "",
    lyrics: str = "",
    cover_source: Optional[Path] = None,
    fallback_logo: Optional[Path] = None,
    github_repo: str = "",
    max_duration_sec: int = 0,
) -> Optional[str]:
    """Exports WAV + 3000x3000 cover + metadata ZIP, uploads to GitHub Releases, notifies Telegram."""
    try:
        token = os.getenv("GITHUB_TOKEN", "").strip()
        repo = os.getenv("GITHUB_REPOSITORY", "").strip() or github_repo
        if not token or not repo:
            logger.info("Music release pack skipped (no GITHUB_TOKEN/GITHUB_REPOSITORY).")
            return None

        clean_title = _clean_track_title(title)
        date_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d")
        slug = _slugify(clean_title)
        pack_dir = source_media.parent / f"_release_pack_{slug}"
        pack_dir.mkdir(parents=True, exist_ok=True)

        wav_path = _export_studio_wav(source_media, pack_dir / f"{slug}_MASTER_16bit_44100Hz.wav", max_duration_sec=max_duration_sec)
        cover_path = _build_cover_3000(cover_source, fallback_logo, pack_dir / "cover_3000x3000.jpg")

        year = datetime.datetime.now().year
        meta = {
            "artist": artist,
            "track_title": clean_title,
            "release_type": "Single",
            "primary_genre": genre,
            "secondary_genre": secondary_genre,
            "language": "Instrumental" if instrumental else language,
            "instrumental": instrumental,
            "explicit_lyrics": False,
            "bpm": bpm,
            "key": musical_key,
            "p_line": f"℗ {year} {artist}",
            "c_line": f"© {year} {artist}",
            "youtube_content_id": True,
            "tiktok_sound_distribution": True,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
        meta_json = pack_dir / "metadata_distribuidor.json"
        meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        readme_txt = pack_dir / "LEEME_SUBIR_A_ROUTENOTE_DISTROKID.txt"
        readme_lines = [
            f"=== PACK DE DISTRIBUCIÓN MUSICAL ({artist}) ===",
            f"Título limpio: {clean_title}",
            f"Artista: {artist}",
            f"Género principal: {genre} | Secundario: {secondary_genre}",
            f"Idioma: {'Instrumental' if instrumental else language}",
            f"Explícito: No",
            f"Copyright: ℗ {year} {artist} / © {year} {artist}",
            f"Audio: {wav_path.name} (WAV 16-bit, 44.1 kHz, Estéreo)",
            f"Portada: {cover_path.name} (3000x3000 px JPG RGB)",
            "",
            "Instrucciones rápidas (30 segundos):",
            "1. Entra a RouteNote (gratis) o DistroKid -> Create New Release.",
            "2. Sube el archivo .wav y la portada cover_3000x3000.jpg.",
            "3. Activa Spotify, Apple Music, Amazon Music, TikTok y YouTube Content ID.",
        ]
        if lyrics and not instrumental:
            readme_lines += ["", "=== LETRA ===", lyrics[:4000]]
        readme_txt.write_text("\n".join(readme_lines), encoding="utf-8")

        zip_name = f"RELEASE_{_slugify(artist)}_{date_str}_{slug}.zip"
        zip_path = pack_dir.parent / zip_name
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
            zf.write(wav_path, wav_path.name)
            zf.write(cover_path, cover_path.name)
            zf.write(meta_json, meta_json.name)
            zf.write(readme_txt, readme_txt.name)

        size_mb = zip_path.stat().st_size / (1024 * 1024)
        release = _ensure_release(repo, token, RELEASE_TAG, f"{artist} — Music Distribution Packs")
        zip_url = _upload_asset(repo, token, release, zip_path)
        logger.info("💿 Music release pack uploaded: %s (%.1f MB)", zip_url, size_mb)
        _send_telegram_pack(artist, clean_title, genre, zip_url, size_mb)
        return zip_url
    except Exception as exc:
        logger.warning("⚠️ Music release pack skipped (non-fatal): %s", exc)
        return None
