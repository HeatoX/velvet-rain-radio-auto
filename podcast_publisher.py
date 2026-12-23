"""Autonomous $0 Podcast RSS Publisher (GitHub Releases + GitHub Pages)."""

from __future__ import annotations

import datetime
import email.utils
import json
import logging
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.dom import minidom

import requests

logger = logging.getLogger("PodcastPublisher")

RELEASE_TAG = "podcast-audio"


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", (text or "episode").strip()).strip("_")[:56] or "episode"


def _fmt_duration(seconds: float) -> str:
    sec = max(1, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _probe_duration(media_path: Path) -> float:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(media_path)],
            timeout=20,
        ).decode().strip()
        return max(1.0, float(out))
    except Exception:
        return 180.0


def _convert_to_podcast_mp3(source_media: Path, out_mp3: Path, title: str, artist: str, album: str) -> Path:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(source_media),
        "-vn",
        "-acodec", "libmp3lame",
        "-b:a", "128k",
        "-ar", "44100",
        "-ac", "2",
        "-metadata", f"title={title[:120]}",
        "-metadata", f"artist={artist}",
        "-metadata", f"album={album}",
        str(out_mp3),
    ]
    subprocess.run(cmd, check=True, timeout=300)
    if not out_mp3.is_file() or out_mp3.stat().st_size < 10_000:
        raise RuntimeError(f"Podcast MP3 conversion failed: {out_mp3}")
    return out_mp3


def _ensure_github_release(repo: str, token: str, tag: str, name: str) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    r = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=headers, timeout=30)
    if r.status_code == 200:
        return r.json()
    create = requests.post(
        f"https://api.github.com/repos/{repo}/releases",
        headers=headers,
        json={
            "tag_name": tag,
            "name": name,
            "body": "Automated podcast audio episodes hosted for Spotify, Apple Podcasts & Amazon Music RSS feed.",
            "draft": False,
            "prerelease": False,
        },
        timeout=30,
    )
    create.raise_for_status()
    return create.json()


def _upload_release_asset(repo: str, token: str, release: Dict[str, Any], file_path: Path, content_type: str) -> str:
    upload_base = release["upload_url"].split("{")[0]
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "Content-Type": content_type,
    }
    with open(file_path, "rb") as fh:
        up = requests.post(f"{upload_base}?name={file_path.name}", headers=headers, data=fh, timeout=300)
    if up.status_code == 422:
        alt_name = f"{file_path.stem}_{int(datetime.datetime.now().timestamp())}{file_path.suffix}"
        with open(file_path, "rb") as fh:
            up = requests.post(f"{upload_base}?name={alt_name}", headers=headers, data=fh, timeout=300)
    up.raise_for_status()
    return up.json()["browser_download_url"]


def build_podcast_rss(docs_dir: Path, config: Dict[str, Any], episodes: List[Dict[str, Any]]) -> Path:
    docs_dir.mkdir(parents=True, exist_ok=True)
    rss = ET.Element(
        "rss",
        {
            "version": "2.0",
            "xmlns:itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd",
            "xmlns:atom": "http://www.w3.org/2005/Atom",
            "xmlns:content": "http://purl.org/rss/1.0/modules/content/",
        },
    )
    ch = ET.SubElement(rss, "channel")
    pages_base = config["pages_base"].rstrip("/")
    feed_url = f"{pages_base}/podcast.xml"
    cover_url = f"{pages_base}/cover.jpg"

    ET.SubElement(ch, "title").text = config["title"]
    ET.SubElement(ch, "link").text = config.get("website") or pages_base
    ET.SubElement(ch, "description").text = config["description"]
    ET.SubElement(ch, "language").text = config.get("language", "en-us")
    ET.SubElement(ch, "copyright").text = f"© {datetime.datetime.now().year} {config['author']}"
    ET.SubElement(ch, "lastBuildDate").text = email.utils.format_datetime(datetime.datetime.now(datetime.timezone.utc))
    ET.SubElement(ch, "atom:link", {"href": feed_url, "rel": "self", "type": "application/rss+xml"})

    ET.SubElement(ch, "itunes:author").text = config["author"]
    ET.SubElement(ch, "itunes:summary").text = config["description"]
    ET.SubElement(ch, "itunes:type").text = "episodic"
    ET.SubElement(ch, "itunes:explicit").text = "false"
    ET.SubElement(ch, "itunes:image", {"href": cover_url})

    img_el = ET.SubElement(ch, "image")
    ET.SubElement(img_el, "url").text = cover_url
    ET.SubElement(img_el, "title").text = config["title"]
    ET.SubElement(img_el, "link").text = config.get("website") or pages_base

    owner = ET.SubElement(ch, "itunes:owner")
    ET.SubElement(owner, "itunes:name").text = config["author"]
    ET.SubElement(owner, "itunes:email").text = config.get("email", "pablogonzalez1515@gmail.com")

    cat = ET.SubElement(ch, "itunes:category", {"text": config["category"]})
    if config.get("subcategory"):
        ET.SubElement(cat, "itunes:category", {"text": config["subcategory"]})

    for ep in episodes[:400]:
        item = ET.SubElement(ch, "item")
        ET.SubElement(item, "title").text = ep["title"]
        ET.SubElement(item, "description").text = ep["description"]
        ET.SubElement(item, "itunes:summary").text = ep["description"]
        ET.SubElement(item, "pubDate").text = ep["pub_date"]
        ET.SubElement(item, "guid", {"isPermaLink": "false"}).text = ep["guid"]
        ET.SubElement(item, "enclosure", {"url": ep["audio_url"], "length": str(ep["byte_size"]), "type": "audio/mpeg"})
        ET.SubElement(item, "itunes:duration").text = ep["duration_hms"]
        ET.SubElement(item, "itunes:explicit").text = "false"
        ET.SubElement(item, "itunes:episodeType").text = "full"
        ET.SubElement(item, "itunes:image", {"href": cover_url})
        if ep.get("youtube_url"):
            ET.SubElement(item, "link").text = ep["youtube_url"]

    raw_xml = ET.tostring(rss, encoding="utf-8")
    pretty = minidom.parseString(raw_xml).toprettyxml(indent="  ", encoding="utf-8")
    rss_path = docs_dir / "podcast.xml"
    rss_path.write_bytes(pretty)
    return rss_path


def publish_podcast_episode(
    root_dir: Path,
    source_media: Path,
    title: str,
    description: str,
    duration_sec: float,
    config: Dict[str, Any],
    youtube_url: str = "",
) -> Optional[str]:
    try:
        token = os.getenv("GITHUB_TOKEN", "").strip()
        repo = os.getenv("GITHUB_REPOSITORY", "").strip() or config.get("github_repo", "")
        if not token or not repo:
            logger.info("Podcast publish skipped (no GITHUB_TOKEN/GITHUB_REPOSITORY).")
            return None

        clean_title = re.sub(r"\s*#[^\s]+", "", title).strip()
        date_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M")
        mp3_name = f"ep_{date_str}_{_slugify(clean_title)}.mp3"
        mp3_path = source_media.parent / mp3_name

        _convert_to_podcast_mp3(source_media, mp3_path, clean_title, config["author"], config["title"])
        byte_size = mp3_path.stat().st_size
        dur = duration_sec if duration_sec and duration_sec > 1 else _probe_duration(mp3_path)

        release = _ensure_github_release(repo, token, RELEASE_TAG, f"{config['title']} — Podcast Audio")
        audio_url = _upload_release_asset(repo, token, release, mp3_path, "audio/mpeg")
        logger.info("☁️ Uploaded podcast MP3: %s (%.1f MB)", audio_url, byte_size / (1024 * 1024))

        docs_dir = root_dir / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        db_file = docs_dir / "episodes.json"
        episodes: List[Dict[str, Any]] = []
        if db_file.is_file():
            try:
                episodes = json.loads(db_file.read_text(encoding="utf-8"))
            except Exception:
                episodes = []

        ep_desc = description.strip()
        if youtube_url and youtube_url not in ep_desc:
            ep_desc = f"{ep_desc}\n\nYouTube: {youtube_url}"

        new_ep = {
            "guid": f"{config['slug']}-{date_str}-{_slugify(clean_title)[:24]}",
            "title": clean_title,
            "description": ep_desc[:3800],
            "pub_date": email.utils.format_datetime(datetime.datetime.now(datetime.timezone.utc)),
            "audio_url": audio_url,
            "byte_size": byte_size,
            "duration_hms": _fmt_duration(dur),
            "youtube_url": youtube_url,
        }
        episodes = [e for e in episodes if e.get("title", "").lower() != clean_title.lower()]
        episodes.insert(0, new_ep)
        episodes = episodes[:400]
        db_file.write_text(json.dumps(episodes, ensure_ascii=False, indent=2), encoding="utf-8")

        build_podcast_rss(docs_dir, config, episodes)
        feed_url = f"{config['pages_base'].rstrip('/')}/podcast.xml"
        logger.info("✅ Podcast RSS updated: %s (%d episodes)", feed_url, len(episodes))
        return feed_url
    except Exception as exc:
        logger.warning("⚠️ Podcast publish skipped (non-fatal): %s", exc)
        return None
