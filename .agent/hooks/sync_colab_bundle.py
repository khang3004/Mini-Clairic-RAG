#!/usr/bin/env python3
"""Auto-sync clean project bundle zip + Colab notebook to Google Drive after code edits.

Modes:
1. Antigravity PostToolUse hook (stdin JSON -> stdout JSON `{}`):
   Automatically rebuilds & syncs whenever write_file/edit_file modifies source/config files.
2. Standalone CLI:
   python3 .agent/hooks/sync_colab_bundle.py --standalone
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DRIVE_FOLDER_NAME = "CLAIRIC-RAG_FinalProject"
BUNDLE_FILENAME = f"{DRIVE_FOLDER_NAME}_bundle.zip"
NOTEBOOK_REL = Path("notebooks/run_on_colab.ipynb")

EXCLUDE_DIRS = {
    ".venv",
    "checkpoints",
    "results",
    "results_full_colab",
    ".pytest_cache",
    "__pycache__",
    "colab_outputs",
    ".git",
}
EXCLUDE_REL_PREFIXES = ("data/raw", "data/processed")
EXCLUDE_FILES = {".env", ".DS_Store"}
WATCH_PREFIXES = ("src/", "configs/", "tests/", "docs/", "notebooks/", ".agent/", "data/prepare_data.py", "requirements.txt", "AGENTS.md", "GLOSSARY.md")


def find_google_drive_my_drive() -> Path | None:
    cloud_root = Path.home() / "Library" / "CloudStorage"
    if not cloud_root.exists():
        return None
    for child in sorted(cloud_root.iterdir()):
        if child.is_dir() and child.name.startswith("GoogleDrive-"):
            my_drive = child / "My Drive"
            if my_drive.is_dir():
                return my_drive
    return None


def build_and_sync_bundle() -> dict[str, Any]:
    my_drive = find_google_drive_my_drive()
    if my_drive is None:
        return {"synced": False, "reason": "No mounted GoogleDrive-* folder in ~/Library/CloudStorage"}

    dest_dir = my_drive / DRIVE_FOLDER_NAME
    dest_dir.mkdir(parents=True, exist_ok=True)
    bundle_dest = dest_dir / BUNDLE_FILENAME
    nb_dest = dest_dir / NOTEBOOK_REL.name
    manifest_dest = dest_dir / "sync_manifest.json"

    files_to_pack: list[tuple[Path, str]] = []
    for p in sorted(PROJECT_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(PROJECT_ROOT)
        rel_str = rel.as_posix()
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if any(rel_str == pref or rel_str.startswith(pref + "/") for pref in EXCLUDE_REL_PREFIXES):
            continue
        if p.name in EXCLUDE_FILES:
            continue
        files_to_pack.append((p, rel_str))

    # Build zip in memory (~60 KB) and write directly so macOS FileProvider preserves Drive item-id.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for abs_p, rel_str in files_to_pack:
            zf.write(abs_p, rel_str)
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()[:12]
    bundle_dest.write_bytes(raw)

    nb_src = PROJECT_ROOT / NOTEBOOK_REL
    if nb_src.is_file():
        shutil.copy2(nb_src, nb_dest)

    manifest = {
        "bundle": BUNDLE_FILENAME,
        "sha256_short": sha,
        "size_bytes": len(raw),
        "file_count": len(files_to_pack),
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest_dest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"synced": True, "dest": str(dest_dir), **manifest}


def should_sync_from_payload(payload: dict[str, Any]) -> bool:
    tool_call = payload.get("toolCall") or {}
    name = str(tool_call.get("name", ""))
    if name not in {"write_file", "edit_file"}:
        return False
    path_str = str((tool_call.get("args") or {}).get("Path", ""))
    if not path_str:
        return False
    try:
        rel = Path(path_str).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return False
    return any(rel == pref or rel.startswith(pref) for pref in WATCH_PREFIXES)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--standalone", action="store_true")
    args = parser.parse_args()

    if args.standalone:
        res = build_and_sync_bundle()
        print(json.dumps(res, indent=2))
        return 0 if res.get("synced") else 1

    raw_stdin = sys.stdin.read().strip()
    if raw_stdin:
        try:
            payload = json.loads(raw_stdin)
            if not should_sync_from_payload(payload):
                print("{}")
                return 0
        except json.JSONDecodeError:
            print("{}")
            return 0

    try:
        build_and_sync_bundle()
    except Exception:
        # Never block tool output on transient FileProvider errors; fail open cleanly.
        pass
    print("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
