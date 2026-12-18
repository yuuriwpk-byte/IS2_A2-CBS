"""Download and verify the official CLIP-UIE checkpoint (~391 MB) for DigiWatch."""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

GDRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/190-6QlKtPKBcG1fxSlXLMKop2exzgGkM"
ORIGINAL_FILENAME = "I6480000_E3008_gen.pth"
EXPECTED_SHA256 = "120459d27a41d45a243f2f4fd361fdb2ce40d0fbde435a69db22a5a8395ca724"
TARGET_PATH = Path(__file__).resolve().parent / "weights" / "CLIP-UIE.pth"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path) -> bool:
    digest = sha256_file(path)
    ok = digest.lower() == EXPECTED_SHA256.lower()
    print(f"[SHA256] {digest}")
    print(f"[VERIFY] {'MATCH OK' if ok else f'MISMATCH (expected {EXPECTED_SHA256})'}")
    return ok


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--verify":
        if not TARGET_PATH.exists():
            raise SystemExit(f"Not found: {TARGET_PATH}")
        raise SystemExit(0 if verify(TARGET_PATH) else 1)

    if TARGET_PATH.exists():
        print(f"[INFO] Found existing file: {TARGET_PATH}")
        if verify(TARGET_PATH):
            print("[DONE] Checkpoint is already present and valid.")
            return
        print("[WARN] Existing file failed SHA256 check; re-downloading...")

    try:
        import gdown
    except ImportError:
        print(
            "[ERROR] 'gdown' is not installed.\n"
            "Install it with:  python -m pip install gdown\n"
            "Or manually download 'I6480000_E3008_gen.pth' (~391 MB) from:\n"
            f"  {GDRIVE_FOLDER_URL}\n"
            f"and save/rename it to:\n"
            f"  {TARGET_PATH}\n"
            "Then verify with: python digiwatch_sim/download_weights.py --verify"
        )
        raise SystemExit(1)

    TARGET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        print(f"[INFO] Downloading CLIP-UIE folder from Google Drive into {tmp_dir}...")
        gdown.download_folder(url=GDRIVE_FOLDER_URL, output=str(tmp_dir), quiet=False, use_cookies=False)

        candidates = list(tmp_dir.rglob(ORIGINAL_FILENAME))
        if not candidates:
            candidates = list(tmp_dir.rglob("*.pth"))
        if not candidates:
            raise SystemExit(
                f"Could not locate {ORIGINAL_FILENAME} in downloaded folder.\n"
                f"Please download manually from {GDRIVE_FOLDER_URL} and save as {TARGET_PATH}."
            )

        src = candidates[0]
        print(f"[INFO] Copying {src.name} -> {TARGET_PATH}")
        shutil.copy2(src, TARGET_PATH)

    if not verify(TARGET_PATH):
        raise SystemExit("Downloaded file SHA256 mismatch!")
    print("[DONE] CLIP-UIE.pth is ready.")


if __name__ == "__main__":
    main()
