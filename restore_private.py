"""Import the private PPE handoff locally; no network operations."""
import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "3ef5a7fdf64c88307a031a78508c1b39a3e0178ffa33110fde82687c2adcc877"
EVAL_FILES = {"work/vest-base.json", "work/vest-training/run/weights/best.pt"}
FULL_FILES = {"PPE_team/work/yolo11n-pose.pt", "PPE_team/work/safetyvision_download.onnx",
              "outputs/PPE-iPad/web/samples.json", "CLAUDE_HANDOFF.md"}
FULL_DIRS = ("outputs/PPE-iPad/models/", "outputs/PPE-iPad/web/samples/", "recordings/",
             "PPE_team/runtime/", "PPE_team/work/restored/CPU_재측정/models/", "originals/",
             "work/loose-training/", "work/vest-training/", "work/data/")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--full", action="store_true", help="also restore recordings and Windows runtime")
    args = parser.parse_args()
    if digest(args.zip) != ARCHIVE_SHA256:
        parser.error("Unexpected archive SHA-256. Use the original full handoff ZIP.")
    copied = 0
    with ZipFile(args.zip) as archive:
        for item in archive.infolist():
            _, _, name = item.filename.partition("/")
            evaluation = name in EVAL_FILES or name.startswith("work/data/model_b_v4/")
            if item.is_dir() or not (evaluation or args.full and (name in FULL_FILES or name.startswith(FULL_DIRS))):
                continue
            target = (ROOT / name).resolve()
            if not target.is_relative_to(ROOT):
                raise ValueError(name)
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
                temporary = Path(out.name)
            try:
                with archive.open(item) as src, temporary.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            copied += 1
    print(f"Restored {copied} private files locally. Existing files were preserved.")


if __name__ == "__main__":
    main()
