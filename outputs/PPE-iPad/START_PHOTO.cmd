@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PPE_PYTHON=%USERPROFILE%\Desktop\PPE_team\runtime\python.exe"
if not exist "%PPE_PYTHON%" (
  echo PPE_team runtime not found on the Desktop.
  pause
  exit /b 1
)
if not exist "%~dp0server.py" goto archived
"%PPE_PYTHON%" -B -X utf8 "%~dp0server.py" --port 0 %*
goto finished
:archived
"%PPE_PYTHON%" -B -X utf8 -c "import pathlib,sys; script=pathlib.Path(sys.argv.pop(1)); exec(script.read_text(encoding='utf-8').split('\n# ZIP launcher\n',1)[1])" "%~f0" %*
:finished
set "PPE_EXIT=%errorlevel%"
if not "%PPE_EXIT%"=="0" pause
exit /b %PPE_EXIT%

# ZIP launcher
import hashlib
import subprocess
import tempfile
import zipfile
from pathlib import Path

files = sorted("""
ppe.py server.py webcam_engine.py ensemble.py helmet_appearance.py models/external-ppe11n.ts
models/loose-helmet.ts models/best_helmet_100epoch_26s.ts models/best_ppe_yolo11s.ts
models/model.bin models/model.xml models/helmet.npz models/vest.npz models/scene.npz models/thresholds.json
web/app.js web/app.css web/index.html web/samples.json web/webcam.js web/webcam.html
web/samples/general.jpg web/samples/held.jpg web/samples/warning.jpg web/samples/wearing.jpg
""".split())
fingerprint = "34eb76baf94cdefd3d1017d22f41d9d6bebfab9aa8cc58fb7c93e56fc9814ca1"

def read_bundle(path):
    try:
        with zipfile.ZipFile(path) as archive:
            entries = {name: archive.getinfo("PPE-iPad/" + name) for name in files}
            if sum(entry.file_size for entry in entries.values()) > 128 * 1024 * 1024:
                return None
            data = {name: archive.read(entry) for name, entry in entries.items()}
    except (OSError, KeyError, RuntimeError, zipfile.BadZipFile):
        return None
    manifest = b"".join(name.encode() + b"\0" + hashlib.sha256(data[name]).digest() for name in files)
    return data if hashlib.sha256(manifest).hexdigest() == fingerprint else None

data = read_bundle(Path.home() / "Downloads" / "PPE-iPad.zip")
if data is None:
    from tkinter import Tk, filedialog
    dialog = Tk()
    dialog.withdraw()
    try:
        selected = filedialog.askopenfilename(title="Select the PPE-iPad ZIP", filetypes=[("ZIP", "*.zip")])
    finally:
        dialog.destroy()
    if not selected:
        sys.exit(0)
    data = read_bundle(selected)
    if data is None:
        sys.exit("Please extract the complete PPE-iPad ZIP, then open START_PHOTO.cmd in the extracted folder.")

with tempfile.TemporaryDirectory(prefix="PPE-PC-") as staging:
    for name, content in data.items():
        target = Path(staging) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(Path(staging) / "server.py"),
                             "--port", "0", *sys.argv[1:]])
sys.exit(result.returncode)
