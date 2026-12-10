import hashlib
import re
import zipfile
from pathlib import Path

app = Path('outputs/PPE-iPad')
launcher = app / 'START_PHOTO.cmd'
source = launcher.read_text(encoding='utf-8')
files = sorted(source.split('files = sorted("""')[1].split('"""')[0].split())
digest = hashlib.sha256()
for name in files:
    digest.update(name.encode() + b'\0' + hashlib.sha256((app / name).read_bytes()).digest())
source = re.sub(r'(?<=fingerprint = ")[0-9a-f]{64}', digest.hexdigest(), source)
launcher.write_bytes(source.replace('\n', '\r\n').encode())
temporary = Path('work/webcam-release.zip')
with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(app.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts:
            archive.write(path, path.relative_to(app.parent))
with zipfile.ZipFile(temporary) as archive:
    assert archive.testzip() is None
    for name in files:
        assert archive.read('PPE-iPad/' + name) == (app / name).read_bytes()
temporary.replace(app.with_suffix('.zip'))
