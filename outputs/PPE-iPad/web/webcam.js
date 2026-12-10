const el = id => document.getElementById(id);
const video = document.querySelector('video');
let generation = 0;
let stream, request, displayed;
const nativePC = ['127.0.0.1','localhost','[::1]'].includes(location.hostname);
if (nativePC) el('camera').textContent = 'PC 원본 웹캠 시작';

function reset() {
  ++generation;
  request?.abort();
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  video.hidden = true;
  el('live-boxes').hidden = true;
  el('overlay').hidden = true;
  el('overlay').removeAttribute('src');
  if (displayed) URL.revokeObjectURL(displayed);
  displayed = null;
  el('empty').hidden = false;
  el('stop').hidden = true;
  el('camera').disabled = !nativePC && !navigator.mediaDevices?.getUserMedia;
  for (const name of ['helmet', 'vest', 'person']) el(name).textContent = '—';
  el('source').textContent = '카메라 화면';
  el('hint').textContent = el('camera').disabled ? '카메라를 사용하려면 PC 실행 창의 로컬 주소 또는 아이패드 HTTPS 주소로 접속하세요.' : '';
  el('timing').textContent = '';
  return generation;
}

function showFrame(blob, counts) {
  const old = displayed;
  displayed = URL.createObjectURL(blob);
  el('overlay').src = displayed;
  el('overlay').hidden = false;
  el('empty').hidden = true;
  if (old) URL.revokeObjectURL(old);
  ['helmet','vest','person'].forEach((name,i) => el(name).textContent = counts[i] ?? '—');
  el('hint').textContent = '';
}

async function desktopStream(id) {
  request = new AbortController();
  const res = await fetch('pc-camera', {method:'POST',signal:request.signal,headers:{'X-PPE-Camera':'desktop','X-PPE-Model':el('ensemble').value}});
  if (!res.ok) throw new Error((await res.json()).error);
  const reader = res.body.getReader(), decoder = new TextDecoder();
  let pending = '';
  el('source').textContent = 'PC 원본 웹캠 · 카메라 0';
  try {
    while (id === generation) {
      const {value,done} = await reader.read();
      if (id !== generation) return;
      if (done) throw new Error('웹캠 연결이 종료됐습니다. 다시 시작해 주세요.');
      pending += decoder.decode(value,{stream:true});
      const lines = pending.split('\n');
      pending = lines.pop();
      if (lines.length) {
        const frame = JSON.parse(lines[lines.length-1]);
        const bytes = Uint8Array.from(atob(frame.jpeg), c => c.charCodeAt(0));
        showFrame(new Blob([bytes],{type:'image/jpeg'}), frame.counts);
      }
    }
  } finally { reader.releaseLock(); }
}

async function detect(source, id, session) {
  const t = performance.now();
  const canvas = document.createElement('canvas');
  const w = source.videoWidth || source.naturalWidth, h = source.videoHeight || source.naturalHeight;
  const scale = Math.min(1, 1280 / Math.max(w, h));
  canvas.width = Math.max(1, Math.round(w * scale));
  canvas.height = Math.max(1, Math.round(h * scale));
  canvas.getContext('2d').drawImage(source, 0, 0, canvas.width, canvas.height);
  const frame = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', .93));
  if (id !== generation) return;
  request = new AbortController();
  const timer = setTimeout(() => request.abort(), 30000);
  try {
    const res = await fetch('detect', {method:'POST', body:frame, signal:request.signal,
      headers: {'X-PPE-Model':el('ensemble').value, ...(session ? {'X-Webcam-Session':session,'X-PPE-Result':'boxes'} : {})}});
    if (!res.ok) throw new Error((await res.json()).error);
    if (session) {
      const result = await res.json();
      if (id !== generation) return;
      const layer = el('live-boxes');
      layer.width = canvas.width;
      layer.height = canvas.height;
      const ctx = layer.getContext('2d');
      ctx.lineWidth = 3;
      ctx.font = '16px sans-serif';
      for (const {xy,kind,score} of result.boxes) {
        const [x,y,r,b] = xy.map((v,i) => v*(i%2 ? layer.height : layer.width));
        ctx.strokeStyle = ctx.fillStyle = ['#48d9ff','#ffca42','#8ae78e'][kind];
        ctx.strokeRect(x,y,r-x,b-y);
        ctx.fillText(['Helmet','Vest','Person'][kind]+' '+score.toFixed(2),x,Math.max(17,y-4));
      }
      layer.hidden = false;
      el('empty').hidden = true;
      el('hint').textContent = '';
      ['helmet','vest','person'].forEach((name,i) => el(name).textContent = result.counts[i]);
      return;
    }
    const blob = await res.blob();
    if (id !== generation) return;
    const counts = res.headers.get('X-Object-Counts').split(',');
    showFrame(blob, counts);
    el('timing').textContent = Math.round(performance.now()-t) + ' ms';
    el('hint').textContent = '';
  } finally { clearTimeout(timer); }
}

function failed(id, error) {
  if (id !== generation) return;
  reset();
  el('hint').textContent = error.name === 'NotAllowedError' ? '브라우저의 카메라 접근을 허용해 주세요.' :
    error.name === 'NotReadableError' ? '다른 앱에서 사용 중인 카메라를 닫고 다시 시도하세요.' :
    error.name === 'AbortError' ? '서버 응답 시간이 초과되었습니다.' : error.message;
}

el('camera').onclick = async () => {
  const id = reset();
  el('camera').disabled = true;
  el('stop').hidden = false;
  el('hint').textContent = '카메라를 시작하고 있습니다.';
  try {
    if (nativePC) { await desktopStream(id); return; }
    const media = await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'},width:{ideal:1280}},audio:false});
    if (id !== generation) { media.getTracks().forEach(track => track.stop()); return; }
    stream = media;
    video.hidden = false;
    video.srcObject = media;
    await video.play();
    const session = crypto.randomUUID();
    while (id === generation && media.active) await detect(video, id, session);
    if (id === generation) reset();
  } catch (err) { failed(id, err); }
};

async function photo(url, title) {
  const id = reset();
  el('source').textContent = title;
  el('hint').textContent = '사진을 분석하고 있습니다.';
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    if (id === generation) await detect(img, id);
  } catch (err) { failed(id, err); }
}
el('stop').onclick = reset;
el('ensemble').onchange = () => {
  reset();
  el('hint').textContent = '모델을 변경했습니다. 카메라를 시작하거나 사진을 선택하세요.';
};
el('photo').onclick = () => el('file').click();
el('file').onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  try { await photo(url, '선택한 사진'); }
  finally { URL.revokeObjectURL(url); event.target.value = ''; }
};
document.querySelectorAll('[data-sample]').forEach(button => button.onclick = () =>
  photo('samples/'+button.dataset.sample+'.jpg',button.textContent));
window.addEventListener('pagehide',reset);
document.addEventListener('visibilitychange',() => { if (document.hidden && !el('stop').hidden) reset(); });
reset();
