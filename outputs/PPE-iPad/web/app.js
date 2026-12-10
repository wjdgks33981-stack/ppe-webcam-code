const get = id => document.getElementById(id);
const label = { helmet: '안전모', vest: '안전조끼', worn: '착용', not_worn: '미착용', unknown: '보류' };
const parts = ['helmet', 'vest'];
const video = get('video');
const preview = get('preview');
const buffer = document.createElement('canvas');
const alerts = [];
const enoughOverlap = (a, b) => {
  const intersection = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
    Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const area = box => (box[2] - box[0]) * (box[3] - box[1]);
  return intersection / (area(a) + area(b) - intersection) >= 0.35;
};
let stream, controller, audio;
let soundEnabled = false;
let job = 0;
let previous = [];
let liveAlert = false;
let clearCount = 0;

function tone() {
  if (!soundEnabled || audio?.state !== 'running') return false;
  for (const [offset, frequency] of [[0, 740], [0.20, 1020], [0.40, 740]]) {
    const start = audio.currentTime + offset;
    const oscillator = audio.createOscillator();
    const gain = audio.createGain();
    oscillator.frequency.value = frequency;
    gain.gain.setValueAtTime(0.001, start);
    gain.gain.exponentialRampToValueAtTime(0.25, start + 0.018);
    gain.gain.exponentialRampToValueAtTime(0.001, start + 0.15);
    oscillator.connect(gain).connect(audio.destination);
    oscillator.start(start);
    oscillator.stop(start + 0.16);
  }
  return true;
}

get('sound').addEventListener('click', async () => {
  if (soundEnabled) {
    soundEnabled = false;
    get('sound').textContent = '경고음 켜기';
    return;
  }
  try {
    const AudioClass = window.AudioContext || window.webkitAudioContext;
    audio ??= new AudioClass();
    await audio.resume();
    soundEnabled = audio.state === 'running';
    get('sound').textContent = soundEnabled ? '경고음 끄기' : '경고음 켜기';
    get('hint').textContent = tone() ? '시험음을 재생했습니다.' : '기기 음량을 확인하고 다시 눌러 주세요.';
  } catch {
    get('hint').textContent = '이 브라우저에서 경고음을 시작하지 못했습니다.';
  }
});

function banner(title, detail, type = '') {
  get('result').textContent = title;
  get('detail').textContent = detail;
  get('banner').className = `banner ${type}`;
}

function resetLive() {
  previous = [];
  liveAlert = false;
  clearCount = 0;
}

function cancel() {
  job++;
  controller?.abort();
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  video.hidden = true;
  preview.hidden = true;
  get('empty').hidden = false;
  get('camera').disabled = !navigator.mediaDevices?.getUserMedia;
  get('stop').hidden = true;
  get('timing').textContent = '';
  get('people').replaceChildren();
  get('environment').textContent = '—';
  resetLive();
  return job;
}

function stopCamera() {
  cancel();
  get('source').textContent = '촬영 화면';
  banner('분석 대기', '촬영하거나 예시를 선택하세요.');
}

function draw(frame, destination) {
  const width = frame.videoWidth || frame.naturalWidth || frame.width;
  const height = frame.videoHeight || frame.naturalHeight || frame.height;
  if (width < 1 || height < 1) throw new Error('영상이나 사진을 읽지 못했습니다.');
  const scale = Math.min(1, 1280 / Math.max(width, height));
  destination.width = Math.round(width * scale);
  destination.height = Math.round(height * scale);
  destination.getContext('2d').drawImage(frame, 0, 0, destination.width, destination.height);
}

function boxes(people) {
  const context = preview.getContext('2d');
  const { width, height } = preview;
  const size = Math.max(16, Math.round(width / 45));
  context.lineWidth = Math.max(3, width / 360);
  context.font = `bold ${size}px sans-serif`;
  context.textBaseline = 'middle';
  for (const [i, person] of people.entries()) {
    const [x, y, x2, y2] = person.box.map((v, index) => v * (index % 2 === 0 ? width : height));
    const isMissing = parts.some(part => person[part].state === 'not_worn');
    const isUnclear = parts.some(part => person[part].state === 'unknown');
    const color = isMissing ? '#ff715d' : isUnclear ? '#ffe388' : '#8febce';
    context.strokeStyle = color;
    context.fillStyle = color;
    context.strokeRect(x, y, x2 - x, y2 - y);
    const top = Math.max(size * .65, y - size * .63);
    context.fillRect(x, top - size * .62, size * 1.45, size * 1.24);
    context.fillStyle = '#182825';
    context.fillText(`${i + 1}`, x + size * .45, top);
  }
}

function misses(people) {
  return people.flatMap((person, index) => parts.filter(part => person[part].state === 'not_worn')
    .map(part => ({ index, box: person.box, part })));
}

function logWarning(items, source) {
  const names = items.map(item => `작업자 ${item.index + 1} ${label[item.part]}`).join(' · ');
  const now = new Date();
  alerts.unshift({ time: now.toISOString(), source, items: names, audio: tone() });
  const element = document.createElement('li');
  const time = document.createElement('time');
  time.dateTime = now.toISOString();
  time.textContent = now.toLocaleTimeString('ko-KR', { hour12: false });
  const text = document.createElement('span');
  text.textContent = `${names} 미착용 · ${source}`;
  element.append(time, text);
  get('history').prepend(element);
  if (get('history').children.length > 100) get('history').lastElementChild.remove();
  get('no-events').hidden = true;
  get('export').disabled = false;
  get('count').textContent = String(alerts.length);
}

function render(data, source, live) {
  const { scene, people, constructionScore, elapsedMs } = data;
  get('environment').textContent = scene === 'construction' ? `공사현장 · ${Math.round(constructionScore * 100)}%`
    : scene === 'general' ? `일반환경 · ${Math.round((1 - constructionScore) * 100)}%` : '판정 보류';
  get('timing').textContent = `PC 분석 ${elapsedMs} ms`;
  get('people').replaceChildren(...people.map((person, i) => {
    const row = document.createElement('div');
    row.className = 'person';
    const name = document.createElement('strong');
    name.textContent = `작업자 ${i + 1}`;
    row.append(name);
    for (const part of parts) {
      const badge = document.createElement('span');
      const state = person[part].state;
      badge.className = `badge ${state}`;
      badge.textContent = `${label[part]} ${label[state]}`;
      row.append(badge);
    }
    return row;
  }));
  const missing = data.warning && scene === 'construction' ? misses(people) : [];
  const confirmed = live ? missing.filter(item => previous.some(last => last.part === item.part && enoughOverlap(last.box, item.box))) : missing;
  if (live) {
    previous = missing;
    clearCount = missing.length ? 0 : clearCount + 1;
    if (clearCount >= 2) liveAlert = false;
  }
  if (confirmed.length && (!live || !liveAlert)) {
    logWarning(confirmed, source);
    if (live) liveAlert = true;
  }
  if (confirmed.length) banner('보호구 미착용 경고', '안전모 또는 안전조끼 착용 상태를 확인하세요.', 'danger');
  else if (missing.length) banner('미착용 재확인 중', '다음 영상에서 같은 작업자를 다시 확인합니다.', 'pending');
  else if (scene === 'general') banner('일반환경', '공사현장으로 분류될 때 보호구를 확인합니다.');
  else if (scene === 'unknown') banner('환경 판정 보류', '주변이 더 보이도록 카메라를 움직여 주세요.', 'pending');
  else if (!people.length) banner('작업자 감지 없음', '공사현장으로 분류된 화면에서 사람을 찾지 못했습니다.');
  else if (people.some(person => parts.some(part => person[part].state === 'unknown')))
    banner('착용 판정 보류', '사람의 머리와 몸통이 잘 보이는 화면에서 다시 확인하세요.', 'pending');
  else banner('착용 확인', '감지한 작업자의 안전모와 안전조끼가 착용으로 표시됐습니다.', 'good');
  boxes(people);
}

async function analyze(frame, id, source, live) {
  draw(frame, buffer);
  const blob = await new Promise(resolve => buffer.toBlob(resolve, 'image/jpeg', 0.9));
  if (id !== job) return;
  if (!blob) throw new Error('사진 변환에 실패했습니다.');
  const request = new AbortController();
  controller = request;
  const timer = setTimeout(() => request.abort(), 12000);
  try {
    const response = await fetch('analyze', { method: 'POST', body: blob, signal: request.signal });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    if (id !== job) return;
    draw(buffer, preview);
    preview.hidden = false;
    video.hidden = !live;
    get('empty').hidden = true;
    render(result, source, live);
  } finally {
    clearTimeout(timer);
  }
}

function showError(error) {
  get('people').replaceChildren();
  get('environment').textContent = '—';
  get('timing').textContent = '';
  get('hint').textContent = error.name === 'AbortError' ? 'PC 응답 시간이 초과됐습니다.' : error.message;
  banner('분석을 완료하지 못했습니다', '카메라 권한 또는 PC 연결을 확인하세요.', 'pending');
}

get('camera').addEventListener('click', async () => {
  const id = cancel();
  get('camera').disabled = true;
  get('stop').hidden = false;
  get('source').textContent = '실시간 카메라';
  get('hint').textContent = '';
  banner('카메라 시작 중', '카메라 사용을 허용해 주세요.');
  try {
    const camera = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
    if (id !== job) { camera.getTracks().forEach(track => track.stop()); return; }
    stream = camera;
    video.srcObject = stream;
    await video.play();
    if (id !== job) return;
    video.hidden = false;
    get('empty').hidden = true;
    while (id === job && stream?.active) {
      await analyze(video, id, '실시간 카메라', true);
      await new Promise(resolve => setTimeout(resolve, 225));
    }
    if (id === job) stopCamera();
  } catch (error) {
    if (id === job) { stopCamera(); showError(error); }
  }
});

async function inspect(url, source) {
  const id = cancel();
  get('source').textContent = source;
  get('hint').textContent = '';
  banner('사진 분석 중', '환경과 보호구 상태를 확인하고 있습니다.');
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    if (id === job) await analyze(image, id, source, false);
  } catch (error) {
    if (id === job) showError(error);
  }
}

get('stop').addEventListener('click', stopCamera);
get('photo').addEventListener('click', () => get('file').click());
get('file').addEventListener('change', async event => {
  const file = event.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  await inspect(url, '촬영·선택한 사진');
  URL.revokeObjectURL(url);
  event.target.value = '';
});
window.addEventListener('pagehide', () => { if (stream) stopCamera(); });
document.addEventListener('visibilitychange', () => { if (document.hidden && stream) stopCamera(); });

get('export').addEventListener('click', () => {
  const csv = ['시각(UTC),입력,미착용,경고음 예약', ...alerts.map(event =>
    [event.time, event.source, event.items, event.audio ? '예' : '아니오']
      .map(value => `"${value.replaceAll('"', '""')}"`).join(','))].join('\r\n');
  const url = URL.createObjectURL(new Blob(['\ufeff', csv], { type: 'text/csv;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'ppe-alerts.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
});

if (!navigator.mediaDevices?.getUserMedia) {
  get('camera').disabled = true;
  get('hint').textContent = '이 주소에서는 사진으로 시험할 수 있습니다. 실시간 카메라는 HTTPS 주소를 사용하세요.';
}

fetch('status').then(response => {
  if (!response.ok) throw new Error('Offline');
  get('connection').className = 'connection online';
  get('connection').replaceChildren(document.createElement('span'), ' PC 모델 연결됨');
}).catch(() => {
  get('connection').className = 'connection offline';
  get('connection').replaceChildren(document.createElement('span'), ' PC 연결 확인 필요');
});

fetch('samples.json').then(response => response.ok ? response.json() : []).then(samples => {
  for (const item of samples) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = item.title;
    button.addEventListener('click', () => inspect(`samples/${item.file}`, item.title));
    get('samples').append(button);
  }
  if (samples.length) get('samples').parentElement.hidden = false;
}).catch(() => {});
