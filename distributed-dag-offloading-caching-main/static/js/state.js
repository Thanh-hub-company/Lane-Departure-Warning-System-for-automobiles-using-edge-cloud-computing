let currentData = null;
let playing = false;
let timer = null;
let stepInFlight = false;
let camInFlight = false;
let rightTab = 'camera';
let laneOffset = 0;

let leftBlinker = false;
let rightBlinker = false;
let driveMode = 'normal'; // 'normal' | 'merging' | 'door_open'
let egoLateralOffset = 0; // px from center lane (0 -> 96 curb)
let doorOpenProgress = 0; // 0..1
let modeAnimRaf = null;
let audioEnabled = true;
let lastBeepAt = 0;
let lastCameraDetections = null;

let camStream = null;
let audioCtx = null;
let multiVehicleSim = false;
let blackboxEvents = [];
let lastBlackboxSig = {};

function recordCriticalEvent(evt) {
  const now = Date.now();
  const sig = `${evt.source}|${evt.vehicle}|${evt.side}`;
  if (now - (lastBlackboxSig[sig] || 0) < 1200) return;
  lastBlackboxSig[sig] = now;

  const d = new Date(now);
  const ts = d.toLocaleTimeString('vi-VN', { hour12: false }) + '.' + String(d.getMilliseconds()).padStart(3, '0');
  blackboxEvents.unshift({
    time: ts,
    source: evt.source,
    vehicle: `${evt.vehicle} (${evt.side})`,
    distance_m: evt.distance_m != null ? Number(evt.distance_m).toFixed(2) : '-',
    ttc_s: evt.ttc_s != null ? Number(evt.ttc_s).toFixed(2) : 'inf',
    rsu: evt.rsu || 'On-Board Edge',
    latency_s: Number(evt.latency_s || 0).toFixed(3),
    under_3s: Number(evt.latency_s || 0) < 3.0 ? 'YES' : 'NO',
  });
  if (blackboxEvents.length > 200) blackboxEvents.length = 200;
  renderBlackboxTable();
}

function renderBlackboxTable() {
  const tbody = document.getElementById('blackboxBody');
  const cnt = document.getElementById('logCount');
  if (!tbody || !cnt) return;
  cnt.textContent = `(${blackboxEvents.length} sự kiện)`;
  if (!blackboxEvents.length) {
    tbody.innerHTML = '<tr><td colspan="8" style="color:var(--muted);text-align:center;">Chưa ghi nhận sự kiện CRITICAL.</td></tr>';
    return;
  }
  tbody.innerHTML = blackboxEvents.map(e => `
    <tr>
      <td>${e.time}</td>
      <td>${e.source}</td>
      <td><span class="badge-crit">${e.vehicle}</span></td>
      <td>${e.distance_m} m</td>
      <td>${e.ttc_s === 'inf' ? '∞' : e.ttc_s + ' s'}</td>
      <td>${e.rsu}</td>
      <td>${e.latency_s} s</td>
      <td class="${e.under_3s === 'YES' ? 'badge-ok' : 'badge-late'}">${e.under_3s}</td>
    </tr>
  `).join('');
}

function clearBlackboxLog() {
  blackboxEvents = [];
  lastBlackboxSig = {};
  renderBlackboxTable();
}

function exportBlackboxCsv() {
  if (!blackboxEvents.length) return;
  const header = ['Thoi_gian', 'Nguon', 'Phuong_tien_Huong', 'Khoang_cach_m', 'TTC_s', 'RSU', 'Do_tre_s', 'Dat_duoi_3s'];
  const rows = blackboxEvents.map(e => [
    e.time, e.source, `"${e.vehicle}"`, e.distance_m, e.ttc_s, `"${e.rsu}"`, e.latency_s, e.under_3s
  ].join(','));
  const csv = '\uFEFF' + [header.join(','), ...rows].join('\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `blackbox_critical_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

function setRightTab(tab) {
  rightTab = tab;
  document.getElementById('tabCamera').classList.toggle('active', tab === 'camera');
  document.getElementById('tabMap').classList.toggle('active', tab === 'map');
  document.getElementById('tabDag').classList.toggle('active', tab === 'dag');

  document.getElementById('cameraPane').style.display = tab === 'camera' ? 'flex' : 'none';
  document.getElementById('mapCanvas').style.display = tab === 'map' ? 'block' : 'none';
  document.getElementById('dagPane').style.display = tab === 'dag' ? 'flex' : 'none';
  if (tab === 'map') drawMap(getFocusId());
  else if (tab === 'dag' && currentData) renderDagAndAlerts(getFocusId());
}

function animateDriveModeTransition() {
  if (modeAnimRaf) cancelAnimationFrame(modeAnimRaf);
  const step = () => {
    const targetOffset = driveMode === 'door_open' ? 86 : 0;
    const diff = targetOffset - egoLateralOffset;
    if (Math.abs(diff) > 0.8) {
      egoLateralOffset += diff * 0.14;
    } else {
      egoLateralOffset = targetOffset;
    }
    const targetDoor = (driveMode === 'door_open' && egoLateralOffset >= 78) ? 1 : 0;
    const dDiff = targetDoor - doorOpenProgress;
    if (Math.abs(dDiff) > 0.02) {
      doorOpenProgress += dDiff * 0.20;
    } else {
      doorOpenProgress = targetDoor;
    }
    if (driveMode === 'merging' && egoLateralOffset <= 2) {
      driveMode = 'normal';
      leftBlinker = false;
      document.getElementById('leftBlinkBtn').classList.remove('on');
    }
    if (currentData) drawTeslaView(getFocusId());
    if (Math.abs(targetOffset - egoLateralOffset) > 0.8 || Math.abs(targetDoor - doorOpenProgress) > 0.02) {
      modeAnimRaf = requestAnimationFrame(step);
    } else {
      modeAnimRaf = null;
    }
  };
  modeAnimRaf = requestAnimationFrame(step);
}

function setDriveMode(mode) {
  const wasParkedOrDoor = (driveMode === 'door_open' || egoLateralOffset > 15);
  driveMode = (mode === 'normal' && wasParkedOrDoor) ? 'merging' : mode;
  const driveBtn = document.getElementById('modeDriveBtn');
  const doorBtn = document.getElementById('modeDoorBtn');
  if (driveBtn) driveBtn.className = 'mode-btn' + (driveMode !== 'door_open' ? ' active' : '');
  if (doorBtn) doorBtn.className = 'mode-btn' + (driveMode === 'door_open' ? ' door-active' : '');
  const velEl = document.getElementById('velocity');
  if (driveMode === 'door_open') {
    if (velEl) velEl.value = '0';
    rightBlinker = true;
    leftBlinker = false;
    document.getElementById('rightBlinkBtn').classList.add('on');
    document.getElementById('leftBlinkBtn').classList.remove('on');
  } else if (driveMode === 'merging') {
    if (velEl && parseFloat(velEl.value || '0') < 10) velEl.value = '35';
    leftBlinker = true;
    rightBlinker = false;
    document.getElementById('leftBlinkBtn').classList.add('on');
    document.getElementById('rightBlinkBtn').classList.remove('on');
  } else {
    if (velEl && parseFloat(velEl.value || '0') < 10) velEl.value = '50';
  }
  render();
  animateDriveModeTransition();
}

function toggleBlinker(side) {
  if (side === 'left') {
    leftBlinker = !leftBlinker;
    if (leftBlinker) rightBlinker = false;
  } else {
    rightBlinker = !rightBlinker;
    if (rightBlinker) leftBlinker = false;
  }
  document.getElementById('leftBlinkBtn').classList.toggle('on', leftBlinker);
  document.getElementById('rightBlinkBtn').classList.toggle('on', rightBlinker);
  render();
}

function toggleAudio() {
  audioEnabled = !audioEnabled;
  document.getElementById('audioBtn').textContent = audioEnabled ? '🔊 Âm báo: Bật' : '🔇 Âm báo: Tắt';
}

function playWarningBeep(isCritical) {
  if (!audioEnabled) return;
  const now = Date.now();
  if (now - lastBeepAt < (isCritical ? 450 : 1200)) return;
  lastBeepAt = now;
  try {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioCtx.state === 'suspended') {
      audioCtx.resume().catch(() => {});
    }
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = isCritical ? 'square' : 'sine';
    osc.frequency.value = isCritical ? 980 : 620;
    gain.gain.value = 0.08;
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + (isCritical ? 0.16 : 0.10));
  } catch (e) {}
}

function getFocusId() {
  return parseInt(document.getElementById('focus_vehicle').value || '0', 10);
}

async function fetchState() {
  const res = await fetch('/api/state');
  currentData = await res.json();
  syncVehicleSelector();
  render();
}

async function applyConfig() {
  stopPlay();
  lastCameraDetections = null;
  const body = {
    alg: document.getElementById('alg').value,
    n_users: parseInt(document.getElementById('n_users').value, 10),
    velocity: parseFloat(document.getElementById('velocity').value),
    rsu_coverage_radius: parseFloat(document.getElementById('rsu_radius').value),
    early_exit_enabled: true,
  };
  const res = await fetch('/api/init', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
  });
  currentData = await res.json();
  syncVehicleSelector();
  render();
}

async function stepOnce() {
  if (stepInFlight) return;
  stepInFlight = true;
  const ctrl = new AbortController();
  const tid = setTimeout(() => ctrl.abort(), 8000);
  try {
    const res = await fetch('/api/step', { method: 'POST', signal: ctrl.signal });
    if (!res.ok) return;
    currentData = await res.json();
    render();
  } catch (e) {
  } finally {
    clearTimeout(tid);
    stepInFlight = false;
  }
}

function togglePlay() {
  if (playing) { stopPlay(); }
  else {
    playing = true;
    document.getElementById('playBtn').textContent = 'Tạm dừng';
    document.getElementById('playBtn').className = 'btn orange';
    timer = setInterval(stepOnce, 180);
  }
}

function stopPlay() {
  playing = false;
  clearInterval(timer);
  document.getElementById('playBtn').textContent = 'Chạy Auto';
  document.getElementById('playBtn').className = 'btn green';
  multiVehicleSim = false;
  const mb = document.getElementById('multiSimBtn');
  if (mb) {
    mb.textContent = '🚘 Mô phỏng nhiều xe';
    mb.className = 'btn';
  }
}

async function toggleMultiVehicleSim() {
  const mb = document.getElementById('multiSimBtn');
  if (multiVehicleSim) {
    stopPlay();
    render();
    return;
  }
  const nEl = document.getElementById('n_users');
  if (nEl) nEl.value = '4';
  const velEl = document.getElementById('velocity');
  if (velEl && parseFloat(velEl.value || '0') < 10) velEl.value = '50';
  await applyConfig();
  multiVehicleSim = true;
  if (mb) {
    mb.textContent = '⏹ Dừng nhiều xe (4)';
    mb.className = 'btn orange';
  }
  setRightTab('map');
  if (!playing) togglePlay();
}

function syncVehicleSelector() {
  const sel = document.getElementById('focus_vehicle');
  const prev = sel.value || '0';
  sel.innerHTML = '';
  if (!currentData) return;
  currentData.vehicles.forEach(v => {
    const opt = document.createElement('option');
    opt.value = v.id;
    opt.textContent = `#${v.id}`;
    sel.appendChild(opt);
  });
  sel.value = [...sel.options].some(o => o.value === prev) ? prev : '0';
  sel.onchange = () => render();
}
