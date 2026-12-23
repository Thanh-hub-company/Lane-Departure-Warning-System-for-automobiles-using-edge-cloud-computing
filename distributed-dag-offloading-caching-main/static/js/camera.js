let camVideoUrl = null;
let camVideoActive = false;
let camPumpToken = 0;

function resetBackendCameraTracks() {
  fetch('/api/camera/reset', { method: 'POST' }).catch(() => {});
}

function getCameraMount() {
  const el = document.getElementById('cameraMount');
  return el ? el.value : 'dual_side';
}

function startVideoPump(video, useVideoTimestamp) {
  const myToken = ++camPumpToken;
  const offCanvas = document.createElement('canvas');
  let lastInferAt = 0;
  let lastSentTs = -1;

  const pump = async () => {
    if (myToken !== camPumpToken || (!camStream && !camVideoActive)) return;
    const nowMs = performance.now();
    const vidTsMs = useVideoTimestamp ? Math.round(video.currentTime * 1000) : null;
    const frameChanged = !useVideoTimestamp || (!video.paused && !video.ended && vidTsMs !== lastSentTs);
    if (video.readyState >= 2 && video.videoWidth && !camInFlight && frameChanged && (nowMs - lastInferAt) >= 80) {
      lastInferAt = nowMs;
      if (useVideoTimestamp) lastSentTs = vidTsMs;
      offCanvas.width = Math.min(480, video.videoWidth);
      offCanvas.height = Math.round(video.videoHeight * (offCanvas.width / video.videoWidth));
      offCanvas.getContext('2d').drawImage(video, 0, 0, offCanvas.width, offCanvas.height);
      const blob = await new Promise(resolve => offCanvas.toBlob(resolve, 'image/jpeg', 0.62));
      if (blob && myToken === camPumpToken) {
        await sendCameraFrame(blob, false, vidTsMs);
      }
    }
    if (myToken === camPumpToken && (camStream || camVideoActive)) {
      requestAnimationFrame(pump);
    }
  };
  requestAnimationFrame(pump);
}

function stopUploadedVideo(keepPreviewHidden = true) {
  camVideoActive = false;
  camPumpToken++;
  const video = document.getElementById('camVideo');
  const overlay = document.getElementById('camOverlay');
  const stopBtn = document.getElementById('vidStopBtn');
  if (stopBtn) stopBtn.style.display = 'none';
  if (!camStream) {
    video.pause();
    video.removeAttribute('src');
    video.load();
    video.controls = false;
    video.loop = false;
    video.onseeked = null;
    video.style.filter = 'none';
    if (keepPreviewHidden) {
      video.style.display = 'none';
      overlay.style.display = 'none';
      lastCameraDetections = null;
      document.getElementById('camStatus').textContent = 'Đã dừng video.';
      render();
    }
  }
  if (camVideoUrl) {
    URL.revokeObjectURL(camVideoUrl);
    camVideoUrl = null;
  }
}

function stopWebcamOnly() {
  if (!camStream) return;
  camStream.getTracks().forEach(t => t.stop());
  camStream = null;
  camPumpToken++;
  const btn = document.getElementById('camBtn');
  btn.textContent = 'Bật Camera Xe';
  btn.className = 'btn green';
}

async function toggleWebcam() {
  const btn = document.getElementById('camBtn');
  const video = document.getElementById('camVideo');
  const overlay = document.getElementById('camOverlay');
  const imgEl = document.getElementById('camAnnotated');
  if (camStream) {
    stopWebcamOnly();
    video.srcObject = null;
    video.style.filter = 'none';
    video.style.display = 'none';
    overlay.style.display = 'none';
    lastCameraDetections = null;
    document.getElementById('camStatus').textContent = 'Đã tắt camera.';
    render();
    return;
  }
  if (camVideoActive) stopUploadedVideo(false);
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } } });
    resetBackendCameraTracks();
    video.controls = false;
    video.loop = false;
    video.onseeked = null;
    video.srcObject = camStream;
    await video.play();
    document.getElementById('camPlaceholder').style.display = 'none';
    imgEl.style.display = 'none';
    video.style.display = 'block';
    overlay.style.display = 'block';
    btn.textContent = 'Tắt Camera';
    btn.className = 'btn orange';
    document.getElementById('camStatus').textContent = 'Camera Live + AI S2/S4...';
    startVideoPump(video, false);
  } catch (err) {
    document.getElementById('camStatus').textContent = 'Không truy cập được camera: ' + err.message;
  }
}

async function handleVideoUpload(ev) {
  const file = ev.target.files[0];
  ev.target.value = '';
  if (!file) return;
  if (camStream) stopWebcamOnly();
  stopUploadedVideo(false);

  const video = document.getElementById('camVideo');
  const overlay = document.getElementById('camOverlay');
  const imgEl = document.getElementById('camAnnotated');
  const stopBtn = document.getElementById('vidStopBtn');

  camVideoUrl = URL.createObjectURL(file);
  camVideoActive = true;
  lastCameraDetections = null;
  resetBackendCameraTracks();

  video.srcObject = null;
  video.src = camVideoUrl;
  video.controls = true;
  video.loop = true;
  video.muted = true;
  video.style.filter = 'none';
  video.onseeked = () => {
    resetBackendCameraTracks();
  };

  document.getElementById('camPlaceholder').style.display = 'none';
  imgEl.style.display = 'none';
  video.style.display = 'block';
  overlay.style.display = 'block';
  if (stopBtn) stopBtn.style.display = 'inline-block';
  document.getElementById('camStatus').textContent = `Đang phát video: ${file.name} (AI S2/S4)...`;

  try {
    await video.play();
  } catch (err) {
    document.getElementById('camStatus').textContent = `Đã tải ${file.name} — bấm Play để bắt đầu quét.`;
  }
  startVideoPump(video, true);
}

function getRenderedVideoRect(video, overlayRect) {
  const vw = video.videoWidth || overlayRect.width;
  const vh = video.videoHeight || overlayRect.height;
  const cw = overlayRect.width;
  const ch = overlayRect.height;
  const videoAR = vw / Math.max(1, vh);
  const boxAR = cw / Math.max(1, ch);
  let drawW, drawH, ox, oy;
  if (videoAR > boxAR) {
    drawW = cw;
    drawH = cw / videoAR;
    ox = 0;
    oy = (ch - drawH) / 2;
  } else {
    drawH = ch;
    drawW = ch * videoAR;
    ox = (cw - drawW) / 2;
    oy = 0;
  }
  return { ox, oy, drawW, drawH };
}

function drawCameraOverlay(targets) {
  const overlay = document.getElementById('camOverlay');
  const video = document.getElementById('camVideo');
  const rect = overlay.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  overlay.width = rect.width;
  overlay.height = rect.height;
  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  // Compute exact rendered video area inside object-fit: contain box so boxes align on 16:9 / 9:16 / 4:3 videos
  const { ox, oy, drawW: w, drawH: h } = getRenderedVideoRect(video, rect);
  const mount = getCameraMount();
  const yTop = oy + 0.38 * h, yBot = oy + h;

  if (mount === 'dual_side') {
    const midX = ox + 0.5 * w;
    const hasWarnLeft = targets.some(d => d.s4_warning === 'YES' && d.side === 'Trái');
    const hasWarnRight = targets.some(d => d.s4_warning === 'YES' && d.side === 'Phải');
    ctx.save();
    ctx.fillStyle = hasWarnLeft ? 'rgba(239, 68, 68, 0.14)' : 'rgba(56, 189, 248, 0.06)';
    ctx.fillRect(ox, oy, 0.5 * w, h);
    ctx.fillStyle = hasWarnRight ? 'rgba(239, 68, 68, 0.14)' : 'rgba(249, 115, 22, 0.06)';
    ctx.fillRect(midX, oy, 0.5 * w, h);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(midX, oy); ctx.lineTo(midX, oy + h); ctx.stroke();
    ctx.font = 'bold 11px sans-serif';
    ctx.textAlign = 'left';
    ctx.fillStyle = hasWarnLeft ? '#fecaca' : '#bae6fd';
    ctx.fillText('CAM TRÁI - LEFT', ox + 8, oy + 18);
    ctx.fillStyle = hasWarnRight ? '#fecaca' : '#fed7aa';
    ctx.fillText('CAM PHẢI - RIGHT', midX + 8, oy + 18);
    ctx.restore();
  } else {
    const isLeftSide = mount === 'left_side';
    const hasWarnSide = targets.some(d => d.s4_warning === 'YES' && (isLeftSide ? d.side === 'Trái' : d.side === 'Phải'));

    ctx.save();
    const topLeftX = isLeftSide ? ox + 0.12 * w : ox + 0.28 * w;
    const topRightX = isLeftSide ? ox + 0.72 * w : ox + 0.88 * w;
    const botLeftX = isLeftSide ? ox + 0.04 * w : ox + 0.18 * w;
    const botRightX = isLeftSide ? ox + 0.82 * w : ox + 0.96 * w;

    ctx.beginPath();
    ctx.moveTo(topLeftX, yTop);
    ctx.lineTo(topRightX, yTop);
    ctx.lineTo(botRightX, yBot);
    ctx.lineTo(botLeftX, yBot);
    ctx.closePath();
    ctx.fillStyle = hasWarnSide ? 'rgba(239, 68, 68, 0.18)' : 'rgba(249, 115, 22, 0.09)';
    ctx.fill();

    ctx.strokeStyle = hasWarnSide ? 'rgba(239, 68, 68, 0.80)' : 'rgba(249, 115, 22, 0.65)';
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 6]);
    ctx.beginPath();
    ctx.moveTo(topLeftX, yTop);
    ctx.lineTo(botLeftX, yBot);
    ctx.moveTo(topRightX, yTop);
    ctx.lineTo(botRightX, yBot);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = '600 11px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = hasWarnSide ? '#fecaca' : 'rgba(253, 186, 116, 0.92)';
    ctx.fillText(
      isLeftSide ? 'Cam Hông Trái (Cửa → Đuôi xe)' : 'Cam Hông Phải (Cửa → Đuôi xe)',
      ox + 0.5 * w,
      Math.max(oy + 14, yTop - 6)
    );
    ctx.restore();
  }

  const placedLabels = [];
  targets.forEach(d => {
    if (!d.norm_bbox) return;
    const [nx1, ny1, nx2, ny2] = d.norm_bbox;
    const x = ox + nx1 * w, y = oy + ny1 * h;
    const bw = (nx2 - nx1) * w, bh = (ny2 - ny1) * h;
    ctx.strokeStyle = d.alert_level === 'CRITICAL' ? '#ef4444' : (d.alert_level === 'WARNING' ? '#f97316' : 'rgba(34, 197, 94, 0.55)');
    ctx.lineWidth = d.s4_warning === 'YES' ? 2.5 : 1.3;
    ctx.strokeRect(x, y, bw, bh);
    if (d.s4_warning === 'YES') {
      const txt = `${d.label} ${Math.round(d.confidence * 100)}% • ${d.distance_m}m`;
      ctx.font = 'bold 11px sans-serif';
      const lw = Math.max(115, ctx.measureText(txt).width + 10);
      const lh = 20;
      const lx = Math.max(ox + 2, Math.min(x, ox + w - lw - 2));
      let ly = Math.max(oy + 24, y - lh);
      for (let k = 0; k < 10; k++) {
        const hit = placedLabels.some(r => !(lx + lw <= r.x || lx >= r.x + r.w || ly + lh <= r.y || ly >= r.y + r.h));
        if (!hit) break;
        ly = (ly - (lh + 3) >= oy + 24) ? (ly - (lh + 3)) : (ly + lh + 3);
      }
      placedLabels.push({ x: lx, y: ly, w: lw, h: lh });
      ctx.fillStyle = d.alert_level === 'CRITICAL' ? 'rgba(239, 68, 68, 0.90)' : 'rgba(249, 115, 22, 0.90)';
      ctx.fillRect(lx, ly, lw, lh);
      ctx.fillStyle = '#fff';
      ctx.fillText(txt, lx + 5, ly + 14);
    }
  });
}

function handleImageUpload(ev) {
  const file = ev.target.files[0];
  ev.target.value = '';
  if (!file) return;
  if (camStream) stopWebcamOnly();
  if (camVideoActive) stopUploadedVideo(false);
  camInFlight = false;
  document.getElementById('camStatus').textContent = `Đang xử lý ảnh: ${file.name}...`;
  // Resize large images (e.g. Gemini 2K/4K PNG/WebP) to JPEG <= 960px and send as fast binary
  const img = new Image();
  const objUrl = URL.createObjectURL(file);
  img.onload = () => {
    URL.revokeObjectURL(objUrl);
    const maxDim = 640;
    const scale = Math.min(1, maxDim / Math.max(img.width || 1, img.height || 1));
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(img.width * scale));
    c.height = Math.max(1, Math.round(img.height * scale));
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
    c.toBlob(async (blob) => {
      await sendCameraFrame(blob || file, true, null);
    }, 'image/jpeg', 0.80);
  };
  img.onerror = async () => {
    URL.revokeObjectURL(objUrl);
    await sendCameraFrame(file, true, null);
  };
  img.src = objUrl;
}

async function sendCameraFrame(payload, returnImage = true, frameTsMs = null) {
  if (camInFlight) return;
  camInFlight = true;
  const ctrl = new AbortController();
  const tid = setTimeout(() => ctrl.abort(), returnImage ? 20000 : 5000);
  try {
    const egoSpeed = parseFloat(document.getElementById('velocity').value || '50');
    const mount = getCameraMount();
    let res;
    if (payload instanceof Blob) {
      const params = {
        ego_speed_kmh: String(egoSpeed),
        left_blinker: String(leftBlinker),
        right_blinker: String(rightBlinker),
        drive_mode: driveMode,
        return_image: String(returnImage),
        camera_mount: mount,
      };
      if (frameTsMs !== null && frameTsMs !== undefined) params.frame_ts_ms = String(frameTsMs);
      const qs = new URLSearchParams(params);
      res = await fetch(`/api/camera/detect_bin?${qs.toString()}`, {
        method: 'POST',
        headers: {'Content-Type': 'application/octet-stream'},
        signal: ctrl.signal,
        body: payload,
      });
    } else {
      res = await fetch('/api/camera/detect', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        signal: ctrl.signal,
        body: JSON.stringify({
          image_base64: payload,
          ego_speed_kmh: egoSpeed,
          left_blinker: leftBlinker,
          right_blinker: rightBlinker,
          drive_mode: driveMode,
          return_image: returnImage,
          camera_mount: mount,
          frame_ts_ms: frameTsMs,
        })
      });
    }
    if (!res.ok) {
      if (returnImage) {
        document.getElementById('camStatus').textContent = `Lỗi server HTTP ${res.status} khi xử lý ảnh.`;
      }
      return;
    }
    const data = await res.json();
    if (!data.ok) {
      document.getElementById('camStatus').textContent = data.error || 'Lỗi xử lý ảnh';
      return;
    }
    document.getElementById('camPlaceholder').style.display = 'none';
    if (returnImage && data.annotated_image) {
      document.getElementById('camVideo').style.display = 'none';
      document.getElementById('camOverlay').style.display = 'none';
      const imgEl = document.getElementById('camAnnotated');
      imgEl.src = data.annotated_image;
      imgEl.style.display = 'block';
    }
    document.getElementById('camStatus').textContent = `${data.backend} | Môi trường: ${data.env_condition || 'Bình thường'} | ${data.pipeline_ms || data.inference_ms} ms`;

    // Áp dụng bộ lọc tăng sáng / làm nét GPU dịu mắt trực tiếp lên video live
    if (!returnImage) {
      const env = data.env_condition || '';
      const filters = [];
      if (env.includes('Ban đêm')) filters.push('brightness(1.85) contrast(1.22)');
      else if (env.includes('Thiếu sáng')) filters.push('brightness(1.35) contrast(1.15)');
      else if (env.includes('Mưa/Mù')) filters.push('contrast(1.25) saturate(1.10)');
      if (env.includes('Cam mờ')) filters.push('url(#gpuSharpen) contrast(1.08)');
      document.getElementById('camVideo').style.filter = filters.join(' ') || 'none';
    }

    const targets = data.fused_targets || data.detections || [];
    lastCameraDetections = targets;
    if (data.suggested_drive_mode === 'door_open' && driveMode !== 'door_open') {
      setDriveMode('door_open');
    }
    if (!returnImage) drawCameraOverlay(targets);
    if (returnImage) render();
    else {
      drawTeslaView(getFocusId());
      renderAlertStrip(getFocusId());
    }

    const detLines = targets.length
      ? targets.map(d => {
          const ttcTxt = d.ttc_s !== null && d.ttc_s !== undefined
            ? `TTC ${d.ttc_s}s`
            : (d.velocity_estimated ? 'Chưa có vận tốc radar' : 'Không tiến lại gần');
          const lvl = d.alert_level || (d.s4_warning === 'YES' ? 'WARNING' : 'SAFE');
          const badge = lvl === 'CRITICAL'
            ? '<span style="color:var(--red);font-weight:700">[KHẨN CẤP]</span>'
            : (lvl === 'WARNING'
              ? '<span style="color:var(--orange);font-weight:700">[CẢNH BÁO]</span>'
              : '<span style="color:var(--green);font-weight:700">[AN TOÀN]</span>');
          return `• ${badge} <strong>${d.label}</strong> (${Math.round(d.confidence * 100)}%) | ${d.side} | ~${d.distance_m || '?'}m | ${ttcTxt} | Risk ${d.ai_risk_pct || 0}%`;
        }).join('<br/>')
      : 'Không phát hiện phương tiện trong vùng giám sát.';

    const warnTargets = targets.filter(d => d.s4_warning === undefined || d.s4_warning === 'YES');
    const dirs = [];
    if (warnTargets.some(d => d.side === 'Trước' || d.side === 'Trực diện')) dirs.push('TRƯỚC');
    if (warnTargets.some(d => d.side === 'Trái')) dirs.push('TRÁI');
    if (warnTargets.some(d => d.side === 'Phải')) dirs.push('PHẢI');
    if (warnTargets.some(d => d.side === 'Sau')) dirs.push('SAU');
    const dirText = dirs.length ? `CẢNH BÁO: ${dirs.join(' • ')}` : '4 HƯỚNG AN TOÀN';

    const level = data.overall_level || (dirs.length ? 'WARNING' : 'SAFE');
    const warnColor = level === 'CRITICAL' ? 'var(--red)' : (level === 'WARNING' ? 'var(--orange)' : 'var(--green)');
    if (level === 'CRITICAL' || level === 'WARNING') playWarningBeep(level === 'CRITICAL');
    if (level === 'CRITICAL' && targets.length) {
      const topT = targets.find(t => t.alert_level === 'CRITICAL') || targets[0];
      recordCriticalEvent({
        source: 'Camera AI',
        vehicle: topT.label || 'Xe',
        side: topT.side || 'Trực diện',
        distance_m: topT.distance_m,
        ttc_s: topT.ttc_s,
        rsu: data.edge_server || 'On-Board Edge',
        latency_s: data.total_e2e_s != null ? data.total_e2e_s : ((data.pipeline_ms || data.inference_ms || 0) / 1000.0),
      });
    }

    const ttcTop = data.top_ttc_s !== null && data.top_ttc_s !== undefined ? `${data.top_ttc_s} s` : '∞';
    document.getElementById('camResultBox').innerHTML = `
      <div style="font-size:15px;font-weight:800;color:${warnColor};margin-bottom:6px;">
        ${dirText}
      </div>
      <div>Xử lý tại: <strong>${data.edge_server}</strong> (${data.s4_mode || 'Hybrid'})</div>
      <div>TTC: <strong>${ttcTop}</strong> | AI Risk: <strong>${data.top_ai_risk_pct || 0}%</strong></div>
      <div>Pipeline AI (S2+S4): <strong>${data.pipeline_ms || data.inference_ms} ms</strong> | Tổng E2E: <strong style="color:${data.total_e2e_s < 3 ? 'var(--green)' : 'var(--red)'}">${data.total_e2e_s} s</strong></div>
      <hr style="border-color:var(--border);margin:8px 0;"/>
      <div><strong>Phương tiện phát hiện:</strong><br/>${detLines}</div>
    `;
  } catch (e) {
    if (returnImage) {
      document.getElementById('camStatus').textContent = `Không xử lý được ảnh: ${e && e.name === 'AbortError' ? 'Quá thời gian chờ (timeout)' : (e && e.message ? e.message : 'Lỗi kết nối')}`;
    }
  } finally {
    clearTimeout(tid);
    camInFlight = false;
  }
}

fetchState();
