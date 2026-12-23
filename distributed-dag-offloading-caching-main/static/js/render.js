function render() {
  if (!currentData) return;
  const focusId = getFocusId();
  drawTeslaView(focusId);
  if (rightTab === 'map') drawMap(focusId);
  renderDagAndAlerts(focusId);
  renderKPIs();
}

function drawTeslaView(focusId) {
  const canvas = document.getElementById('teslaCanvas');
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const fv = currentData.vehicles.find(v => v.id === focusId) || currentData.vehicles[0];
  if (!fv) return;

  // Merge live camera detections if user just ran Camera AI, otherwise use Radar simulation detections
  const rawDetections = (lastCameraDetections !== null) ? lastCameraDetections : (fv.radar_detections || []);
  const detections = rawDetections.filter(d => d.s4_warning === undefined || d.s4_warning === 'YES');
  const leftDanger = detections.some(d => d.side === 'Trái');
  const rightDanger = detections.some(d => d.side === 'Phải');
  const frontDanger = detections.some(d => d.side === 'Trước' || d.side === 'Trực diện');
  const rearDanger = detections.some(d => d.side === 'Sau');
  const hasDanger = detections.length > 0 && (currentData.ran_step || lastCameraDetections !== null);
  const criticalConflict = (leftBlinker && leftDanger) || (rightBlinker && rightDanger);

  const bgGrad = ctx.createLinearGradient(0, 0, 0, h);
  bgGrad.addColorStop(0, '#070b14');
  bgGrad.addColorStop(1, '#111827');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, w, h);

  // 3-lane 3D perspective road
  const roadTopW = 140, roadBotW = 360, topY = 85, botY = h, cx = w / 2;
  ctx.beginPath();
  ctx.moveTo(cx - roadTopW / 2, topY);
  ctx.lineTo(cx + roadTopW / 2, topY);
  ctx.lineTo(cx + roadBotW / 2, botY);
  ctx.lineTo(cx - roadBotW / 2, botY);
  ctx.closePath();
  ctx.fillStyle = '#151e2e';
  ctx.fill();

  // Road outer borders (glow red if blind spot occupied)
  ctx.lineWidth = leftDanger ? 4.5 : 2;
  ctx.strokeStyle = leftDanger ? '#ef4444' : '#475569';
  ctx.beginPath(); ctx.moveTo(cx - roadTopW / 2, topY); ctx.lineTo(cx - roadBotW / 2, botY); ctx.stroke();

  ctx.lineWidth = rightDanger ? 4.5 : 2;
  ctx.strokeStyle = rightDanger ? '#ef4444' : '#475569';
  ctx.beginPath(); ctx.moveTo(cx + roadTopW / 2, topY); ctx.lineTo(cx + roadBotW / 2, botY); ctx.stroke();

  // Right parking shoulder / curb (lề đỗ xe sát vỉa hè)
  ctx.beginPath();
  ctx.moveTo(cx + roadTopW / 2, topY);
  ctx.lineTo(cx + roadTopW / 2 + 24, topY);
  ctx.lineTo(cx + roadBotW / 2 + 54, botY);
  ctx.lineTo(cx + roadBotW / 2, botY);
  ctx.closePath();
  ctx.fillStyle = '#0d1523';
  ctx.fill();

  // Animated lane dividers (stop scrolling once parked with door open)
  const latOff = (typeof egoLateralOffset !== 'undefined') ? egoLateralOffset : 0;
  const doorProg = (typeof doorOpenProgress !== 'undefined') ? doorOpenProgress : 0;
  if (driveMode !== 'door_open' || latOff < 78) {
    laneOffset = (laneOffset + Math.max(3, fv.velocity_kmh * 0.2)) % 36;
  }
  [-1 / 6, 1 / 6].forEach(frac => {
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.35)';
    ctx.lineWidth = 2;
    ctx.setLineDash([18, 18]);
    ctx.lineDashOffset = -laneOffset;
    ctx.beginPath(); ctx.moveTo(cx + roadTopW * frac, topY); ctx.lineTo(cx + roadBotW * frac, botY); ctx.stroke();
  });
  ctx.setLineDash([]);

  // Ego car smoothly pulls into right curb/inner lane to park before opening door
  const egoX = cx + latOff;
  const egoY = h * 0.56, egoW = 46, egoH = 84;
  // Side camera & radar blind-spot corridors: two parallel zones along left & right flanks from front doors back past rear bumper
  const doorHingeY = egoY - 14;
  const zoneBottomY = egoY + egoH / 2 + 54;
  [-1, 1].forEach(side => {
    const isSideDanger = (side === -1 && leftDanger) || (side === 1 && rightDanger);
    const isDoorFocus = (driveMode === 'door_open' && side === -1);
    const innerX = egoX + side * (egoW / 2 + 3);
    const outerTopX = innerX + side * (isDoorFocus ? 42 : 34);
    const outerBotX = innerX + side * (isDoorFocus ? 48 : 38);

    ctx.beginPath();
    ctx.moveTo(innerX, doorHingeY);
    ctx.lineTo(outerTopX, doorHingeY + 6);
    ctx.lineTo(outerBotX, zoneBottomY);
    ctx.lineTo(innerX, zoneBottomY);
    ctx.closePath();
    ctx.fillStyle = isSideDanger ? 'rgba(239, 68, 68, 0.28)' : (isDoorFocus ? 'rgba(249, 115, 22, 0.16)' : 'rgba(56, 189, 248, 0.12)');
    ctx.fill();
    ctx.strokeStyle = isSideDanger ? 'rgba(239, 68, 68, 0.90)' : (isDoorFocus ? 'rgba(249, 115, 22, 0.70)' : 'rgba(56, 189, 248, 0.42)');
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Side mirror camera/sensor dot at front door hinge
    ctx.fillStyle = isSideDanger ? '#ef4444' : '#38bdf8';
    ctx.beginPath();
    ctx.arc(egoX + side * (egoW / 2 + 1), doorHingeY, 3, 0, Math.PI * 2);
    ctx.fill();
  });

  // Merging trajectory arrow when Lái ra làn is active
  if (driveMode === 'merging') {
    ctx.save();
    ctx.strokeStyle = leftDanger ? '#ef4444' : '#38bdf8';
    ctx.lineWidth = 2.5;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(egoX, egoY - egoH / 2);
    ctx.quadraticCurveTo(egoX - 16, egoY - egoH / 2 - 42, cx, egoY - egoH / 2 - 75);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
  }

  // Headlight beam
  const headGrad = ctx.createLinearGradient(egoX, egoY - egoH / 2, egoX, egoY - egoH / 2 - 90);
  headGrad.addColorStop(0, 'rgba(56, 189, 248, 0.25)');
  headGrad.addColorStop(1, 'rgba(56, 189, 248, 0)');
  ctx.fillStyle = headGrad;
  ctx.beginPath();
  ctx.moveTo(egoX - 18, egoY - egoH / 2);
  ctx.lineTo(egoX + 18, egoY - egoH / 2);
  ctx.lineTo(egoX + 46, egoY - egoH / 2 - 90);
  ctx.lineTo(egoX - 46, egoY - egoH / 2 - 90);
  ctx.closePath();
  ctx.fill();

  // Ego car body
  ctx.fillStyle = '#e2e8f0';
  ctx.beginPath(); ctx.roundRect(egoX - egoW / 2, egoY - egoH / 2, egoW, egoH, 12); ctx.fill();
  ctx.fillStyle = '#0f172a';
  ctx.beginPath(); ctx.roundRect(egoX - egoW / 2 + 6, egoY - egoH / 2 + 16, egoW - 12, egoH - 32, 7); ctx.fill();
  ctx.strokeStyle = criticalConflict ? '#ef4444' : (hasDanger ? '#f97316' : '#38bdf8');
  ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.roundRect(egoX - egoW / 2 - 2, egoY - egoH / 2 - 2, egoW + 4, egoH + 4, 13); ctx.stroke();

  // Open driver door swing arc & door panel + red tail/hazard brake lights when parked next to curb
  if (doorProg > 0.02) {
    const hingeX = egoX - egoW / 2;
    const hingeY = egoY - 12;
    const doorLen = 28;
    const angle = 0.62 * doorProg;
    ctx.save();
    // Red tail/hazard lights on rear corners like real parked car
    ctx.fillStyle = '#ef4444';
    ctx.fillRect(egoX - egoW / 2 + 4, egoY + egoH / 2 - 4, 10, 4);
    ctx.fillRect(egoX + egoW / 2 - 14, egoY + egoH / 2 - 4, 10, 4);
    // Driver door opening toward adjacent lane
    ctx.strokeStyle = leftDanger ? '#ef4444' : '#f97316';
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(hingeX, hingeY);
    ctx.lineTo(hingeX - doorLen * Math.sin(angle), hingeY + doorLen * Math.cos(angle));
    ctx.stroke();
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.arc(hingeX, hingeY, doorLen, Math.PI * 0.5, Math.PI * 0.5 + angle);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
  }

  // 4 Đèn LED cảnh báo cố định quanh thân xe (không nhấp nháy gây mỏi mắt): Trước / Sau / Trái / Phải
  if (hasDanger) {
    ctx.lineWidth = 5;
    if (frontDanger) {
      ctx.strokeStyle = '#ef4444';
      ctx.beginPath(); ctx.moveTo(egoX - egoW / 2 + 4, egoY - egoH / 2 - 8); ctx.lineTo(egoX + egoW / 2 - 4, egoY - egoH / 2 - 8); ctx.stroke();
    }
    if (rearDanger) {
      ctx.strokeStyle = '#ef4444';
      ctx.beginPath(); ctx.moveTo(egoX - egoW / 2 + 4, egoY + egoH / 2 + 8); ctx.lineTo(egoX + egoW / 2 - 4, egoY + egoH / 2 + 8); ctx.stroke();
    }
    if (leftDanger) {
      ctx.strokeStyle = (leftBlinker || driveMode !== 'normal') ? '#ef4444' : '#f97316';
      ctx.beginPath(); ctx.moveTo(egoX - egoW / 2 - 8, egoY - egoH / 2 + 6); ctx.lineTo(egoX - egoW / 2 - 8, egoY + egoH / 2 - 6); ctx.stroke();
    }
    if (rightDanger) {
      ctx.strokeStyle = (rightBlinker || driveMode !== 'normal') ? '#ef4444' : '#f97316';
      ctx.beginPath(); ctx.moveTo(egoX + egoW / 2 + 8, egoY - egoH / 2 + 6); ctx.lineTo(egoX + egoW / 2 + 8, egoY + egoH / 2 - 6); ctx.stroke();
    }
  }

  // Roadside RSU Signal Towers layout slots (used by multi-vehicle traffic + tower rendering)
  const allServers = currentData.servers || [];
  const leftSlots = [
    { x: 46, y: 135 }, { x: 34, y: 215 }, { x: 24, y: 300 }, { x: 18, y: 378 }
  ];
  const rightSlots = [
    { x: w - 46, y: 135 }, { x: w - 34, y: 215 }, { x: w - 24, y: 300 }, { x: w - 18, y: 378 }
  ];
  const maxShow = Math.min(allServers.length, leftSlots.length + rightSlots.length);

  // Multi-vehicle simulation (total ~4 vehicles: Ego + 3 non-overlapping cars, all sending green/blue signals to RSU servers)
  if (multiVehicleSim && lastCameraDetections === null && currentData.vehicles.length > 1) {
    const others = currentData.vehicles.filter(v => v.id !== fv.id).slice(0, 3);
    const placedCars = [{ x: egoX, y: egoY, w: egoW + 18, h: egoH + 24 }];
    // Distinct lane/vertical slots so vehicles never collide or overlap Ego
    const laneSlots = [
      { lane: -1, baseY: 135, speedMul: 1.4 },
      { lane: -1, baseY: 285, speedMul: 1.1 },
      { lane: 0,  baseY: 140, speedMul: 1.25 },
    ];
    others.forEach((ov, idx) => {
      const cfg = laneSlots[idx % laneSlots.length];
      let yPos = 108 + ((cfg.baseY - 108 + Math.round(laneOffset * cfg.speedMul * 2.2)) % 260);
      let tP = Math.max(0, Math.min(1, (yPos - topY) / (botY - topY)));
      let rW = roadTopW + (roadBotW - roadTopW) * tP;
      // If Ego is in center lane, push center-lane other car slightly ahead or to right lane
      let laneIdx = (cfg.lane === 0 && Math.abs(egoX - cx) < 25) ? 1 : cfg.lane;
      let ox = cx + laneIdx * (rW / 3);

      // Push vertically if overlapping Ego or another already-placed car
      for (let attempt = 0; attempt < 6; attempt++) {
        const overlaps = placedCars.some(c => Math.abs(ox - c.x) < 38 && Math.abs(yPos - c.y) < 68);
        if (!overlaps) break;
        yPos = 108 + ((yPos - 108 + 72) % 260);
        tP = Math.max(0, Math.min(1, (yPos - topY) / (botY - topY)));
        rW = roadTopW + (roadBotW - roadTopW) * tP;
        ox = cx + laneIdx * (rW / 3);
      }
      placedCars.push({ x: ox, y: yPos, w: 34, h: 56 });

      // Green/Blue signal line + moving data packet to its assigned RSU tower (same as Ego)
      const assignedSrv = (ov.tasks && ov.tasks.length && ov.tasks[0].assigned_server >= 0)
        ? ov.tasks[0].assigned_server
        : ov.nearest_server;
      const srvIdx = allServers.findIndex(s => s.id === assignedSrv);
      if (srvIdx >= 0 && srvIdx < maxShow) {
        const sLeft = (srvIdx % 2 === 0);
        const sSlot = sLeft ? leftSlots[Math.floor(srvIdx / 2)] : rightSlots[Math.floor(srvIdx / 2)];
        const isSpill = (assignedSrv !== ov.nearest_server);
        ctx.save();
        ctx.setLineDash([5, 3]);
        ctx.strokeStyle = isSpill ? '#f97316' : '#38bdf8';
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(ox, yPos); ctx.lineTo(sSlot.x, sSlot.y - 4); ctx.stroke();
        ctx.setLineDash([]);
        const pT = ((Date.now() + idx * 250) % 900) / 900;
        ctx.fillStyle = isSpill ? '#fb923c' : '#7dd3fc';
        ctx.beginPath();
        ctx.arc(ox + (sSlot.x - ox) * pT, yPos + ((sSlot.y - 4) - yPos) * pT, 2.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      // Draw vehicle processed identically to Ego (warning border + RSU latency badge)
      const ow = 28, oh = 50;
      const ovDanger = ov.warning === 'YES';
      ctx.save();
      ctx.fillStyle = '#cbd5e1';
      ctx.beginPath(); ctx.roundRect(ox - ow / 2, yPos - oh / 2, ow, oh, 8); ctx.fill();
      ctx.fillStyle = '#0f172a';
      ctx.beginPath(); ctx.roundRect(ox - ow / 2 + 4, yPos - oh / 2 + 10, ow - 8, oh - 20, 4); ctx.fill();
      ctx.strokeStyle = ovDanger ? '#ef4444' : '#22c55e';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.roundRect(ox - ow / 2 - 1.5, yPos - oh / 2 - 1.5, ow + 3, oh + 3, 9); ctx.stroke();
      ctx.fillStyle = ovDanger ? '#fecaca' : '#86efac';
      ctx.font = 'bold 8px sans-serif';
      ctx.textAlign = 'center';
      const ovLat = ov.finish_time ? `${ov.finish_time.toFixed(2)}s` : '';
      ctx.fillText(`#${ov.id}→S${assignedSrv} ${ovLat}`, ox, yPos - oh / 2 - 5);
      ctx.restore();
    });
    ctx.textAlign = 'left';
  }

  const sideCounts = { Trái: 0, Phải: 0, Khác: 0 };
  detections.slice(0, 4).forEach((det) => {
    const laneSign = det.side === 'Trái' ? -1 : (det.side === 'Phải' ? 1 : 0);
    const sKey = det.side === 'Trái' ? 'Trái' : (det.side === 'Phải' ? 'Phải' : 'Khác');
    const stackIdx = sideCounts[sKey]++;
    const distM = det.distance_m || 20;
    const normDist = Math.min(1, distM / 60);
    const targetY = laneSign === 0
      ? (det.side === 'Sau' ? (egoY + 88 + normDist * 55) : (egoY - 95 - normDist * 40))
      : (egoY + 12 + normDist * 75 + stackIdx * 46);
    const tProg = Math.max(0, Math.min(1, (targetY - topY) / (botY - topY)));
    const roadWAtY = roadTopW + (roadBotW - roadTopW) * tProg;
    const laneCenterX = (driveMode === 'door_open' || driveMode === 'merging')
      ? (laneSign === -1 ? cx : (laneSign === 0 ? egoX : (cx + roadWAtY / 3)))
      : (cx + laneSign * (roadWAtY / 3));
    const targetX = laneCenterX;

    const lbl = det.vehicle_type || det.label || 'Xe';
    const isBike = lbl.includes('Xe máy') || lbl.includes('Xe đạp');
    const tw = isBike ? 18 : 36;
    const th = isBike ? 38 : 64;

    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 2;
    ctx.fillStyle = 'rgba(239, 68, 68, 0.22)';
    ctx.beginPath(); ctx.roundRect(targetX - tw / 2 - 4, targetY - th / 2 - 4, tw + 8, th + 8, 8); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#fca5a5';
    ctx.beginPath(); ctx.roundRect(targetX - tw / 2, targetY - th / 2, tw, th, 6); ctx.fill();

    ctx.fillStyle = '#fef2f2';
    ctx.font = 'bold 10px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(`${lbl} ${distM}m`, targetX, targetY - th / 2 - 8);
  });
  ctx.textAlign = 'left';

  // Top HUD: Speed + Gear + RSU/Latency
  const velInput = document.getElementById('velocity');
  const liveVel = velInput ? parseFloat(velInput.value || '0') : fv.velocity_kmh;
  const shownSpeed = driveMode === 'door_open' ? 0 : Math.round(lastCameraDetections !== null ? liveVel : fv.velocity_kmh);
  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 34px sans-serif';
  ctx.fillText(`${shownSpeed}`, 16, 42);
  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px sans-serif';
  ctx.fillText('km/h', 18, 58);

  ctx.fillStyle = '#475569';
  ctx.font = 'bold 12px sans-serif';
  ctx.fillText(driveMode === 'door_open' ? 'P' : 'P R N', 76, 38);
  ctx.fillStyle = driveMode === 'door_open' ? '#f97316' : '#38bdf8';
  ctx.fillText(driveMode === 'door_open' ? 'MỞ CỬA' : (driveMode === 'merging' ? 'RA LÀN' : 'D'), driveMode === 'door_open' ? 92 : 118, 38);

  // Cloud icon in the top-center open sky space
  const cloudCx = cx + 6, cloudCy = 34;
  ctx.save();
  ctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(cloudCx - 20, cloudCy + 4, 11, Math.PI * 0.5, Math.PI * 1.5);
  ctx.arc(cloudCx - 6, cloudCy - 6, 14, Math.PI * 1.0, Math.PI * 1.95);
  ctx.arc(cloudCx + 14, cloudCy - 3, 12, Math.PI * 1.25, Math.PI * 0.35);
  ctx.arc(cloudCx + 22, cloudCy + 5, 10, Math.PI * 1.5, Math.PI * 0.5);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = '#e0f2fe';
  ctx.font = 'bold 9px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('CLOUD', cloudCx + 1, cloudCy + 6);
  ctx.restore();

  // Roadside RSU Signal Towers along left & right shoulders
  const cloudSyncMsgs = [];
  const assignedIds = new Set(
    (fv.tasks || []).map(t => t.assigned_server).filter(id => id !== undefined && id >= 0)
  );
  for (let i = 0; i < maxShow; i++) {
    const s = allServers[i];
    const isLeft = (i % 2 === 0);
    const slot = isLeft ? leftSlots[Math.floor(i / 2)] : rightSlots[Math.floor(i / 2)];
    const tx = slot.x, ty = slot.y;
    const isNearest = (s.id === fv.nearest_server);
    const isAssigned = assignedIds.has(s.id);
    const hasCloudEv = (s.cloud_events && s.cloud_events.length > 0);
    if (hasCloudEv) cloudSyncMsgs.push(...s.cloud_events.map(e => e.msg));

    // 1. Đường tín hiệu từ CLOUD xuống Server (đồng bộ / tải dịch vụ)
    if (hasCloudEv || !currentData.ran_step) {
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = hasCloudEv ? '#facc15' : 'rgba(250, 204, 21, 0.25)';
      ctx.lineWidth = hasCloudEv ? 1.8 : 1.0;
      ctx.beginPath();
      ctx.moveTo(cloudCx, cloudCy + 14);
      ctx.lineTo(tx, ty - 16);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    // 2. Đường tín hiệu từ Xe Ô tô gửi đến Server (xanh = gần nhất, cam = chuyển tải khi bận)
    if (isNearest || isAssigned) {
      const isSpill = isAssigned && !isNearest;
      ctx.save();
      ctx.setLineDash([5, 3]);
      ctx.strokeStyle = isSpill ? '#f97316' : '#38bdf8';
      ctx.lineWidth = isNearest ? 2.0 : 1.5;
      ctx.beginPath();
      ctx.moveTo(egoX, egoY);
      ctx.lineTo(tx, ty - 4);
      ctx.stroke();
      ctx.setLineDash([]);
      // Chấm tín hiệu di chuyển trên đường truyền
      const pulseT = (Date.now() % 900) / 900;
      const dotX = egoX + (tx - egoX) * pulseT;
      const dotY = egoY + ((ty - 4) - egoY) * pulseT;
      ctx.fillStyle = isSpill ? '#fb923c' : '#7dd3fc';
      ctx.beginPath();
      ctx.arc(dotX, dotY, 2.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Signal tower mast + antenna + waves
    const towerColor = s.is_busy ? '#ef4444' : (isNearest ? '#38bdf8' : '#22c55e');
    ctx.save();
    ctx.strokeStyle = towerColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(tx - 5, ty + 8);
    ctx.lineTo(tx, ty - 10);
    ctx.lineTo(tx + 5, ty + 8);
    ctx.moveTo(tx, ty - 10);
    ctx.lineTo(tx, ty - 16);
    ctx.stroke();

    ctx.fillStyle = hasCloudEv ? '#facc15' : towerColor;
    ctx.beginPath();
    ctx.arc(tx, ty - 16, 3, 0, Math.PI * 2);
    ctx.fill();

    // Small signal arcs
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(tx, ty - 16, 6, -Math.PI * 0.8, -Math.PI * 0.2);
    ctx.stroke();

    const svcs = (s.services_named && s.services_named.length) ? s.services_named.join(',') : (s.services || []).join(',');
    ctx.fillStyle = isNearest ? '#e0f2fe' : '#94a3b8';
    ctx.font = 'bold 9px sans-serif';
    ctx.textAlign = isLeft ? 'left' : 'right';
    ctx.fillText(`SV${s.id}`, isLeft ? tx + 8 : tx - 8, ty - 6);
    ctx.font = '8px sans-serif';
    ctx.fillStyle = hasCloudEv ? '#fde047' : '#64748b';
    ctx.fillText(`[${svcs}]`, isLeft ? tx + 8 : tx - 8, ty + 5);
    ctx.restore();
  }

  if (cloudSyncMsgs.length > 0) {
    ctx.save();
    ctx.fillStyle = 'rgba(15, 23, 42, 0.86)';
    ctx.fillRect(6, h - 20, w - 12, 16);
    ctx.fillStyle = '#fde047';
    ctx.font = '9px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(cloudSyncMsgs[0], w / 2, h - 9);
    ctx.restore();
  }

  ctx.textAlign = 'right';
  ctx.fillStyle = fv.deadline_met ? '#22c55e' : '#ef4444';
  ctx.font = 'bold 12px sans-serif';
  ctx.fillText(`RSU S${fv.nearest_server} • ${fv.finish_time.toFixed(3)}s`, w - 16, 32);
  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px sans-serif';
  const hudTop = (lastCameraDetections !== null) ? (rawDetections[0] || null) : null;
  const hudTtc = (lastCameraDetections !== null) ? (hudTop ? hudTop.ttc_s : null) : fv.s4_ttc_s;
  const hudRisk = (lastCameraDetections !== null) ? (hudTop ? (hudTop.ai_risk_pct || 0) : 0) : (fv.s4_ai_risk_pct || 0);
  const ttcLabel = hudTtc !== null && hudTtc !== undefined ? `TTC ${hudTtc}s` : 'TTC ∞';
  ctx.fillText(`${ttcLabel} | AI Risk ${hudRisk}%`, w - 16, 50);
  ctx.textAlign = 'left';
}

function drawMap(focusId) {
  const canvas = document.getElementById('mapCanvas');
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const world = currentData.world;
  const sx = x => (x / world.xlim) * w;
  const sy = y => h - (y / world.ylim) * h;

  ctx.fillStyle = 'rgba(148, 163, 184, 0.10)';
  world.street_positions_y.forEach(y => ctx.fillRect(0, sy(y + world.street_width), w, (world.street_width / world.ylim) * h));
  world.street_positions_x.forEach(x => ctx.fillRect(sx(x), 0, (world.street_width / world.xlim) * w, h));

  const cloudX = w / 2, cloudY = 26;
  ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.roundRect(cloudX - 135, 6, 270, 32, 14); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#e0f2fe';
  ctx.font = 'bold 11px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('CLOUD (5 Services: Y1, Y2, R1, R2, R3)', cloudX, 26);
  ctx.textAlign = 'left';

  const allCloudEvents = [];
  currentData.servers.forEach(s => {
    const cx = sx(s.pos[0]), cy = 48 + sy(s.pos[1]) * ((h - 68) / h);
    const rx = (world.rsu_coverage_radius / world.xlim) * w;
    ctx.beginPath(); ctx.arc(cx, cy, rx, 0, Math.PI * 2);
    ctx.strokeStyle = s.is_busy ? 'rgba(239, 68, 68, 0.22)' : 'rgba(34, 197, 94, 0.18)';
    ctx.stroke();

    const evs = s.cloud_events || [];
    if (evs.length > 0) {
      allCloudEvents.push(...evs);
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = '#facc15';
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(cloudX, 38); ctx.lineTo(cx, cy - 6); ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    ctx.fillStyle = s.is_busy ? '#ef4444' : '#22c55e';
    ctx.fillRect(cx - 6, cy - 6, 12, 12);
    ctx.fillStyle = '#e2e8f0';
    ctx.font = 'bold 10px sans-serif';
    const svcs = (s.services_named && s.services_named.length) ? s.services_named.join(',') : (s.services || []).join(',');
    ctx.fillText(`SV${s.id} [${svcs}]`, cx + 8, cy + 4);
  });

  const fv = currentData.vehicles.find(v => v.id === focusId);
  if (fv && currentData.ran_step) {
    const vx = sx(fv.pos[0]), vy = 48 + sy(fv.pos[1]) * ((h - 68) / h);
    fv.tasks.forEach(t => {
      if (t.assigned_server >= 0) {
        const srv = currentData.servers[t.assigned_server];
        if (!srv) return;
        const srvY = 48 + sy(srv.pos[1]) * ((h - 68) / h);
        const isSpill = t.assigned_server !== fv.nearest_server;
        ctx.beginPath();
        ctx.setLineDash(isSpill ? [5, 4] : []);
        ctx.moveTo(vx, vy);
        ctx.lineTo(sx(srv.pos[0]), srvY);
        ctx.strokeStyle = isSpill ? '#f97316' : '#38bdf8';
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.setLineDash([]);
      }
    });
  }

  currentData.vehicles.forEach(v => {
    const vx = sx(v.pos[0]), vy = 48 + sy(v.pos[1]) * ((h - 68) / h);
    const isFocus = v.id === focusId;
    if (multiVehicleSim && currentData.ran_step && !isFocus && v.nearest_server >= 0) {
      const srv = currentData.servers[v.nearest_server];
      if (srv) {
        const srvY = 48 + sy(srv.pos[1]) * ((h - 68) / h);
        ctx.save();
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.22)';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(vx, vy); ctx.lineTo(sx(srv.pos[0]), srvY); ctx.stroke();
        ctx.restore();
      }
    }
    ctx.beginPath(); ctx.arc(vx, vy, isFocus ? 6 : 3.5, 0, Math.PI * 2);
    ctx.fillStyle = isFocus ? '#38bdf8' : (v.warning === 'YES' ? '#f97316' : '#cbd5e1');
    ctx.fill();
  });

  if (allCloudEvents.length > 0) {
    ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
    ctx.fillRect(8, h - 24, w - 16, 18);
    ctx.fillStyle = '#fde047';
    ctx.font = '10px sans-serif';
    ctx.fillText(`Cloud Sync: ${allCloudEvents.slice(0, 2).map(e => e.msg).join(' | ')}`, 14, h - 11);
  }
}

function renderAlertStrip(focusId) {
  const v = currentData.vehicles.find(x => x.id === focusId);
  if (!v) return;

  const rawDets = (lastCameraDetections !== null) ? lastCameraDetections : (v.radar_detections || []);
  const dets = rawDets.filter(d => d.s4_warning === undefined || d.s4_warning === 'YES');
  const leftD = dets.some(d => d.side === 'Trái');
  const rightD = dets.some(d => d.side === 'Phải');
  const frontD = dets.some(d => d.side === 'Trước' || d.side === 'Trực diện');
  const rearD = dets.some(d => d.side === 'Sau');
  const activeActive = currentData.ran_step || lastCameraDetections !== null;

  const setLamp = (id, isOn, isCrit) => {
    const el = document.getElementById(id);
    el.className = 'dir-lamp' + (isOn ? (isCrit ? ' active-crit' : ' active-warn') : '');
  };
  const frontImminent = activeActive && frontD && dets.some(d => (d.zone === 'front' || d.side === 'Trước' || d.side === 'Trực diện') && ((d.ttc_s !== null && d.ttc_s !== undefined && d.ttc_s <= 2.0) || d.alert_level === 'CRITICAL'));
  const rearImminent = activeActive && rearD && dets.some(d => (d.zone === 'rear' || d.side === 'Sau') && ((d.ttc_s !== null && d.ttc_s !== undefined && d.ttc_s <= 2.0) || d.alert_level === 'CRITICAL'));
  const sideDoorDanger = activeActive && (driveMode === 'door_open' || driveMode === 'merging') && (leftD || rightD);
  const leftCrit = activeActive && leftD && dets.some(d => d.side === 'Trái' && (leftBlinker || driveMode !== 'normal' || d.alert_level === 'CRITICAL'));
  const rightCrit = activeActive && rightD && dets.some(d => d.side === 'Phải' && (rightBlinker || driveMode !== 'normal' || d.alert_level === 'CRITICAL'));
  setLamp('lampFront', activeActive && frontD, frontImminent);
  setLamp('lampLeft', activeActive && leftD, leftCrit);
  setLamp('lampRight', activeActive && rightD, rightCrit);
  setLamp('lampRear', activeActive && rearD, rearImminent);

  const activeDirs = [];
  if (activeActive && frontD) activeDirs.push('TRƯỚC');
  if (activeActive && leftD) activeDirs.push('TRÁI');
  if (activeActive && rightD) activeDirs.push('PHẢI');
  if (activeActive && rearD) activeDirs.push('SAU');

  const crit = leftCrit || rightCrit || frontImminent || rearImminent || sideDoorDanger;
  const strip = document.getElementById('alertStrip');
  const title = document.getElementById('alertTitle');
  const sub = document.getElementById('alertSub');

  if (crit) {
    const critTarget = (leftBlinker && leftD)
      ? (dets.find(d => d.side === 'Trái') || dets[0])
      : (rightBlinker && rightD)
        ? (dets.find(d => d.side === 'Phải') || dets[0])
        : frontImminent
          ? (dets.find(d => (d.zone === 'front' || d.side === 'Trước' || d.side === 'Trực diện') && ((d.ttc_s !== null && d.ttc_s !== undefined && d.ttc_s <= 2.0) || d.alert_level === 'CRITICAL')) || dets[0])
          : (dets.find(d => (d.zone === 'rear' || d.side === 'Sau') && ((d.ttc_s !== null && d.ttc_s !== undefined && d.ttc_s <= 2.0) || d.alert_level === 'CRITICAL')) || dets[0]);
    strip.className = 'alert-strip crit';
    title.textContent = driveMode === 'door_open' && sideDoorDanger
      ? `CẢNH BÁO MỞ CỬA: ${activeDirs.join(' • ')}`
      : (driveMode === 'merging' && sideDoorDanger ? `CẢNH BÁO LÁI RA LÀN: ${activeDirs.join(' • ')}` : `CẢNH BÁO KHẨN CẤP: ${activeDirs.join(' • ')}`);
    sub.textContent = driveMode === 'door_open' && sideDoorDanger
      ? `Nguy hiểm mở cửa sát làn (${critTarget.vehicle_type || critTarget.label}, ${critTarget.distance_m}m)`
      : (driveMode === 'merging' && sideDoorDanger
        ? `Xe đang lao tới vùng điểm mù khi nhập làn (${critTarget.vehicle_type || critTarget.label}, ${critTarget.distance_m}m)`
        : ((leftBlinker && leftD) || (rightBlinker && rightD)
          ? `Nguy hiểm chuyển làn (${critTarget.vehicle_type || critTarget.label}, ${critTarget.distance_m}m)`
          : (frontImminent
            ? `Nguy cơ va chạm trực diện (${critTarget.vehicle_type || critTarget.label}, ${critTarget.distance_m}m)`
            : `Nguy cơ va chạm từ phía sau (${critTarget.vehicle_type || critTarget.label}, ${critTarget.distance_m}m)`)));
    playWarningBeep(true);
    if (lastCameraDetections === null && currentData.ran_step && critTarget) {
      recordCriticalEvent({
        source: `Mô phỏng #${v.id}`,
        vehicle: critTarget.vehicle_type || critTarget.label || 'Xe',
        side: critTarget.side || '-',
        distance_m: critTarget.distance_m,
        ttc_s: critTarget.ttc_s,
        rsu: `S${v.nearest_server}`,
        latency_s: v.finish_time,
      });
    }
  } else if (activeDirs.length > 0) {
    strip.className = 'alert-strip warn';
    title.textContent = `CẢNH BÁO ĐIỂM MÙ: ${activeDirs.join(' • ')}`;
    sub.textContent = `${dets[0].vehicle_type || dets[0].label} • ${dets[0].distance_m}m`;
    playWarningBeep(false);
  } else {
    strip.className = 'alert-strip safe';
    title.textContent = '4 HƯỚNG AN TOÀN';
    sub.textContent = activeActive ? 'Không có vật cản quanh xe' : 'Sẵn sàng quét Radar & Camera';
  }
}

function renderDagAndAlerts(focusId) {
  const v = currentData.vehicles.find(x => x.id === focusId);
  if (!v) return;
  document.getElementById('epBadge').textContent = `Episode: ${currentData.metrics.episode}`;
  renderAlertStrip(focusId);

  if (rightTab !== 'dag') return;

  // DAG tab
  const maxLat = currentData.world.max_blindspot_latency;
  const pct = Math.min(100, (v.finish_time / maxLat) * 100);
  document.getElementById('totalLatText').textContent = `${v.finish_time.toFixed(3)} s / ${maxLat.toFixed(1)} s`;
  const fill = document.getElementById('latFill');
  fill.style.width = `${pct}%`;
  fill.style.background = v.deadline_met ? 'var(--green)' : 'var(--red)';
  document.getElementById('latStatus').textContent = v.deadline_met ? 'Đạt ràng buộc thời gian thực (< 3.0s)' : 'VI PHẠM ngưỡng an toàn (>= 3.0s)!';

  const dagEl = document.getElementById('dagList');
  dagEl.innerHTML = v.tasks.map(t => `
    <div class="dag-node">
      <div class="sname">${t.service_name}</div>
      <div class="meta">
        RSU: <strong>S${t.assigned_server >= 0 ? t.assigned_server : '-'}</strong><br/>
        Compute: ${t.computing_ms}ms | Wait: ${t.waiting_ms}ms<br/>
        Transfer: ${t.transfer_ms}ms | Finish: <strong>${t.finish_ms}ms</strong>
      </div>
    </div>
  `).join('');
}

function renderKPIs() {
  const m = currentData.metrics;
  document.getElementById('kpiLatency').textContent = `${m.avg_latency.toFixed(3)} s`;
  const safEl = document.getElementById('kpiSafety');
  safEl.textContent = `${m.safety_rate.toFixed(1)}%`;
  safEl.style.color = m.safety_rate >= 95 ? 'var(--green)' : 'var(--orange)';
  document.getElementById('kpiHandover').textContent = m.total_handovers;
  document.getElementById('kpiEarlyExit').textContent = `${m.early_exit_rate.toFixed(1)}%`;
}
