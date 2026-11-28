(() => {
  'use strict';

  // --- Quaternion & 3D Math Engine (continuous-3d-cube model, gimbal-lock-free) ---
  // Quaternion layout: [w, x, y, z]

  function quatIdentity() {
    return [1, 0, 0, 0];
  }

  function quatNormalize(q) {
    const len = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
  }

  function quatMultiply(a, b) {
    const [aw, ax, ay, az] = a;
    const [bw, bx, by, bz] = b;
    return [
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
    ];
  }

  function quatFromAxisAngle(ax, ay, az, angleRad) {
    const len = Math.hypot(ax, ay, az);
    if (len < 1e-8 || Math.abs(angleRad) < 1e-8) {
      return quatIdentity();
    }
    const half = angleRad * 0.5;
    const s = Math.sin(half) / len;
    return [Math.cos(half), ax * s, ay * s, az * s];
  }

  function quatFromEulerDeg(pitchDeg, yawDeg, rollDeg = 0) {
    const rad = Math.PI / 180;
    const qx = quatFromAxisAngle(1, 0, 0, pitchDeg * rad);
    const qy = quatFromAxisAngle(0, 1, 0, yawDeg * rad);
    const qz = quatFromAxisAngle(0, 0, 1, rollDeg * rad);
    return quatNormalize(quatMultiply(qy, quatMultiply(qx, qz)));
  }

  function quatSlerp(a, b, t) {
    let [aw, ax, ay, az] = a;
    let [bw, bx, by, bz] = b;
    let dot = aw * bw + ax * bx + ay * by + az * bz;

    if (dot < 0) {
      dot = -dot;
      bw = -bw;
      bx = -bx;
      by = -by;
      bz = -bz;
    }

    if (dot > 0.9995) {
      return quatNormalize([
        aw + (bw - aw) * t,
        ax + (bx - ax) * t,
        ay + (by - ay) * t,
        az + (bz - az) * t,
      ]);
    }

    const theta0 = Math.acos(Math.min(1, Math.max(-1, dot)));
    const theta = theta0 * t;
    const sinTheta = Math.sin(theta);
    const sinTheta0 = Math.sin(theta0);
    const s0 = Math.cos(theta) - (dot * sinTheta) / sinTheta0;
    const s1 = sinTheta / sinTheta0;

    return [
      s0 * aw + s1 * bw,
      s0 * ax + s1 * bx,
      s0 * ay + s1 * by,
      s0 * az + s1 * bz,
    ];
  }

  function quatToMatrix3d(q) {
    const [w, x, y, z] = q;
    const xx = x * x;
    const yy = y * y;
    const zz = z * z;
    const xy = x * y;
    const xz = x * z;
    const yz = y * z;
    const wx = w * x;
    const wy = w * y;
    const wz = w * z;

    const m00 = 1 - 2 * (yy + zz);
    const m01 = 2 * (xy + wz);
    const m02 = 2 * (xz - wy);

    const m10 = 2 * (xy - wz);
    const m11 = 1 - 2 * (xx + zz);
    const m12 = 2 * (yz + wx);

    const m20 = 2 * (xz + wy);
    const m21 = 2 * (yz - wx);
    const m22 = 1 - 2 * (xx + yy);

    return `matrix3d(${m00.toFixed(6)},${m01.toFixed(6)},${m02.toFixed(6)},0,${m10.toFixed(6)},${m11.toFixed(6)},${m12.toFixed(6)},0,${m20.toFixed(6)},${m21.toFixed(6)},${m22.toFixed(6)},0,0,0,0,1)`;
  }

  function rotateVecByQuat(v, q) {
    const [w, qx, qy, qz] = q;
    const [vx, vy, vz] = v;
    const tx = 2 * (qy * vz - qz * vy);
    const ty = 2 * (qz * vx - qx * vz);
    const tz = 2 * (qx * vy - qy * vx);
    return [
      vx + w * tx + (qy * tz - qz * ty),
      vy + w * ty + (qz * tx - qx * tz),
      vz + w * tz + (qx * ty - qy * tx),
    ];
  }

  function quatToEulerDeg(q) {
    const [w, x, y, z] = q;
    const sinr = 2 * (w * x + y * z);
    const cosr = 1 - 2 * (x * x + y * y);
    const pitch = Math.atan2(sinr, cosr);

    const sinp = 2 * (w * y - z * x);
    const yaw = Math.abs(sinp) >= 1
      ? Math.sign(sinp) * (Math.PI / 2)
      : Math.asin(sinp);

    const siny = 2 * (w * z + x * y);
    const cosy = 1 - 2 * (y * y + z * z);
    const roll = Math.atan2(siny, cosy);

    const deg = 180 / Math.PI;
    return {
      pitch: Math.round(pitch * deg),
      yaw: Math.round(yaw * deg),
      roll: Math.round(roll * deg),
    };
  }

  // --- SFRA Face Definitions (Intelligent Road Safety & Mobility) ---
  const FACES = [
    {
      id: 'sfra',
      name: 'SFRA CORE',
      normal: [0, 0, 1],
      targetQuat: quatFromEulerDeg(0, 0, 0),
      accent: '#2dd4bf',
      glow: 'rgba(45, 212, 191, 0.16)',
      eyebrow: '01 // PROBLEM STATEMENT',
      headline: 'Intelligent Safety Alerts & Corrective Interventions',
      subheadline: 'Multi-modal predictive intelligence for road safety.',
      body: 'Real-time telemetry and computer vision converge to anticipate collision threats, detect sudden road hazards, and deliver immediate corrective guidance to drivers.',
      cta: 'Explore SafeRoute AI',
    },
    {
      id: 'predict',
      name: 'COLLISION AI',
      normal: [1, 0, 0],
      targetQuat: quatFromEulerDeg(0, -90, 0),
      accent: '#f97316',
      glow: 'rgba(249, 115, 22, 0.16)',
      eyebrow: '02 // COLLISION RISKS',
      headline: 'Forward Collision Warning & TTC Matrix',
      subheadline: 'Anticipate impacts with millisecond precision.',
      body: 'Time-To-Collision (TTC) modeling computes relative velocities and braking buffers, generating graduated visual and audio corrective warnings before danger escalates.',
      cta: 'Open Collision Dashboard',
    },
    {
      id: 'route',
      name: 'HAZARDS',
      normal: [0, 0, -1],
      targetQuat: quatFromEulerDeg(0, 180, 0),
      accent: '#38bdf8',
      glow: 'rgba(56, 189, 248, 0.16)',
      eyebrow: '03 // HAZARDS & ROADS',
      headline: 'Road Hazards & Unsafe Driving Conditions',
      subheadline: 'Potholes, pedestrians, slick roads, and dense fog.',
      body: 'AI vision scans the road for stationary hazards, vulnerable road users, and environmental degradation, guiding vehicles through optimal safe corridors.',
      cta: 'Inspect Hazard Detector',
    },
    {
      id: 'guide',
      name: 'FEEDBACK',
      normal: [-1, 0, 0],
      targetQuat: quatFromEulerDeg(0, 90, 0),
      accent: '#a78bfa',
      glow: 'rgba(167, 139, 250, 0.16)',
      eyebrow: '04 // SAFETY SCORING',
      headline: 'Driver Feedback & Dynamic Safety Scoring',
      subheadline: 'Dashcam risk analysis, corrective interventions, and vehicle dynamics.',
      body: 'Forward-facing dashcam computer vision and kinematic telemetry generate actionable feedback, a comprehensive 0-100 safety score, and post-trip coaching diagnostics.',
      cta: 'Open Safety Demo',
    },
    {
      id: 'data',
      name: 'VIOLATIONS',
      normal: [0, -1, 0],
      targetQuat: quatFromEulerDeg(-90, 0, 0),
      accent: '#ef4444',
      glow: 'rgba(239, 68, 68, 0.16)',
      eyebrow: '05 // DIGITAL ENFORCEMENT',
      headline: 'Tech-Enabled Violation Reporting & E-Challan',
      subheadline: 'Tamper-evident evidentiary dockets and penalty workflows.',
      body: 'Automated violation capture records snapshots, telemetry logs, and fine assessments, offering a citizen simulation workflow with dispute appeals and remedial courses.',
      cta: 'Launch E-Challan Portal',
    },
    {
      id: 'forward',
      name: 'TRAFFIC CAM',
      normal: [0, 1, 0],
      targetQuat: quatFromEulerDeg(90, 0, 0),
      accent: '#10b981',
      glow: 'rgba(16, 185, 129, 0.16)',
      eyebrow: '06 // TRAFFIC CAM AI',
      headline: 'Traffic Cam Video Upload & Rash Driving Recognition',
      subheadline: 'Multi-vehicle computer vision tracking on live camera feeds.',
      body: 'Upload any traffic cam video to automatically detect reckless lane weaving, erratic swerving, tailgating, and high-speed rash driving with instant violation docketing.',
      cta: 'Analyze Traffic Cam Video',
    },
  ];

  const HERO_QUAT = quatFromEulerDeg(-18, 28, 0);

  const INTRO_COPY = {
    eyebrow: '00 // CONTINUOUS 3D STAGE',
    headline: 'SFRA',
    subheadline: 'Spatial Flow & Risk Analytics.',
    body: 'The cube follows your scroll direction smoothly, letting you pause and inspect at any angle—or grab and orbit freely in 3D space without preset jumps.',
    cta: 'Explore Platform',
    accent: '#d8f98a',
    glow: 'rgba(216, 249, 138, 0.12)',
  };

  // --- DOM References ---
  const cubeEl = document.getElementById('cube');
  const stageEl = document.getElementById('cube-stage');
  const cubeGlowEl = document.getElementById('cube-glow');
  const btnContinuous = document.getElementById('btn-continuous');
  const btnPreset = document.getElementById('btn-preset');
  const btnResetAngle = document.getElementById('reset-angle-btn');
  const brandResetEl = document.getElementById('brand-reset');
  const modeChip = document.getElementById('mode-chip');
  const modeBadgeText = document.getElementById('mode-badge-text');
  const sensitivityInput = document.getElementById('sensitivity');

  const editorialPaneEl = document.getElementById('editorial-pane');
  const eyebrowEl = document.getElementById('editorial-eyebrow');
  const headlineEl = document.getElementById('editorial-headline');
  const subheadlineEl = document.getElementById('editorial-subheadline');
  const bodyEl = document.getElementById('editorial-body');
  const ctaLabelEl = document.getElementById('primary-cta-label');

  const stateReadoutEl = document.getElementById('state-readout');
  const faceBlendEl = document.getElementById('face-blend-readout');
  const progressFillEl = document.getElementById('progress-fill');

  const chapterCards = Array.from(document.querySelectorAll('.chapter-card'));
  const demoModalEl = document.getElementById('demo-modal');
  const modalQuatEl = document.getElementById('modal-quat');
  const modalFacesEl = document.getElementById('modal-faces');

  const faceNodes = FACES.map((face) => {
    const el = document.querySelector(`.cube-face[data-face="${face.id}"]`);
    return {
      face,
      shadeEl: el ? el.querySelector('.face-shade') : null,
    };
  });

  // Color chapter dots
  chapterCards.forEach((card) => {
    const face = FACES.find((f) => f.id === card.dataset.face);
    if (face) card.style.setProperty('--card-accent', face.accent);
  });

  // Key light direction (top-front-left) for matte shading
  const lightLen = Math.hypot(-0.38, -0.45, 0.81);
  const lightDir = [-0.38 / lightLen, -0.45 / lightLen, 0.81 / lightLen];

  // --- State ---
  let currentQuat = HERO_QUAT.slice();
  let targetQuat = HERO_QUAT.slice();

  let velX = 0;
  let velY = 0;
  let sensitivity = parseFloat(sensitivityInput.value) || 1.0;

  let mode = 'continuous'; // 'continuous' | 'preset'
  let isSlerpingToTarget = false;
  let hasInteracted = false;
  let presetIndex = 0;
  let presetCooldown = 0;

  let isDragging = false;
  let lastPointerX = 0;
  let lastPointerY = 0;
  const keysHeld = new Set();

  let activeCopyKey = '';
  let copyTimer = null;

  // --- Editorial Content Updates ---
  function updateEditorial(copyKey, data) {
    if (copyKey === activeCopyKey) return;
    activeCopyKey = copyKey;

    document.documentElement.style.setProperty('--accent', data.accent);
    cubeGlowEl.style.background = `radial-gradient(circle, ${data.glow} 0%, rgba(207, 168, 107, 0.04) 44%, transparent 72%)`;

    editorialPaneEl.classList.add('is-transitioning');
    clearTimeout(copyTimer);
    copyTimer = setTimeout(() => {
      eyebrowEl.textContent = data.eyebrow;
      headlineEl.textContent = data.headline;
      subheadlineEl.textContent = data.subheadline;
      bodyEl.textContent = data.body;
      ctaLabelEl.textContent = data.cta;
      editorialPaneEl.classList.remove('is-transitioning');
    }, 110);
  }

  // --- Mode & Target Transitions ---
  function setMode(nextMode) {
    mode = nextMode;
    isSlerpingToTarget = false;
    const isCont = mode === 'continuous';

    btnContinuous.classList.toggle('is-active', isCont);
    btnContinuous.setAttribute('aria-pressed', String(isCont));
    btnPreset.classList.toggle('is-active', !isCont);
    btnPreset.setAttribute('aria-pressed', String(!isCont));

    modeChip.classList.toggle('is-preset', !isCont);
    modeBadgeText.textContent = isCont ? 'Continuous 3D' : 'Preset Snap';

    if (isCont) {
      stateReadoutEl.textContent = 'SFRA // Unrestricted Continuous Scroll-to-3D';
    } else {
      velX = 0;
      velY = 0;
      hasInteracted = true;
      targetQuat = FACES[presetIndex].targetQuat.slice();
      btnResetAngle.classList.remove('hidden');
      stateReadoutEl.textContent = `SFRA // Preset: ${FACES[presetIndex].name}`;
    }
  }

  function focusFace(faceId) {
    const idx = FACES.findIndex((f) => f.id === faceId);
    if (idx === -1) return;
    velX = 0;
    velY = 0;
    hasInteracted = true;
    presetIndex = idx;
    targetQuat = FACES[idx].targetQuat.slice();
    isSlerpingToTarget = true;
    btnResetAngle.classList.remove('hidden');
    if (mode === 'preset') {
      stateReadoutEl.textContent = `SFRA // Preset: ${FACES[idx].name}`;
    }
  }

  function resetOrientation() {
    velX = 0;
    velY = 0;
    if (mode === 'preset') {
      presetIndex = 0;
      hasInteracted = true;
      targetQuat = FACES[0].targetQuat.slice();
      stateReadoutEl.textContent = `SFRA // Preset: ${FACES[0].name}`;
    } else {
      hasInteracted = false;
      targetQuat = HERO_QUAT.slice();
      isSlerpingToTarget = true;
      btnResetAngle.classList.add('hidden');
    }
  }

  btnContinuous.addEventListener('click', () => setMode('continuous'));
  btnPreset.addEventListener('click', () => setMode('preset'));
  btnResetAngle.addEventListener('click', resetOrientation);
  brandResetEl.addEventListener('click', (e) => {
    e.preventDefault();
    resetOrientation();
  });

  sensitivityInput.addEventListener('input', () => {
    sensitivity = parseFloat(sensitivityInput.value) || 1.0;
  });

  chapterCards.forEach((card) => {
    card.addEventListener('click', () => focusFace(card.dataset.face));
  });

  document.querySelectorAll('.nav-link[data-face-target]').forEach((btn) => {
    btn.addEventListener('click', () => focusFace(btn.dataset.faceTarget));
  });

  // --- Navigation to SafeRoute AI Backend ---
  async function openBackend(targetPage = 'dashboard') {
    const apiBase = window.location.protocol === 'file:' ? 'http://127.0.0.1:8000' : '';
    window.location.href = `${apiBase}/demo`;
  }

  // --- Modal Controls ---
  function openModal() {
    demoModalEl.classList.remove('hidden');
  }
  function closeModal() {
    demoModalEl.classList.add('hidden');
  }
  document.getElementById('open-demo-btn').addEventListener('click', () => openBackend('dashboard'));
  document.getElementById('primary-cta-btn').addEventListener('click', () => openBackend('dashboard'));
  document.getElementById('close-demo-btn').addEventListener('click', closeModal);
  document.getElementById('modal-resume-btn').addEventListener('click', () => openBackend('dashboard'));
  demoModalEl.addEventListener('click', (e) => {
    if (e.target === demoModalEl) closeModal();
  });

  // --- Continuous Scroll & Pointer Input (continuous-3d-cube model) ---
  function normalizeWheelDelta(event) {
    let dx = event.deltaX;
    let dy = event.deltaY;

    if (event.deltaMode === 1) {
      dx *= 16;
      dy *= 16;
    } else if (event.deltaMode === 2) {
      dx *= 400;
      dy *= 400;
    }

    if (event.shiftKey && Math.abs(dx) < 0.5) {
      dx = dy;
      dy = 0;
    }

    return { dx, dy };
  }

  function applyContinuousRotation(dx, dy) {
    isSlerpingToTarget = false;
    hasInteracted = true;
    btnResetAngle.classList.remove('hidden');

    const gain = 0.0042 * sensitivity;
    const impulseX = dy * gain;
    const impulseY = -dx * gain;

    const deltaAngle = Math.hypot(impulseX, impulseY);
    if (deltaAngle > 1e-6) {
      const qDelta = quatFromAxisAngle(impulseX, impulseY, 0, deltaAngle);
      currentQuat = quatNormalize(quatMultiply(qDelta, currentQuat));
    }

    velX = velX * 0.45 + impulseX * 16;
    velY = velY * 0.45 + impulseY * 16;
  }

  function triggerPresetStep(dx, dy) {
    if (presetCooldown > 0) return;
    const dominant = Math.abs(dy) >= Math.abs(dx) ? dy : dx;
    if (Math.abs(dominant) < 6) return;

    hasInteracted = true;
    btnResetAngle.classList.remove('hidden');
    const dir = dominant > 0 ? 1 : -1;
    presetIndex = (presetIndex + dir + FACES.length) % FACES.length;
    targetQuat = FACES[presetIndex].targetQuat.slice();
    presetCooldown = 0.28;
    stateReadoutEl.textContent = `SFRA // Preset: ${FACES[presetIndex].name}`;
  }

  window.addEventListener(
    'wheel',
    (event) => {
      if (!demoModalEl.classList.contains('hidden')) return;
      event.preventDefault();
      const { dx, dy } = normalizeWheelDelta(event);

      if (mode === 'continuous') {
        applyContinuousRotation(dx, dy);
      } else {
        triggerPresetStep(dx, dy);
      }
    },
    { passive: false }
  );

  stageEl.addEventListener('pointerdown', (event) => {
    isDragging = true;
    isSlerpingToTarget = false;
    lastPointerX = event.clientX;
    lastPointerY = event.clientY;
    stageEl.classList.add('is-dragging');
    stageEl.setPointerCapture(event.pointerId);
  });

  stageEl.addEventListener('pointermove', (event) => {
    if (!isDragging) return;
    const dx = event.clientX - lastPointerX;
    const dy = event.clientY - lastPointerY;
    lastPointerX = event.clientX;
    lastPointerY = event.clientY;

    if (mode === 'continuous') {
      applyContinuousRotation(-dx * 1.35, -dy * 1.35);
    } else {
      triggerPresetStep(-dx, -dy);
    }
  });

  function stopDrag(event) {
    if (!isDragging) return;
    isDragging = false;
    stageEl.classList.remove('is-dragging');
    if (stageEl.hasPointerCapture(event.pointerId)) {
      stageEl.releasePointerCapture(event.pointerId);
    }
  }

  stageEl.addEventListener('pointerup', stopDrag);
  stageEl.addEventListener('pointercancel', stopDrag);

  window.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !demoModalEl.classList.contains('hidden')) {
      closeModal();
      return;
    }
    if (event.key === 'r' || event.key === 'R') {
      resetOrientation();
      return;
    }
    if (event.key === 'm' || event.key === 'M') {
      setMode(mode === 'continuous' ? 'preset' : 'continuous');
      return;
    }
    if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(event.key)) {
      event.preventDefault();
      keysHeld.add(event.key);
      if (mode === 'preset') {
        if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
          triggerPresetStep(0, 30);
        } else {
          triggerPresetStep(0, -30);
        }
      }
    }
  });

  window.addEventListener('keyup', (event) => {
    keysHeld.delete(event.key);
  });

  // --- Animation & Telemetry Loop ---
  let lastTime = performance.now();

  function frame(now) {
    const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
    lastTime = now;

    if (presetCooldown > 0) {
      presetCooldown = Math.max(0, presetCooldown - dt);
    }

    if (mode === 'continuous') {
      const keyAccel = 6.5 * sensitivity;
      if (keysHeld.has('ArrowUp')) {
        isSlerpingToTarget = false;
        hasInteracted = true;
        btnResetAngle.classList.remove('hidden');
        velX -= keyAccel * dt;
      }
      if (keysHeld.has('ArrowDown')) {
        isSlerpingToTarget = false;
        hasInteracted = true;
        btnResetAngle.classList.remove('hidden');
        velX += keyAccel * dt;
      }
      if (keysHeld.has('ArrowLeft')) {
        isSlerpingToTarget = false;
        hasInteracted = true;
        btnResetAngle.classList.remove('hidden');
        velY += keyAccel * dt;
      }
      if (keysHeld.has('ArrowRight')) {
        isSlerpingToTarget = false;
        hasInteracted = true;
        btnResetAngle.classList.remove('hidden');
        velY -= keyAccel * dt;
      }

      if (isSlerpingToTarget) {
        currentQuat = quatSlerp(currentQuat, targetQuat, 1 - Math.exp(-9 * dt));
        const dot = Math.abs(
          currentQuat[0] * targetQuat[0] +
            currentQuat[1] * targetQuat[1] +
            currentQuat[2] * targetQuat[2] +
            currentQuat[3] * targetQuat[3]
        );
        if (dot > 0.99995) {
          currentQuat = targetQuat.slice();
          isSlerpingToTarget = false;
        }
      } else {
        const speed = Math.hypot(velX, velY);
        if (speed > 1e-4) {
          const stepAngle = speed * dt;
          const qStep = quatFromAxisAngle(velX, velY, 0, stepAngle);
          currentQuat = quatNormalize(quatMultiply(qStep, currentQuat));

          const damping = Math.exp(-8.5 * dt);
          velX *= damping;
          velY *= damping;
        } else {
          velX = 0;
          velY = 0;
        }
      }
    } else {
      currentQuat = quatSlerp(currentQuat, targetQuat, 1 - Math.exp(-10 * dt));
    }

    // Apply exact 3D quaternion transform
    cubeEl.style.transform = quatToMatrix3d(currentQuat);

    // Matte directional shading + visible face weights
    const faceWeights = faceNodes.map(({ face, shadeEl }) => {
      const n = rotateVecByQuat(face.normal, currentQuat);
      const lightDot = n[0] * lightDir[0] + n[1] * lightDir[1] + n[2] * lightDir[2];
      const shadeOpacity = Math.max(0.02, Math.min(0.42, 0.22 - lightDot * 0.2));
      if (shadeEl) shadeEl.style.setProperty('--shade-opacity', shadeOpacity.toFixed(3));
      return { face, z: n[2] };
    });

    const visibleSorted = faceWeights
      .filter((item) => item.z > 0.04)
      .sort((a, b) => b.z - a.z);

    const dominant = visibleSorted[0] ? visibleSorted[0].face : FACES[0];
    const dominantIdx = FACES.indexOf(dominant);

    if (!hasInteracted) {
      updateEditorial('intro', INTRO_COPY);
    } else {
      updateEditorial(dominant.id, dominant);
    }

    chapterCards.forEach((card) => {
      card.classList.toggle('is-active', card.dataset.face === dominant.id);
    });
    progressFillEl.style.width = `${(((dominantIdx + 1) / FACES.length) * 100).toFixed(2)}%`;

    // Live telemetry HUD
    const speed = Math.hypot(velX, velY);

    const totalVisibleZ = visibleSorted.reduce((sum, f) => sum + f.z, 0) || 1;
    const blendParts = visibleSorted
      .slice(0, 3)
      .map((f) => `${f.face.name} ${Math.round((f.z / totalVisibleZ) * 100)}%`);
    faceBlendEl.textContent = `Visible: ${blendParts.join(' · ')} — stop at any angle`;

    if (mode === 'continuous') {
      if (isSlerpingToTarget) {
        stateReadoutEl.textContent = 'SFRA // Aligning smoothly';
      } else if (speed > 0.03) {
        stateReadoutEl.textContent = 'SFRA // Scrolling freely (3D vector)';
      } else {
        stateReadoutEl.textContent = 'SFRA // Unrestricted Continuous Scroll-to-3D';
      }
    }

    if (!demoModalEl.classList.contains('hidden')) {
      modalQuatEl.textContent = `w: ${currentQuat[0].toFixed(3)}, x: ${currentQuat[1].toFixed(3)}, y: ${currentQuat[2].toFixed(3)}, z: ${currentQuat[3].toFixed(3)}`;
      modalFacesEl.textContent = blendParts.join('  |  ') || 'None';
    }

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
})();
