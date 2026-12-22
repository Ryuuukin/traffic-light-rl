/* Incident lab: click any approach lane to put a crash there (or dig the lane up) and
 * watch Actuated and the Adaptive DQN handle identical traffic.
 * Data: data/network.json, data/incidents/index.json, data/incidents/<lane>_<kind>_<controller>.json */
(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  if (!$('incStage')) return;
  const COLORS = { fixed: '#4b93e0', actuated: '#d9822a', adqn: '#2ed3b7' };
  const NAMES = { fixed: 'Fixed-time', actuated: 'Actuated', adqn: 'Adaptive DQN' };
  const INCOMING = ['W2C', 'E2C', 'N2C', 'S2C'];
  const RANGE = 125, DPR = Math.min(2, window.devicePixelRatio || 1);
  const getJSON = url => fetch(url).then(r => { if (!r.ok) throw new Error(url + ' ' + r.status); return r.json(); });
  const cache = {};
  const load = (lane, kind, k) => {
    const key = `${lane}_${kind}_${k}`;
    return cache[key] || (cache[key] = getJSON(`data/incidents/${key}.json`).then(prep));
  };
  function prep(d) {
    d.maps = d.frames.map(fr => { const m = new Map(); for (let i = 0; i < fr.length; i += 5) m.set(fr[i], i); return m; });
    return d;
  }
  const st = { lane: 'W2C_2', kind: 'accident', hover: null, t: 0, playing: true, speed: 4, data: {}, net: null, idx: null };
  const sides = { L: 'actuated', R: 'adqn' };

  function view(cv) {
    const W = cv.clientWidth || 480, H = W;
    if (cv.width !== Math.round(W * DPR)) { cv.width = Math.round(W * DPR); cv.height = Math.round(H * DPR); }
    const [cx, cy] = st.net.center, s = W / (2 * RANGE);
    return { W, H, s, ox: W / 2 - cx * s, oy: H / 2 + cy * s, cx, cy };
  }
  const isIncoming = l => INCOMING.includes(l.edge);
  function along(shape, d) {              // point and direction at distance d from the lane start
    let acc = 0;
    for (let i = 0; i < shape.length - 1; i++) {
      const [x1, y1] = shape[i], [x2, y2] = shape[i + 1], L = Math.hypot(x2 - x1, y2 - y1);
      if (acc + L >= d || i === shape.length - 2) {
        const f = Math.max(0, Math.min(1, (d - acc) / L));
        return { x: x1 + f * (x2 - x1), y: y1 + f * (y2 - y1), ux: (x2 - x1) / L, uy: (y2 - y1) / L };
      }
      acc += L;
    }
  }
  function laneLen(shape) { let s = 0; for (let i = 0; i < shape.length - 1; i++) s += Math.hypot(shape[i + 1][0] - shape[i][0], shape[i + 1][1] - shape[i][1]); return s; }
  function laneById(id) { return st.net.lanes.find(l => l.id === id); }

  function drawScene(ctx, v, signal) {
    const P = (x, y) => [v.ox + x * v.s, v.oy - y * v.s];
    ctx.fillStyle = '#13233a'; ctx.fillRect(0, 0, v.W, v.H);
    ctx.fillStyle = '#2b3b50'; ctx.beginPath();
    st.net.junction.forEach(([x, y], i) => { const [a, b] = P(x, y); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); });
    ctx.closePath(); ctx.fill();
    for (const l of st.net.lanes) {
      const sel = l.id === st.lane, hov = l.id === st.hover;
      ctx.strokeStyle = sel ? '#3d4f6b' : hov ? '#4a6488' : l.bus ? '#33405e' : '#2b3b50';
      ctx.lineWidth = Math.max(1, l.width * v.s - 1.2);
      ctx.beginPath(); l.shape.forEach(([x, y], i) => { const [a, b] = P(x, y); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); }); ctx.stroke();
    }
    for (const l of st.net.lanes) {
      if (!l.links || !l.links.length || !signal) continue;
      const p = l.shape, a = p[p.length - 2], b = p[p.length - 1], n = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      const ux = (b[0] - a[0]) / n, uy = (b[1] - a[1]) / n, ch = l.links.map(i => signal[i]);
      ctx.strokeStyle = ch.some(c => c === 'G' || c === 'g') ? '#4cdb94' : ch.some(c => c === 'y') ? '#fdb05a' : '#f26b6b';
      const [px, py] = P(b[0], b[1]), nx = -uy, ny = ux, hw = l.width * v.s / 2 - 0.5;
      ctx.lineWidth = Math.max(2.5, v.s * 1.4);
      ctx.beginPath(); ctx.moveTo(px + nx * hw, py - ny * hw); ctx.lineTo(px - nx * hw, py + ny * hw); ctx.stroke();
    }
    // the incident
    const l = laneById(st.lane), spec = st.idx.kinds[st.kind];
    if (l) {
      const L = laneLen(l.shape), front = L - spec.dist - 0.5, back = front - (spec.length || 10);
      const a = along(l.shape, back), b = along(l.shape, front);
      const [x1, y1] = P(a.x, a.y), [x2, y2] = P(b.x, b.y);
      ctx.strokeStyle = st.kind === 'accident' ? '#ff3b3b' : '#ff9f1a';
      ctx.lineWidth = Math.max(3, l.width * v.s - 2); ctx.lineCap = 'butt';
      ctx.setLineDash(st.kind === 'accident' ? [] : [6, 4]);
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); ctx.setLineDash([]);
      if (st.kind === 'accident') {
        ctx.fillStyle = '#fff'; ctx.font = `700 ${Math.max(11, v.W / 34)}px Inter, system-ui, sans-serif`; ctx.textAlign = 'center';
        ctx.fillText('✕', (x1 + x2) / 2, (y1 + y2) / 2 + 4);
      }
    }
  }
  function drawVehicles(ctx, v, d, fi, frac) {
    const fr = d.frames[fi], nx = d.frames[fi + 1], nm = d.maps[fi + 1];
    for (let i = 0; i < fr.length; i += 5) {
      let x = fr[i + 1] / 2, y = fr[i + 2] / 2, a = fr[i + 3];
      const fl = fr[i + 4];
      if (nx && frac > 0) {
        const j = nm.get(fr[i]);
        if (j !== undefined) {
          x += (nx[j + 1] / 2 - x) * frac; y += (nx[j + 2] / 2 - y) * frac;
          let da = nx[j + 3] - a; if (da > 180) da -= 360; if (da < -180) da += 360; a += da * frac;
        }
      }
      const bus = fl & 1, stop = fl & 2, len = (bus ? 12 : 4.5) * v.s, w = (bus ? 2.5 : 1.8) * v.s;
      ctx.save(); ctx.translate(v.ox + x * v.s, v.oy - y * v.s); ctx.rotate(a * Math.PI / 180);
      ctx.fillStyle = bus ? '#7fb2ff' : stop ? '#fdb05a' : '#d6dee9';
      ctx.beginPath(); ctx.roundRect(-w / 2, 0, w, len, Math.min(2, w / 2)); ctx.fill(); ctx.restore();
    }
  }
  function draw() {
    const L = st.data.L, R = st.data.R;
    for (const side of ['L', 'R']) {
      const d = st.data[side], cv = $('incCv' + side), ctx = cv.getContext('2d'), v = view(cv);
      ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
      if (!d) { drawScene(ctx, v, null); continue; }
      const N = d.frames.length, fi = Math.min(N - 1, Math.floor(st.t)), frac = st.t - fi;
      drawScene(ctx, v, d.signals[fi]); drawVehicles(ctx, v, d, fi, frac);
      $('incNow' + side).textContent = d.queues[fi];
    }
    if (L) {
      const fi = Math.min(L.frames.length - 1, Math.floor(st.t)), sec = st.idx.start + fi;
      $('incClock').textContent = `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, '0')}`;
      $('incSeek').value = fi;
    }
  }

  function fill() {
    const run = st.idx.runs[`${st.lane}_${st.kind}`];
    for (const side of ['L', 'R']) {
      const m = run[sides[side]];
      $('incWait' + side).textContent = m.avgWait.toFixed(1) + ' s';
      $('incP95' + side).textContent = Math.round(m.p95Wait) + ' s';
      $('incThr' + side).textContent = Math.round(m.throughput).toLocaleString('en');
      $('incDet' + side).textContent = Math.round(m.detours);
    }
    const a = run.actuated.avgWait, b = run.adqn.avgWait, f = run.fixed.avgWait, pct = (b - a) / a * 100, box = $('incVerdict');
    box.textContent = '';
    const strong = document.createElement('b');
    strong.textContent = `Adaptive DQN: ${pct < 0 ? '−' : '+'}${Math.abs(pct).toFixed(0)}% waiting time`;
    box.appendChild(strong);
    box.appendChild(document.createTextNode(` compared with Actuated (${a.toFixed(1)} s → ${b.toFixed(1)} s per vehicle; fixed-time ${f.toFixed(1)} s). ` +
      `Average of 3 traffic seeds, whole simulated hour.`));
    box.className = 'verdict ' + (pct < -2 ? 'good' : pct > 2 ? 'bad' : '');
    const spec = st.idx.kinds[st.kind];
    $('incWhat').textContent = (st.kind === 'accident'
      ? `Crash ${spec.dist} m before the stop line, minutes ${spec.start / 60}–${spec.end / 60}`
      : `Lane dug up for the last ${spec.length} m, minutes ${spec.start / 60}–${spec.end / 60}`) + ' · ' + st.idx.lanes[st.lane];
    $('incLane').value = st.lane;
  }
  async function select() {
    $('incStage').classList.add('loading');
    fill();
    const [l, r] = await Promise.all([load(st.lane, st.kind, sides.L), load(st.lane, st.kind, sides.R)]);
    st.data = { L: l, R: r };
    $('incStage').classList.remove('loading');
    $('incSeek').max = l.frames.length - 1;
    for (const b of $('incKind').querySelectorAll('button')) b.setAttribute('aria-pressed', b.dataset.k === st.kind ? 'true' : 'false');
    draw();
  }

  function pick(ev, cv) {                    // nearest approach lane to the click
    const r = cv.getBoundingClientRect(), v = view(cv);
    const x = (ev.clientX - r.left - v.ox) / v.s, y = -(ev.clientY - r.top - v.oy) / v.s;
    let best = null, bd = 1e9;
    for (const l of st.net.lanes) {
      if (!isIncoming(l)) continue;
      for (let i = 0; i < l.shape.length - 1; i++) {
        const [x1, y1] = l.shape[i], [x2, y2] = l.shape[i + 1], dx = x2 - x1, dy = y2 - y1;
        const f = Math.max(0, Math.min(1, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)));
        const d = Math.hypot(x - x1 - f * dx, y - y1 - f * dy);
        if (d < bd) { bd = d; best = l.id; }
      }
    }
    return bd < 4 ? best : null;
  }

  let last = performance.now(), inView = true;
  function loop(now) {
    const dt = Math.max(0, Math.min(0.1, (now - last) / 1000)); last = now;
    if (st.playing && inView && st.data.L) {
      st.t += dt * st.speed; const N = st.data.L.frames.length;
      if (st.t >= N - 1) st.t = 0;
      draw();
    }
    requestAnimationFrame(loop);
  }
  function buildControls() {
    const sel = $('incLane');
    for (const [id, name] of Object.entries(st.idx.lanes)) {
      const o = document.createElement('option'); o.value = id; o.textContent = `${id} · ${name}`; sel.appendChild(o);
    }
    sel.addEventListener('change', () => { st.lane = sel.value; st.t = 0; select(); });
    $('incKind').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; st.kind = b.dataset.k; st.t = 0; select(); });
    for (const side of ['L', 'R']) {
      const cv = $('incCv' + side);
      cv.addEventListener('click', e => { const id = pick(e, cv); if (id) { st.lane = id; st.t = 0; select(); } });
      cv.addEventListener('mousemove', e => { const id = pick(e, cv); if (id !== st.hover) { st.hover = id; cv.style.cursor = id ? 'pointer' : 'default'; if (!st.playing) draw(); } });
      cv.addEventListener('mouseleave', () => { st.hover = null; });
    }
    $('incPlay').addEventListener('click', () => { st.playing = !st.playing; $('incPlay').textContent = st.playing ? 'Pause' : 'Play'; });
    $('incSeek').addEventListener('input', e => { st.t = +e.target.value; draw(); });
    $('incSpeed').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return; st.speed = +b.dataset.s;
      for (const x of $('incSpeed').querySelectorAll('button')) x.setAttribute('aria-pressed', x === b ? 'true' : 'false');
    });
    window.addEventListener('resize', draw);
    try { new IntersectionObserver(es => { inView = es.some(x => x.isIntersecting); }).observe($('incStage')); } catch (e) { /* ok */ }
  }

  Promise.all([getJSON('data/network.json'), getJSON('data/incidents/index.json')]).then(([net, idx]) => {
    st.net = net; st.idx = idx;
    buildControls(); select(); requestAnimationFrame(loop);
  }).catch(err => {
    $('incStage').textContent = 'Could not load the incident recordings (' + err.message + '). Open the site through a web server or Vercel, not as a local file.';
  });
})();
