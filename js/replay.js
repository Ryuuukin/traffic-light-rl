/* SUMO replay viewer: two controllers on the same recorded traffic.
 * Data: data/network.json, data/replays/index.json, data/replays/<scenario>_<controller>.json */
(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const COLORS = { fixed: '#4b93e0', lqf: '#c76ba8', actuated: '#d9822a', q: '#1fae96', dqn: '#9479ec', adqn: '#2ed3b7' };
  const NAMES = { fixed: 'Fixed-time', lqf: 'Longest queue', actuated: 'Actuated', q: 'Q-learning', dqn: 'DQN', adqn: 'Adaptive DQN' };
  const DESC = {
    fixed: 'Fixed cycle from Webster’s method',
    lqf: 'Rule: green to the longest queue',
    actuated: 'Rule: keep green while cars arrive',
    q: 'RL agent: table with 3,072 states',
    dqn: 'RL agent: neural network (keep / next phase)',
    adqn: 'RL agent: picks any phase, sees waiting times, traffic tempo and blocked lanes'
  };
  const SCEN = ['low', 'medium', 'peak', 'unbalanced', 'heldout'];
  const SHORT = { low: 'Off-peak', medium: 'Medium', peak: 'Peak hour', unbalanced: 'Unbalanced', heldout: 'Shifting rush' };
  const getJSON = url => fetch(url).then(r => { if (!r.ok) throw new Error(url + ' ' + r.status); return r.json(); });
  const cache = {};
  const load = (sc, k) => cache[sc + '_' + k] || (cache[sc + '_' + k] = getJSON(`data/replays/${sc}_${k}.json`).then(prep));

  // index frames by vehicle number for smooth interpolation
  function prep(d) {
    d.maps = d.frames.map(fr => { const m = new Map(); for (let i = 0; i < fr.length; i += 5) m.set(fr[i], i); return m; });
    return d;
  }

  const st = { sc: 'peak', left: 'fixed', right: 'dqn', t: 0, playing: true, speed: 4, data: {}, net: null, idx: null };
  const DPR = Math.min(2, window.devicePixelRatio || 1);
  const RANGE = 125;

  function view(cv) {
    const W = cv.clientWidth || 480, H = W;
    if (cv.width !== Math.round(W * DPR)) { cv.width = Math.round(W * DPR); cv.height = Math.round(H * DPR); }
    const [cx, cy] = st.net.center, s = W / (2 * RANGE);
    return { W, H, s, ox: W / 2 - cx * s, oy: H / 2 + cy * s, cx, cy };
  }
  function laneEnd(l) {
    const p = l.shape, a = p[p.length - 2], b = p[p.length - 1];
    const dx = b[0] - a[0], dy = b[1] - a[1], n = Math.hypot(dx, dy) || 1;
    return { x: b[0], y: b[1], ux: dx / n, uy: dy / n };
  }
  function drawScene(ctx, v, signal) {
    const P = (x, y) => [v.ox + x * v.s, v.oy - y * v.s];
    ctx.fillStyle = '#13233a'; ctx.fillRect(0, 0, v.W, v.H);
    ctx.fillStyle = '#2b3b50'; ctx.beginPath();
    st.net.junction.forEach(([x, y], i) => { const [a, b] = P(x, y); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); });
    ctx.closePath(); ctx.fill();
    for (const l of st.net.lanes) {
      ctx.strokeStyle = l.bus ? '#33405e' : '#2b3b50'; ctx.lineWidth = Math.max(1, l.width * v.s - 1.2);
      ctx.beginPath(); l.shape.forEach(([x, y], i) => { const [a, b] = P(x, y); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); }); ctx.stroke();
    }
    ctx.fillStyle = '#7f8da3'; ctx.font = `600 ${Math.max(10, v.W / 40)}px Inter, system-ui, sans-serif`; ctx.textAlign = 'center';
    const lab = (t, dx, dy) => { const [a, b] = P(v.cx + dx, v.cy + dy); ctx.fillText(t, a, b); };
    lab('Abay Ave', -RANGE * 0.62, 18); lab('Abay Ave', RANGE * 0.62, -22);
    ctx.save(); const [sx, sy] = P(v.cx - 17, v.cy + RANGE * 0.62); ctx.translate(sx, sy); ctx.rotate(-Math.PI / 2); ctx.fillText('Seifullin Ave', 0, 0); ctx.restore();
    for (const l of st.net.lanes) {
      if (!l.links || !l.links.length) continue;
      const e = laneEnd(l), ch = l.links.map(i => signal[i]);
      ctx.strokeStyle = ch.some(c => c === 'G' || c === 'g') ? '#4cdb94' : ch.some(c => c === 'y') ? '#fdb05a' : '#f26b6b';
      const [px, py] = P(e.x, e.y), nx = -e.uy, ny = e.ux, hw = l.width * v.s / 2 - 0.5;
      ctx.lineWidth = Math.max(2.5, v.s * 1.4);
      ctx.beginPath(); ctx.moveTo(px + nx * hw, py - ny * hw); ctx.lineTo(px - nx * hw, py + ny * hw); ctx.stroke();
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
  function drawSpark() {
    const cv = $('spark'), W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== Math.round(W * DPR)) { cv.width = Math.round(W * DPR); cv.height = Math.round(H * DPR); }
    const ctx = cv.getContext('2d'); ctx.setTransform(DPR, 0, 0, DPR, 0, 0); ctx.clearRect(0, 0, W, H);
    const L = st.data.left, R = st.data.right; if (!L || !R) return;
    const max = Math.max(10, ...L.queues, ...R.queues) * 1.1, n = L.queues.length;
    const pad = { l: 34, r: 8, t: 8, b: 18 };
    const X = i => pad.l + i / (n - 1) * (W - pad.l - pad.r), Y = q => H - pad.b - q / max * (H - pad.t - pad.b);
    ctx.strokeStyle = '#22385a'; ctx.lineWidth = 1; ctx.fillStyle = '#7f8da3'; ctx.font = '11px Inter, system-ui, sans-serif'; ctx.textAlign = 'right';
    for (const f of [0, 0.5, 1]) { const q = Math.round(max * f / 1.1); ctx.beginPath(); ctx.moveTo(pad.l, Y(q)); ctx.lineTo(W - pad.r, Y(q)); ctx.stroke(); ctx.fillText(q, pad.l - 6, Y(q) + 4); }
    ctx.textAlign = 'left'; ctx.fillText('15:00', pad.l, H - 4); ctx.textAlign = 'right'; ctx.fillText('20:00', W - pad.r, H - 4);
    for (const [d, k] of [[L, st.left], [R, st.right]]) {
      ctx.strokeStyle = COLORS[k]; ctx.lineWidth = 2; ctx.beginPath();
      d.queues.forEach((q, i) => (i ? ctx.lineTo(X(i), Y(q)) : ctx.moveTo(X(i), Y(q)))); ctx.stroke();
    }
    const px = X(Math.min(n - 1, st.t)); ctx.strokeStyle = '#f4f7fb'; ctx.globalAlpha = 0.6; ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke(); ctx.globalAlpha = 1;
  }
  function draw() {
    const L = st.data.left, R = st.data.right; if (!L || !R) return;
    const N = L.frames.length, fi = Math.min(N - 1, Math.floor(st.t)), frac = st.t - fi;
    for (const [side, d] of [['L', L], ['R', R]]) {
      const cv = $('cv' + side), ctx = cv.getContext('2d'), v = view(cv);
      ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
      drawScene(ctx, v, d.signals[fi]); drawVehicles(ctx, v, d, fi, frac);
      $('now' + side).textContent = d.queues[fi];
    }
    const sec = st.idx.start + fi;
    $('clock').textContent = `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, '0')}`;
    $('seek').value = fi;
    drawSpark();
  }

  function fillSide(side, key) {
    const run = st.idx.runs[`${st.sc}_${key}`], ten = st.idx.tenSeeds[`${st.sc}_${key}`];
    $('dot' + side).style.background = COLORS[key];
    $('sel' + side).value = key;
    $('desc' + side).textContent = DESC[key];
    $('wait' + side).textContent = run.avgWait.toFixed(1) + ' s';
    $('thr' + side).textContent = Math.round(run.throughput).toLocaleString('en');
    $('stops' + side).textContent = run.stopsPerVeh.toFixed(2);
    $('ten' + side).textContent = ten.avgWait.toFixed(1) + ' s';
  }
  function compare() {
    const a = st.idx.runs[`${st.sc}_${st.left}`].avgWait, b = st.idx.runs[`${st.sc}_${st.right}`].avgWait;
    const pct = (b - a) / a * 100, box = $('verdict');
    box.textContent = '';
    const strong = document.createElement('b');
    if (st.left === st.right) { box.textContent = 'Pick two different controllers to compare them.'; return; }
    strong.textContent = `${NAMES[st.right]}: ${pct < 0 ? '−' : '+'}${Math.abs(pct).toFixed(0)}% waiting time`;
    box.appendChild(strong);
    box.appendChild(document.createTextNode(` compared with ${NAMES[st.left]} over this simulated hour (${a.toFixed(1)} s → ${b.toFixed(1)} s per vehicle).`));
    box.className = 'verdict ' + (pct < -2 ? 'good' : pct > 2 ? 'bad' : '');
  }
  async function select() {
    $('stage').classList.add('loading');
    const [l, r] = await Promise.all([load(st.sc, st.left), load(st.sc, st.right)]);
    st.data = { left: l, right: r };
    fillSide('L', st.left); fillSide('R', st.right); compare();
    $('stage').classList.remove('loading');
    $('seek').max = l.frames.length - 1;
    for (const b of $('scenSeg').querySelectorAll('button')) b.setAttribute('aria-pressed', b.dataset.s === st.sc ? 'true' : 'false');
    draw();
  }

  let last = performance.now(), inView = true;
  function loop(now) {
    const dt = Math.max(0, Math.min(0.1, (now - last) / 1000)); last = now;
    if (st.playing && inView && st.data.left) {
      st.t += dt * st.speed; const N = st.data.left.frames.length;
      if (st.t >= N - 1) st.t = 0;
      draw();
    }
    requestAnimationFrame(loop);
  }

  // ---- controls
  function buildControls() {
    const seg = $('scenSeg');
    for (const sc of SCEN) {
      const b = document.createElement('button'); b.dataset.s = sc; b.textContent = SHORT[sc];
      b.title = st.idx.scenarios[sc]; seg.appendChild(b);
    }
    seg.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; st.sc = b.dataset.s; st.t = 0; select(); });
    for (const side of ['L', 'R']) {
      const sel = $('sel' + side);
      for (const k of st.idx.controllers) { const o = document.createElement('option'); o.value = k; o.textContent = NAMES[k]; sel.appendChild(o); }
      sel.addEventListener('change', () => { st[side === 'L' ? 'left' : 'right'] = sel.value; select(); });
    }
    $('play').addEventListener('click', () => { st.playing = !st.playing; $('play').textContent = st.playing ? 'Pause' : 'Play'; });
    $('seek').addEventListener('input', e => { st.t = +e.target.value; draw(); });
    $('speedSeg').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return; st.speed = +b.dataset.s;
      for (const x of $('speedSeg').querySelectorAll('button')) x.setAttribute('aria-pressed', x === b ? 'true' : 'false');
    });
    window.addEventListener('resize', draw);
    try { new IntersectionObserver(es => { inView = es.some(x => x.isIntersecting); }).observe($('stage')); } catch (e) { /* ok */ }
  }

  Promise.all([getJSON('data/network.json'), getJSON('data/replays/index.json')]).then(([net, idx]) => {
    st.net = net; st.idx = idx;
    buildControls(); select(); requestAnimationFrame(loop);
  }).catch(err => {
    $('stage').textContent = 'Could not load the SUMO recordings (' + err.message + '). Open the site through a web server or Vercel, not as a local file.';
  });
})();
