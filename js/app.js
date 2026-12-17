/* Page logic: live demo, training, benchmark, validation checks. */
(function () {
  'use strict';
  const T = window.TrafficRL, C = window.Charts, CFG = T.CFG;
  const $ = id => document.getElementById(id);
  const COLORS = { fixed: '#4b93e0', rule: '#d9822a', q: '#1fae96', dqn: '#9479ec' };
  const NAMES = { fixed: 'Fixed-time', rule: 'Rule-based', q: 'Q-learning', dqn: 'DQN' };
  const agents = { q: null, dqn: null };
  const trainInfo = {};

  // ---------- helpers ----------
  const fmtClock = s => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');
  const phaseName = p => p === 0 ? 'N–S' : 'E–W';
  const planCache = {};
  const planFor = key => planCache[key] || (planCache[key] = T.websterPlan(key));
  // fixed-time controller that picks the plan for whichever scenario it is run on
  const fixedAny = { act: env => (env.greenTime >= planFor(env.scenarioKey).greens[env.phase] ? 1 : 0) };
  const ruleCtl = new T.RuleBased();
  function controllerFor(kind, key) {
    if (kind === 'fixed') return new T.FixedTime(planFor(key));
    if (kind === 'rule') return ruleCtl;
    return agents[kind];
  }

  // ======================================================================
  // LIVE DEMO
  // ======================================================================
  const canvas = $('sim'), ctx = canvas.getContext('2d');
  const S = 640, DPR = 2;
  canvas.width = S * DPR; canvas.height = S * DPR; ctx.scale(DPR, DPR);
  const c = S / 2, half = 38, laneOff = 19, carW = 16, carL = 26, gapL = 32;

  const demo = { kind: 'q', scen: 'peak', seed: T.EVAL_SEEDS[0], speed: 5, playing: true, env: null, acc: 0, movers: [], last: null, finished: false };

  const scenSel = $('scenSel');
  for (const k of T.EVAL_SCENARIOS) {
    const o = document.createElement('option'); o.value = k; o.textContent = T.SCENARIOS[k].name; scenSel.appendChild(o);
  }
  scenSel.value = demo.scen;

  function resetDemo() {
    demo.env = new T.Intersection(demo.scen, demo.seed);
    demo.acc = 0; demo.movers = []; demo.last = null; demo.finished = false;
    updateStats(); draw();
  }

  function demoTick() {
    const env = demo.env, ctl = controllerFor(demo.kind, demo.scen);
    let sw = false, info;
    if (env.mode !== 'green') info = { type: 'transition' };
    else if (env.forcedSwitch()) { sw = true; info = { type: 'max' }; }
    else if (!env.canDecide()) info = { type: 'min' };
    else { sw = ctl.act(env) === 1; info = { type: 'decide', sw, detail: explain(env) }; }
    env.tick(sw);
    for (const lane of env.lastDepartures) demo.movers.push({ lane, d: 0 });
    demo.last = info;
    if (env.done()) { demo.finished = true; demo.playing = false; $('playBtn').textContent = 'Play'; }
  }

  function explain(env) {
    const q = env.queueLens(), g = T.PHASE_LANES[env.phase], r = T.PHASE_LANES[1 - env.phase];
    const gq = q[g[0]] + q[g[1]], rq = q[r[0]] + q[r[1]];
    if (demo.kind === 'fixed') { const p = planFor(demo.scen); return `Webster plan: N–S ${p.greens[0]} s, E–W ${p.greens[1]} s green (cycle ≈ ${p.cycle} s).`; }
    if (demo.kind === 'rule') return `Waiting on green: ${gq}, on red: ${rq}. Switch only when the green queue is empty.`;
    if (demo.kind === 'q') {
      const a = agents.q, s = a.stateOf(env);
      return `Q(keep) = ${a.Q[2 * s].toFixed(2)}, Q(switch) = ${a.Q[2 * s + 1].toFixed(2)}. The higher value wins.`;
    }
    const o = agents.dqn.net.predict(agents.dqn.stateOf(env));
    return `Network output: Q(keep) = ${o[0].toFixed(2)}, Q(switch) = ${o[1].toFixed(2)}.`;
  }

  function updateStats() {
    const env = demo.env, m = env.metrics();
    $('mTime').textContent = fmtClock(env.t);
    $('mWait').textContent = m.avgWait.toFixed(1) + ' s';
    $('mQueue').textContent = env.totalQueue();
    $('mThr').textContent = env.departed;
    const box = $('decision'); box.textContent = '';
    const head = document.createElement('div'), sub = document.createElement('div');
    const b = document.createElement('b');
    const L = demo.last;
    if (demo.finished) { b.textContent = 'Hour complete. '; head.appendChild(b); head.appendChild(document.createTextNode(`Average waiting time ${m.avgWait.toFixed(1)} s, ${env.departed} vehicles served. Try another controller on the same traffic.`)); }
    else if (!L) head.textContent = 'Press play to start.';
    else if (L.type === 'transition') { b.textContent = env.mode === 'yellow' ? 'Yellow' : 'All-red'; head.appendChild(b); head.appendChild(document.createTextNode(' — safe change of phase (5 s, nobody moves).')); }
    else if (L.type === 'min') { b.textContent = `Keep ${phaseName(env.phase)} green`; head.appendChild(b); head.appendChild(document.createTextNode(` — minimum green (${CFG.minGreen} s) not reached yet.`)); }
    else if (L.type === 'max') { b.textContent = 'Switch'; head.appendChild(b); head.appendChild(document.createTextNode(` — maximum green (${CFG.maxGreen} s) reached.`)); }
    else { b.textContent = L.sw ? 'Decision: switch' : `Decision: keep ${phaseName(env.phase)} green`; head.appendChild(b); sub.textContent = L.detail; }
    box.appendChild(head); box.appendChild(sub);
  }

  // drawing ---------------------------------------------------------------
  function rr(x, y, w, h, r) { ctx.beginPath(); ctx.roundRect(x, y, w, h, r); ctx.fill(); }
  // lane geometry: queue position k → car rect; direction of travel
  function laneGeom(i) {
    // 0: from north heading south (west half of the N–S road), queue extends upward
    if (i === 0) return { pos: k => [c - laneOff - carW / 2, c - half - 6 - carL - k * gapL, carW, carL], move: d => [c - laneOff - carW / 2, c - half - 6 - carL + d, carW, carL] };
    if (i === 1) return { pos: k => [c + laneOff - carW / 2, c + half + 6 + k * gapL, carW, carL], move: d => [c + laneOff - carW / 2, c + half + 6 - d, carW, carL] };
    if (i === 2) return { pos: k => [c + half + 6 + k * gapL, c - laneOff - carW / 2, carL, carW], move: d => [c + half + 6 - d, c - laneOff - carW / 2, carL, carW] };
    return { pos: k => [c - half - 6 - carL - k * gapL, c + laneOff - carW / 2, carL, carW], move: d => [c - half - 6 - carL + d, c + laneOff - carW / 2, carL, carW] };
  }
  const GEOM = [0, 1, 2, 3].map(laneGeom);
  function lightState(i) {
    const env = demo.env, served = T.PHASE_LANES[env.phase].includes(i);
    if (!served) return 'red';
    return env.mode === 'green' ? 'green' : env.mode === 'yellow' ? 'yellow' : 'red';
  }
  function draw() {
    const env = demo.env;
    ctx.clearRect(0, 0, S, S);
    ctx.fillStyle = '#13233a'; ctx.fillRect(0, 0, S, S);
    ctx.fillStyle = '#2b3b50';
    ctx.fillRect(c - half, 0, half * 2, S); ctx.fillRect(0, c - half, S, half * 2);
    // centre dashes
    ctx.strokeStyle = 'rgba(232,237,243,.55)'; ctx.lineWidth = 2; ctx.setLineDash([16, 14]);
    ctx.beginPath();
    ctx.moveTo(c, 0); ctx.lineTo(c, c - half - 4); ctx.moveTo(c, c + half + 4); ctx.lineTo(c, S);
    ctx.moveTo(0, c); ctx.lineTo(c - half - 4, c); ctx.moveTo(c + half + 4, c); ctx.lineTo(S, c);
    ctx.stroke(); ctx.setLineDash([]);
    // stop lines on incoming halves
    ctx.fillStyle = '#e8edf3';
    ctx.fillRect(c - half, c - half - 4, half, 3); ctx.fillRect(c, c + half + 1, half, 3);
    ctx.fillRect(c + half + 1, c - half, 3, half); ctx.fillRect(c - half - 4, c, 3, half);
    // queues
    const q = env.queueLens();
    ctx.font = '600 13px Inter, system-ui, sans-serif';
    for (let i = 0; i < 4; i++) {
      const st = lightState(i), color = st === 'green' ? '#5aa7f5' : '#fdb05a';
      const maxVis = 7, n = Math.min(q[i], maxVis);
      ctx.fillStyle = color;
      for (let k = 0; k < n; k++) { const [x, y, w, h] = GEOM[i].pos(k); rr(x, y, w, h, 5); }
      if (q[i] > maxVis) {
        const [x, y, w, h] = GEOM[i].pos(maxVis);
        ctx.fillStyle = '#f4f7fb'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText('+' + (q[i] - maxVis), x + w / 2, y + h / 2);
      }
    }
    // movers through the junction
    ctx.fillStyle = '#c9d4e2';
    for (const m of demo.movers) { const [x, y, w, h] = GEOM[m.lane].move(m.d); rr(x, y, w, h, 5); }
    // signal heads
    const heads = [[c - half - 30, c - half - 30], [c + half + 8, c + half + 8], [c + half + 8, c - half - 30], [c - half - 30, c + half + 8]];
    for (let i = 0; i < 4; i++) {
      const [x, y] = heads[i], st = lightState(i);
      ctx.fillStyle = '#0a1220'; rr(x, y, 22, 22, 6);
      ctx.fillStyle = st === 'green' ? '#4cdb94' : st === 'yellow' ? '#fdb05a' : '#f26b6b';
      ctx.beginPath(); ctx.arc(x + 11, y + 11, 7, 0, Math.PI * 2); ctx.fill();
    }
    // labels
    ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = '#a9b6c9'; ctx.font = '600 12px Inter, system-ui, sans-serif';
    ctx.fillText('N', c + half + 10, 20); ctx.fillText('S', c - half - 20, S - 12); ctx.fillText('E', S - 20, c - half - 10); ctx.fillText('W', 12, c + half + 22);
    ctx.font = '600 14px Inter, system-ui, sans-serif'; ctx.fillStyle = '#f4f7fb';
    const label = env.mode === 'green' ? `${phaseName(env.phase)} green · ${env.greenTime} s` : env.mode === 'yellow' ? `${phaseName(env.phase)} yellow` : 'All-red';
    ctx.fillText(label, 16, S - 40);
    ctx.fillStyle = COLORS[demo.kind]; ctx.fillText(NAMES[demo.kind], 16, S - 18);
    ctx.fillStyle = '#a9b6c9'; ctx.textAlign = 'right'; ctx.fillText(T.SCENARIOS[demo.scen].short + ' · ' + fmtClock(env.t), S - 16, S - 18);
  }

  let lastFrame = performance.now();
  function frame(now) {
    const dt = Math.max(0, Math.min(0.1, (now - lastFrame) / 1000)); lastFrame = now;
    if (demo.playing && demo.env && !demo.finished && agentReady(demo.kind)) {
      demo.acc += dt * demo.speed;
      let n = 0;
      while (demo.acc >= 1 && n < 200 && !demo.finished) { demoTick(); demo.acc -= 1; n++; }
      const step = dt * demo.speed * 70;  // pixels per simulated second ≈ 70
      for (const m of demo.movers) m.d += step;
      demo.movers = demo.movers.filter(m => m.d < S);
      if (demo.movers.length > 80) demo.movers.splice(0, demo.movers.length - 80);
      draw(); updateStats();
    }
    requestAnimationFrame(frame);
  }
  const agentReady = k => (k === 'fixed' || k === 'rule' || agents[k]);

  $('ctrlSeg').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b || b.disabled) return;
    demo.kind = b.dataset.c;
    for (const x of $('ctrlSeg').querySelectorAll('button')) x.setAttribute('aria-pressed', x === b ? 'true' : 'false');
    demo.playing = true; $('playBtn').textContent = 'Pause';
    resetDemo();
  });
  scenSel.addEventListener('change', () => { demo.scen = scenSel.value; demo.playing = true; $('playBtn').textContent = 'Pause'; resetDemo(); });
  $('playBtn').addEventListener('click', () => {
    if (demo.finished) resetDemo();
    demo.playing = !demo.playing; $('playBtn').textContent = demo.playing ? 'Pause' : 'Play';
  });
  $('resetBtn').addEventListener('click', () => { resetDemo(); demo.playing = true; $('playBtn').textContent = 'Pause'; });
  $('speedSeg').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    demo.speed = +b.dataset.s;
    for (const x of $('speedSeg').querySelectorAll('button')) x.setAttribute('aria-pressed', x === b ? 'true' : 'false');
  });

  // ======================================================================
  // TRAINING
  // ======================================================================
  const refCache = {};
  function baselineRefs(epLen) {
    if (!refCache[epLen]) refCache[epLen] = [
      { name: 'Fixed-time', color: COLORS.fixed, y: T.validationScore(fixedAny, epLen) },
      { name: 'Rule-based', color: COLORS.rule, y: T.validationScore(ruleCtl, epLen) }
    ];
    return refCache[epLen];
  }
  function drawCurve(kind, val, epLen, bestEp) {
    const pts = val.map(v => ({ x: v.ep, y: v.score }));
    if (!pts.length) return;
    const best = val.find(v => v.ep === bestEp);
    C.lineChart($(kind === 'q' ? 'qChart' : 'dqnChart'), {
      series: [{ name: NAMES[kind], color: COLORS[kind], points: pts, best: best && { x: best.ep, y: best.score } }],
      refs: baselineRefs(epLen), xLabel: 'episode', xName: 'Episode', xMax: kind === 'q' ? 3000 : 150,
      fmt: v => v.toFixed(1) + ' s', aria: NAMES[kind] + ' validation waiting time by episode'
    });
  }

  function makeWorker() { try { return new Worker('js/worker.js'); } catch (e) { return null; } }

  function train(kind) {
    return new Promise(resolve => {
      const btn = $(kind === 'q' ? 'trainQ' : 'trainDQN'), prog = $(kind === 'q' ? 'qProg' : 'dqnProg'), status = $(kind === 'q' ? 'qStatus' : 'dqnStatus');
      btn.disabled = true;
      status.textContent = 'Training…';
      const onProgress = d => {
        prog.style.width = (100 * d.ep / d.episodes) + '%';
        status.textContent = `Episode ${d.ep} / ${d.episodes} · best validation wait ${isFinite(d.best) ? d.best.toFixed(1) + ' s' : '—'} · ${d.seconds.toFixed(1)} s`;
        drawCurve(kind, d.val, kind === 'q' ? 3600 : 1800, d.bestEp);
      };
      const onDone = d => {
        const agent = kind === 'q' ? new T.QLearningAgent() : new T.DQNAgent();
        T.restore(agent, d.snap);
        agents[kind] = agent;
        trainInfo[kind] = { seconds: d.seconds, bestEp: d.bestEp, best: d.best, statesVisited: d.statesVisited, episodes: d.episodes };
        prog.style.width = '100%';
        status.textContent = `Done in ${d.seconds.toFixed(1)} s · best version from episode ${d.bestEp} (validation wait ${d.best.toFixed(1)} s)` +
          (d.statesVisited ? ` · ${d.statesVisited} of ${T.N_STATES} states visited` : '');
        drawCurve(kind, d.val, d.epLen, d.bestEp);
        btn.disabled = false; btn.textContent = 'Retrain';
        const segBtn = document.querySelector(`#ctrlSeg button[data-c="${kind}"]`);
        segBtn.disabled = false;
        $(kind === 'q' ? 'qLbl' : 'dqnLbl').textContent = 'trained';
        if (demo.kind === kind) resetDemo();
        resolve();
      };
      const w = makeWorker();
      if (w) {
        w.onmessage = e => { if (e.data.type === 'progress') onProgress(e.data); else { onDone(e.data); w.terminate(); } };
        w.onerror = () => { w.terminate(); trainInline(kind, onProgress, onDone); };
        w.postMessage({ kind });
      } else trainInline(kind, onProgress, onDone);
    });
  }
  // Fallback when Web Workers are unavailable (e.g. opened as a local file)
  function trainInline(kind, onProgress, onDone) {
    const tr = new T.Trainer(kind), t0 = performance.now();
    const chunk = () => {
      const start = performance.now();
      while (!tr.done() && performance.now() - start < 30) tr.step();
      const d = { ep: tr.ep, episodes: tr.episodes, val: tr.val, best: tr.best, bestEp: tr.bestEp, seconds: (performance.now() - t0) / 1000 };
      if (tr.done()) onDone({ ...d, snap: tr.snap, epLen: tr.epLen, statesVisited: tr.agent.statesVisited ? tr.agent.statesVisited() : null });
      else { onProgress(d); setTimeout(chunk, 0); }
    };
    chunk();
  }
  $('trainQ').addEventListener('click', () => train('q'));
  $('trainDQN').addEventListener('click', () => { $('dqnChart').textContent = ''; train('dqn'); });

  // ======================================================================
  // BENCHMARK
  // ======================================================================
  const bench = { results: null };
  const METRICS = {
    avgWait: { fmt: v => v.toFixed(1) + ' s', tick: v => v + ' s', better: 'low' },
    avgQueue: { fmt: v => v.toFixed(1), tick: v => v, better: 'low' },
    throughput: { fmt: v => Math.round(v).toString(), tick: v => v, better: 'high' },
    stopRate: { fmt: v => Math.round(v * 100) + '%', tick: v => Math.round(v * 100) + '%', better: 'low' }
  };
  function runBenchmark() {
    const kinds = ['fixed', 'rule'].concat(agents.q ? ['q'] : [], agents.dqn ? ['dqn'] : []);
    const jobs = []; for (const k of kinds) for (const s of T.EVAL_SCENARIOS) jobs.push([k, s]);
    const res = {}; for (const k of kinds) res[k] = {};
    const btn = $('benchBtn'), st = $('benchStatus'); btn.disabled = true;
    let i = 0;
    const next = () => {
      if (i >= jobs.length) { bench.results = { kinds, res }; btn.disabled = false; btn.textContent = 'Run again'; st.textContent = `${kinds.length} controllers × 5 scenarios × 10 unseen seeds`; renderBench(); return; }
      const [k, s] = jobs[i++];
      st.textContent = `Running ${NAMES[k]} on ${T.SCENARIOS[s].short}… (${i}/${jobs.length})`;
      setTimeout(() => {
        const rows = T.EVAL_SEEDS.map(seed => T.runEpisode(new T.Intersection(s, seed), controllerFor(k, s)));
        const agg = {};
        for (const m of Object.keys(rows[0])) {
          const v = rows.map(r => r[m]), mean = v.reduce((a, b) => a + b, 0) / v.length;
          agg[m] = { mean, std: Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1)) };
        }
        res[k][s] = agg; next();
      }, 0);
    };
    next();
  }
  function renderBench() {
    if (!bench.results) return;
    const { kinds, res } = bench.results, metric = $('metricSel').value, M = METRICS[metric];
    // legend
    const lg = $('benchLegend'); lg.textContent = '';
    for (const k of kinds) { const s = document.createElement('span'), i = document.createElement('i'); i.style.background = COLORS[k]; s.appendChild(i); s.appendChild(document.createTextNode(NAMES[k])); lg.appendChild(s); }
    C.barChart($('benchChart'), {
      categories: T.EVAL_SCENARIOS.map(s => T.SCENARIOS[s].short),
      series: kinds.map(k => ({ name: NAMES[k], color: COLORS[k], values: T.EVAL_SCENARIOS.map(s => res[k][s][metric]) })),
      fmt: M.fmt, tick: M.tick, aria: 'Benchmark results by scenario and controller'
    });
    // table
    const tw = $('benchTable'); tw.textContent = '';
    const tbl = document.createElement('table'); tbl.className = 'res';
    const hr = tbl.insertRow(); const th0 = document.createElement('th'); th0.textContent = 'Scenario'; hr.appendChild(th0);
    for (const k of kinds) { const th = document.createElement('th'); th.textContent = NAMES[k]; hr.appendChild(th); }
    for (const s of T.EVAL_SCENARIOS) {
      const tr = tbl.insertRow(); const td0 = tr.insertCell(); td0.textContent = T.SCENARIOS[s].name;
      const vals = kinds.map(k => res[k][s][metric].mean);
      const bestV = M.better === 'low' ? Math.min(...vals) : Math.max(...vals);
      kinds.forEach((k, j) => {
        const td = tr.insertCell(), v = res[k][s][metric];
        td.textContent = M.fmt(v.mean) + ' ± ' + M.fmt(v.std);
        if (Math.abs(vals[j] - bestV) < 1e-9) td.className = 'best';
        if (k !== 'fixed') {
          const base = res.fixed[s][metric].mean, d = document.createElement('span'); d.className = 'd';
          const pct = base ? (v.mean - base) / base * 100 : 0;
          d.textContent = (pct > 0 ? '+' : pct < 0 ? '−' : '') + Math.abs(pct).toFixed(0) + '% vs fixed'; td.appendChild(d);
        }
      });
    }
    tw.appendChild(tbl);
    renderSummary();
  }
  function renderSummary() {
    const { kinds, res } = bench.results, box = $('benchSummary'); box.textContent = '';
    const ul = document.createElement('ul');
    const add = t => { const li = document.createElement('li'); li.textContent = t; ul.appendChild(li); };
    const scen = T.EVAL_SCENARIOS, short = s => T.SCENARIOS[s].short.toLowerCase();
    for (const k of ['q', 'dqn']) {
      if (!kinds.includes(k)) continue;
      const met = [], red = [];
      let beatsRule = 0;
      for (const s of scen) {
        const w = res[k][s].avgWait.mean, wf = res.fixed[s].avgWait.mean;
        const thrOk = res[k][s].throughput.mean >= res.fixed[s].throughput.mean * 0.99;
        const r = (wf - w) / wf * 100; red.push(r);
        if (r >= 10 && thrOk) met.push(short(s));
        if (w < res.rule[s].avgWait.mean) beatsRule++;
      }
      const avg = red.reduce((a, b) => a + b, 0) / red.length;
      add(`RQ1 · ${NAMES[k]}: at least 10% less waiting than tuned fixed-time (without losing throughput) in ${met.length} of 5 scenarios` +
        (met.length ? ` (${met.join(', ')})` : '') + `. Average change vs fixed-time: ${avg > 0 ? '−' : '+'}${Math.abs(avg).toFixed(0)}%. Lower waiting than the rule-based controller in ${beatsRule} of 5 scenarios.`);
    }
    if (kinds.includes('q') && kinds.includes('dqn')) {
      let dqnBetter = 0; for (const s of scen) if (res.dqn[s].avgWait.mean < res.q[s].avgWait.mean) dqnBetter++;
      const tq = trainInfo.q && trainInfo.q.seconds, td = trainInfo.dqn && trainInfo.dqn.seconds;
      add(`RQ2 · DQN has lower waiting time than Q-learning in ${dqnBetter} of 5 scenarios.` + (tq && td ? ` Training took ${td.toFixed(0)} s for DQN versus ${tq.toFixed(1)} s for Q-learning on this device.` : ''));
    } else add('RQ2 · Train the DQN above and run the benchmark again to compare it with Q-learning.');
    add('Results change slightly from one training run to the next; the final report will average several training runs.');
    box.appendChild(ul);
  }
  $('benchBtn').addEventListener('click', runBenchmark);
  $('metricSel').addEventListener('change', renderBench);

  // ======================================================================
  // VALIDATION CHECKS
  // ======================================================================
  function runChecks() {
    if (!document.getElementById('checks')) return;
    const out = [];
    // 1. zero arrivals
    { const env = new T.Intersection('peak', 1); env.sc = { rate: () => [0, 0, 0, 0] };
      const m = T.runEpisode(env, ruleCtl);
      out.push({ ok: env.arrived === 0 && m.avgQueue === 0, t: 'Zero arrivals produce zero queue', d: `arrived ${env.arrived}, average queue ${m.avgQueue}` }); }
    // 2. conservation, every controller type
    { let ok = true, det = [];
      for (const k of ['fixed', 'rule']) for (const s of T.EVAL_SCENARIOS) {
        const env = new T.Intersection(s, 10001); T.runEpisode(env, controllerFor(k, s));
        if (env.arrived !== env.departed + env.totalQueue()) ok = false;
        if (s === 'peak' && k === 'fixed') det.push(`${env.arrived} arrived = ${env.departed} departed + ${env.totalQueue()} still queued`);
      }
      out.push({ ok, t: 'Vehicle conservation: arrived = departed + still queued', d: det[0] + ' (peak, fixed-time); checked on all scenarios' }); }
    // 3. capacity and safety constraints, including a random controller
    { const rng = T.mulberry32(99); const randomCtl = { act: () => (rng() < 0.3 ? 1 : 0) };
      let minG = Infinity, maxG = 0, maxDep = 0, badTrans = 0, maxThrLane = 0;
      for (const [name, ctl] of [['random', randomCtl], ['rule', ruleCtl], ['fixed', fixedAny]]) {
        const env = new T.Intersection('peak', 4242); env.sc = { rate: () => [0.45, 0.45, 0.45, 0.45] }; env.reset();
        let prevMode = 'green', gStart = 0, transLen = 0;
        const perLane = [0, 0, 0, 0];
        while (!env.done()) {
          let sw = false;
          if (env.forcedSwitch()) sw = true; else if (env.canDecide()) sw = ctl.act(env) === 1;
          const gBefore = env.greenTime, modeBefore = env.mode;
          env.tick(sw);
          const laneCounts = [0, 0, 0, 0]; for (const l of env.lastDepartures) { laneCounts[l]++; perLane[l]++; }
          maxDep = Math.max(maxDep, ...laneCounts);
          if (modeBefore === 'green' && env.mode === 'yellow') { minG = Math.min(minG, gBefore); maxG = Math.max(maxG, gBefore); transLen = 0; }
          if (env.mode !== 'green') { transLen++; if (env.lastDepartures.length) badTrans++; }
          if (modeBefore !== 'green' && env.mode === 'green' && transLen !== CFG.yellow + CFG.allRed) badTrans++;
        }
        maxThrLane = Math.max(maxThrLane, ...perLane.map(v => v * 3600 / env.T));
      }
      out.push({ ok: maxDep <= 1 && maxThrLane <= CFG.satFlow * 3600, t: 'Saturation flow respects road capacity', d: `at most 1 vehicle per lane per second; busiest lane ${Math.round(maxThrLane)} veh/h ≤ ${CFG.satFlow * 3600}` });
      out.push({ ok: minG >= CFG.minGreen && maxG <= CFG.maxGreen && badTrans === 0, t: 'Safety constraints hold, even for a random controller', d: `green lasted ${minG}–${maxG} s; every switch had ${CFG.yellow} s yellow + ${CFG.allRed} s all-red with no departures` }); }
    // 4. identical traffic for every controller
    { const arrivals = k => { const env = new T.Intersection('heldout', 10003); const seq = []; while (!env.done()) { env.tick(env.forcedSwitch() || (env.canDecide() && controllerFor(k, 'heldout').act(env) === 1)); seq.push(env.lastArrivals.join('')); } return seq.join('|'); };
      const a = arrivals('fixed'), b = arrivals('rule');
      out.push({ ok: a === b, t: 'Same seed gives every controller identical traffic', d: 'arrival sequence compared second by second (fixed-time vs rule-based)' }); }
    const box = $('checks'); box.textContent = '';
    for (const r of out) {
      const d = document.createElement('div'); d.className = 'check';
      const b = document.createElement('span'); b.className = 'badge ' + (r.ok ? 'pass' : 'fail'); b.textContent = r.ok ? 'PASS' : 'FAIL';
      const p = document.createElement('p'); p.textContent = r.t; const sm = document.createElement('small'); sm.textContent = r.d; p.appendChild(sm);
      d.appendChild(b); d.appendChild(p); box.appendChild(d);
    }
  }

  // ---------- start ----------
  resetDemo();
  requestAnimationFrame(frame);
  setTimeout(runChecks, 50);
  train('q');
})();
