# Traffic Light RL — demo

Live demo of our SIS project: reinforcement-learning traffic lights at **Abay Ave × Seifullin Ave, Almaty**,
simulated in **SUMO**.

- **SUMO replay**: recorded SUMO runs for 5 traffic scenarios × 5 controllers (fixed-time, longest queue,
  actuated, Q-learning, DQN). Pick any two controllers and watch them side by side on identical traffic.
- **Try it yourself**: a simplified intersection where you can train Q-learning and a DQN in the browser.

The page is a static site (HTML/CSS/JS, no build step) and can be hosted on Vercel, Netlify or GitHub Pages.

## Folder structure

```
index.html            the demo page
css/  js/             styles and scripts (replay.js = SUMO viewer, app.js = mini-model)
data/network.json     road geometry exported from SUMO
data/replays/         recorded SUMO runs (one JSON per scenario and controller)
sumo/                 the SUMO experiment: network, environment, agents, training, evaluation
```

## Run locally

```bash
python3 -m http.server 8000      # then open http://localhost:8000
```

(Opening index.html directly as a file does not work: the page loads data with fetch.)

## Reproduce the SUMO experiment

```bash
pip install -r sumo/requirements.txt
cd sumo
python build_network.py
python train.py q --seed 1 --bins 0,5,15 --tag w
python train.py dqn --seed 1          # also --seed 2 and --seed 3
python evaluate.py --q "qw_queue_s*.npz"
python validate.py
python record_demo.py                 # rewrites data/replays/ for this page
python watch.py dqn --scenario peak   # watch in sumo-gui (desktop)
```

## Deploy on Vercel

1. Push this folder to a GitHub repository.
2. vercel.com → **Add New → Project** → import the repository.
3. Framework Preset **Other**, no build command, no output directory → **Deploy**.
