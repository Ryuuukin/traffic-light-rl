# Traffic Light RL — Streamlit demo

Reinforcement-learning traffic lights at Abay Ave × Seifullin Ave (Almaty), simulated in SUMO.
SIS team project: Omar Zhaniya, Kineshova Aruzhan.

- **SUMO replay** — recorded SUMO runs for 5 scenarios × 5 controllers; compare any two side by side.
- **Train an agent yourself** — simplified model; trains Q-learning and DQN in the browser.

Run locally: `pip install -r requirements.txt` then `streamlit run streamlit_app.py`.

## Repository contents

| Path | What it is |
|---|---|
| `streamlit_app.py`, `assets/`, `.streamlit/` | The Streamlit demo |
| `sumo/` | The SUMO experiment: network, environment, agents, training, evaluation, validation, trained models and results |

Reproduce the experiment:

```bash
pip install -r sumo/requirements.txt
cd sumo
python build_network.py
python train.py q --seed 1 --bins 0,5,15 --tag w
python train.py dqn --seed 1        # also --seed 2, 3
python evaluate.py --q "qw_queue_s*.npz"
python validate.py
python watch.py dqn --scenario peak # watch in sumo-gui
```
