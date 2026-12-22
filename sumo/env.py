"""SUMO environment for the Abay - Seifullin intersection.

The controller (baseline or RL agent) is asked once per simulated second, but only
when it is allowed to act (green phase, after minimum green). Safety rules are
enforced here, identically for every controller:
  minimum green 10 s, yellow 3 s + all-red 2 s on every change, maximum green 60 s.

Phases (cycle order):
  0  Abay straight + right        2  Seifullin straight + right
  1  Abay left (protected arrow)  3  Seifullin left (protected arrow)
"""
import os, tempfile, xml.etree.ElementTree as ET
import numpy as np
import sumolib
import demand
from incidents import IncidentManager

try:                                  # libsumo is much faster; traci is needed for the GUI
    import libsumo as _libsumo
except ImportError:                   # pragma: no cover
    _libsumo = None
import traci as _traci

HERE = os.path.dirname(os.path.abspath(__file__))
NET = os.path.join(HERE, "network", "abay_seifullin.net.xml")
DET = os.path.join(HERE, "network", "detectors.add.xml")
TLS = "C"

MIN_GREEN, MAX_GREEN, YELLOW, ALL_RED = 10, 60, 3, 2
PHASE_NAMES = ["Abay straight+right", "Abay left", "Seifullin straight+right", "Seifullin left"]
INCOMING = ["W2C", "E2C", "N2C", "S2C"]
REWARD_SCALE = 0.01


def _phase_tables():
    """Signal strings for each green phase and the lanes each phase serves."""
    net = sumolib.net.readNet(NET, withPrograms=True)
    links = sorted(net.getTLS(TLS).getConnections(), key=lambda c: c[2])
    n = len(links)
    green = [["r"] * n for _ in range(4)]
    lanes = [set() for _ in range(4)]
    for in_lane, out_lane, idx in links:
        edge = in_lane.getEdge().getID()
        con = [c for c in in_lane.getOutgoing() if c.getToLane().getID() == out_lane.getID()][0]
        d = con.getDirection()
        abay = edge in ("W2C", "E2C")
        p = (0 if d in ("s", "r", "R") else 1) if abay else (2 if d in ("s", "r", "R") else 3)
        green[p][idx] = "G"
        lanes[p].add(in_lane.getID())
    # Inside one phase, a movement that must give way to another green movement of the
    # same phase (e.g. a right turn crossing the bus lane) gets a yielding green 'g'.
    root = ET.parse(NET).getroot()
    junction = [j for j in root.iter("junction") if j.get("id") == TLS][0]
    must_yield = {int(r.get("index")): {k for k, ch in enumerate(r.get("response")[::-1]) if ch == "1"}
                  for r in junction.iter("request")}
    for g in green:
        on = {i for i, ch in enumerate(g) if ch == "G"}
        for i in on:
            if must_yield.get(i, set()) & on:
                g[i] = "g"
    green = ["".join(g) for g in green]
    yellow = [g.replace("G", "y").replace("g", "y") for g in green]
    return green, yellow, "r" * n, [sorted(l) for l in lanes]


GREEN, YELLOW_STR, RED, PHASE_LANES = _phase_tables()
ALL_LANES = sorted({l for ls in PHASE_LANES for l in ls})   # 14 incoming lanes


LANE_PHASE = {l: p for p, ls in enumerate(PHASE_LANES) for l in ls}
EDGE_LANES = {e: [l for l in ALL_LANES if l.startswith(e + "_")] for e in INCOMING}
REWARDS = ("queue", "wait", "avgwait")


class SumoEnv:
    """One simulated hour at the intersection.

    reward   'queue'   = - halting vehicles (original reward)
             'wait'    = - increase of the total accumulated waiting time
                         (vehicles that leave take their waiting time with them)
             'avgwait' = - mean accumulated waiting time of the vehicles that are
                         now on the approaches (directly the average waiting time)
    incidents  list of incidents.Incident (accidents / road works)
    profile    optional demand profile (callable x -> (abay, seifullin)) instead of a
               named scenario (used for randomised training traffic)
    rich       compute the extra sensors used by the adaptive agent
    """
    def __init__(self, scenario, seed, horizon=3600, gui=False, tripinfo=False, record=None,
                 reward="queue", incidents=(), profile=None, rich=False, gui_delay=None, label=None):
        self.scenario, self.seed, self.horizon = scenario, seed, horizon
        self.gui, self.tripinfo, self.record = gui, tripinfo, record
        if reward not in REWARDS:
            raise ValueError(f"reward must be one of {REWARDS}")
        self.reward_kind, self.incident_list, self.profile = reward, list(incidents), profile
        self.rich = rich or reward in ("wait", "avgwait")
        self.gui_delay = gui_delay
        self.label = label or f"sim{id(self)}"
        self.tc = None

    # ------------------------------------------------------------ lifecycle
    def reset(self):
        self.close()
        routes = demand.route_file(self.scenario, self.horizon, profile=self.profile, seed=self.seed)
        cmd = [sumolib.checkBinary("sumo-gui" if self.gui else "sumo"),
               "-n", NET, "-r", routes, "-a", DET,
               "--seed", str(self.seed), "--step-length", "1", "--end", str(self.horizon),
               "--no-step-log", "true", "--no-warnings", "true",
               "--waiting-time-memory", "10000", "--time-to-teleport", "300",
               "--collision.action", "warn", "--collision.check-junctions", "true"]
        if self.gui and self.gui_delay is not None:
            cmd += ["--delay", str(self.gui_delay), "--start", "true"]
        if self.tripinfo:
            fd, self.trip_path = tempfile.mkstemp(suffix=".xml"); os.close(fd)
            cmd += ["--tripinfo-output", self.trip_path,
                    "--tripinfo-output.write-unfinished", "true", "--tripinfo-output.write-undeparted", "true"]
        if self.gui or _libsumo is None:          # TraCI connection (several windows can run at once)
            _traci.start(cmd, label=self.label)
            self.tc = _traci.getConnection(self.label)
        else:
            self.tc = _libsumo
            self.tc.start(cmd)
        self.t = 0
        self.phase, self.mode, self.mode_time, self.green_time = 0, "green", 0, 0
        self.next_phase = None
        self.switches = 0
        self.queue_sum = 0.0
        self.departed = self.arrived = self.teleports = self.collisions = 0
        self.tc.trafficlight.setRedYellowGreenState(TLS, GREEN[0])
        self.incidents = IncidentManager(self, self.incident_list)
        # extra sensors (adaptive agent) and waiting-time bookkeeping
        self.lane_ids = {l: set() for l in ALL_LANES}
        self.edge_ids = {e: set() for e in INCOMING}
        self.wait_mean = {l: 0.0 for l in ALL_LANES}
        self.wait_max = {l: 0.0 for l in ALL_LANES}
        self.stuck = {l: 0.0 for l in ALL_LANES}
        self.discharged = {l: 0 for l in ALL_LANES}
        self.rate_short = {e: 0.0 for e in INCOMING}     # arrivals / min, ~30 s memory
        self.rate_long = {e: 0.0 for e in INCOMING}      # arrivals / min, ~5 min memory
        self.since_green = [0, 0, 0, 0]
        self.wait_total_prev = 0.0
        self.pending_wait = 0.0
        self.mean_wait_now = 0.0
        self.max_wait_now = 0.0
        self.obstacles = 0
        self._read()
        return self

    def close(self):
        if self.tc is not None:
            try: self.tc.close()
            except Exception: pass
            self.tc = None

    # ------------------------------------------------------------ sensing
    def _read(self):
        la = self.tc.lanearea
        self.halt = {l: la.getLastStepHaltingNumber("q_" + l) for l in ALL_LANES}
        self.near = {l: la.getLastStepVehicleNumber("g_" + l) for l in ALL_LANES}
        self.pending = len(self.tc.simulation.getPendingVehicles())

    def phase_queue(self, p):          # longest queue among the lanes of a phase
        return max(self.halt[l] for l in PHASE_LANES[p])

    def phase_total(self, p):
        return sum(self.halt[l] for l in PHASE_LANES[p])

    def has_demand(self, p):
        return any(self.halt[l] > 0 or self.near[l] > 0 for l in PHASE_LANES[p])

    def next_with_demand(self):
        """Next phase in the cycle that has waiting vehicles (empty phases are skipped)."""
        for k in range(1, 4):
            p = (self.phase + k) % 4
            if self.has_demand(p):
                return p
        return None

    def total_queue(self):
        """Halting vehicles on the approaches + vehicles that cannot enter (obstacles excluded)."""
        return sum(self.halt.values()) + self.pending - self.obstacles

    def _read_rich(self):
        """Per-lane waiting times, discharges, arrival rates, blocked-lane indicator."""
        v = self.tc.vehicle
        green_lanes = set(PHASE_LANES[self.phase]) if self.mode == "green" else set()
        for e in INCOMING:
            now_edge = set()
            for l in EDGE_LANES[e]:
                ids = {x for x in self.tc.lane.getLastStepVehicleIDs(l) if not x.startswith("obs_")}
                now_edge |= ids
                ws = [v.getAccumulatedWaitingTime(x) for x in ids]
                self._lane_waits[l] = ws
                self.wait_mean[l] = sum(ws) / len(ws) if ws else 0.0
                self.wait_max[l] = max(ws) if ws else 0.0
                self._lane_now[l] = ids
            new = len(now_edge - self.edge_ids[e])
            self.rate_short[e] += (new * 60.0 - self.rate_short[e]) / 30.0
            self.rate_long[e] += (new * 60.0 - self.rate_long[e]) / 300.0
            for l in EDGE_LANES[e]:
                gone = len(self.lane_ids[l] - now_edge)          # left the approach = crossed stop line
                self.discharged[l] = gone
                if l in green_lanes and self.green_time >= 4:
                    if gone > 0:
                        self.stuck[l] = 0.0
                    elif self.near[l] > 0:
                        self.stuck[l] += 1.0                     # green, cars at the line, nobody moves
                elif gone > 0:
                    self.stuck[l] = 0.0
                self.lane_ids[l] = self._lane_now[l]
            self.edge_ids[e] = now_edge
        for p in range(4):
            self.since_green[p] = 0 if (self.mode == "green" and p == self.phase) else self.since_green[p] + 1

    def _waiting(self):
        """Total accumulated waiting time of the vehicles on the approaches (+ time spent
        waiting to enter the network). A vehicle that crosses the stop line takes its
        waiting time out of the total."""
        self.pending_wait += self.pending
        on_app = [w for l in ALL_LANES for w in self._lane_waits[l]]
        self.mean_wait_now = sum(on_app) / len(on_app) if on_app else 0.0
        self.max_wait_now = max(on_app) if on_app else 0.0
        return sum(on_app) + self.pending_wait

    # ------------------------------------------------------------ control
    def done(self):
        return self.t >= self.horizon

    def can_decide(self):
        return self.mode == "green" and MIN_GREEN <= self.green_time < MAX_GREEN

    def forced_switch(self):
        return self.mode == "green" and self.green_time >= MAX_GREEN and self.next_with_demand() is not None

    def step(self, target=None):
        """Advance 1 s. `target` = phase to change to (None = keep). Returns the reward."""
        if self.mode == "green":
            if target is not None and target != self.phase and self.green_time >= MIN_GREEN:
                self.next_phase, self.mode, self.mode_time = target, "yellow", 0
                self.switches += 1
                self.tc.trafficlight.setRedYellowGreenState(TLS, YELLOW_STR[self.phase])
        elif self.mode == "yellow" and self.mode_time >= YELLOW:
            self.mode, self.mode_time = "allred", 0
            self.tc.trafficlight.setRedYellowGreenState(TLS, RED)
        elif self.mode == "allred" and self.mode_time >= ALL_RED:
            self.phase, self.mode, self.mode_time, self.green_time = self.next_phase, "green", 0, 0
            self.tc.trafficlight.setRedYellowGreenState(TLS, GREEN[self.phase])
        self.incidents.step(self.t)
        self.obstacles = len(self.incidents.active)
        self.tc.simulationStep()
        sim = self.tc.simulation
        self.departed += sim.getDepartedNumber(); self.arrived += sim.getArrivedNumber()
        self.teleports += sim.getStartingTeleportNumber()
        self.collisions += len([c for c in sim.getCollidingVehiclesIDList() if not c.startswith("obs_")])
        self._read()
        if self.rich:
            self._lane_now, self._lane_waits = {}, {}
            self._read_rich()
        if self.record is not None:
            self.record(self)
        q = self.total_queue()
        self.queue_sum += q
        if self.mode == "green": self.green_time += 1
        self.mode_time += 1
        self.t += 1
        if self.reward_kind == "queue":
            return -q * REWARD_SCALE
        w = self._waiting()
        if self.reward_kind == "wait":
            r = -(w - self.wait_total_prev) * REWARD_SCALE
            self.wait_total_prev = w
            return r
        return -self.mean_wait_now * REWARD_SCALE * 2

    # ------------------------------------------------------------ results
    def finish(self):
        """Close SUMO and return episode metrics."""
        in_net = self.tc.vehicle.getIDCount() - len(self.incidents.active)
        m = {"avgQueue": self.queue_sum / max(1, self.t), "switches": self.switches,
             "teleports": self.teleports, "collisions": self.collisions,
             "departed": self.departed, "arrived": self.arrived, "inNetwork": in_net,
             "throughput": self.arrived * 3600 / max(1, self.t),
             "detours": len(self.incidents.detoured), "involved": len(self.incidents.involved)}
        m["departed"] -= self.incidents.placed
        self.close()
        if self.tripinfo:
            waits, travel, loss, stops = [], [], [], 0
            for ti in ET.parse(self.trip_path).getroot().iter("tripinfo"):
                if ti.get("id").startswith("obs_") or ti.get("id") in self.incidents.involved:
                    continue
                dd = max(0.0, float(ti.get("departDelay", 0)))
                waits.append(float(ti.get("waitingTime")) + dd)
                travel.append(max(0.0, float(ti.get("duration"))) + dd)
                loss.append(float(ti.get("timeLoss", 0)) + dd)
                stops += int(ti.get("waitingCount"))
            os.remove(self.trip_path)
            n = max(1, len(waits))
            w = np.array(waits) if waits else np.zeros(1)
            m.update(avgWait=float(w.mean()), p95Wait=float(np.percentile(w, 95)), maxWait=float(w.max()),
                     avgTravel=float(np.mean(travel)) if travel else 0.0,
                     avgTimeLoss=float(np.mean(loss)) if loss else 0.0,
                     stopsPerVeh=stops / n, vehicles=len(waits))
        return m


def run_episode(env, controller):
    """Run one full episode with a controller; returns metrics."""
    env.reset()
    while not env.done():
        target = None
        if env.forced_switch():
            target = env.next_with_demand()
        elif env.can_decide():
            target = controller.act(env)
        env.step(target)
    return env.finish()
