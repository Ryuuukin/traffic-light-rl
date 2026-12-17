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
import sumolib
import demand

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


class SumoEnv:
    def __init__(self, scenario, seed, horizon=3600, gui=False, tripinfo=False, record=None):
        self.scenario, self.seed, self.horizon = scenario, seed, horizon
        self.gui, self.tripinfo, self.record = gui, tripinfo, record
        self.tc = None

    # ------------------------------------------------------------ lifecycle
    def reset(self):
        self.close()
        routes = demand.route_file(self.scenario, self.horizon)
        cmd = [sumolib.checkBinary("sumo-gui" if self.gui else "sumo"),
               "-n", NET, "-r", routes, "-a", DET,
               "--seed", str(self.seed), "--step-length", "1", "--end", str(self.horizon),
               "--no-step-log", "true", "--no-warnings", "true",
               "--waiting-time-memory", "10000", "--time-to-teleport", "300",
               "--collision.action", "warn", "--collision.check-junctions", "true"]
        if self.tripinfo:
            fd, self.trip_path = tempfile.mkstemp(suffix=".xml"); os.close(fd)
            cmd += ["--tripinfo-output", self.trip_path,
                    "--tripinfo-output.write-unfinished", "true", "--tripinfo-output.write-undeparted", "true"]
        self.tc = _traci if (self.gui or _libsumo is None) else _libsumo
        self.tc.start(cmd)
        self.t = 0
        self.phase, self.mode, self.mode_time, self.green_time = 0, "green", 0, 0
        self.next_phase = None
        self.switches = 0
        self.queue_sum = 0.0
        self.departed = self.arrived = self.teleports = self.collisions = 0
        self.tc.trafficlight.setRedYellowGreenState(TLS, GREEN[0])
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
        return sum(self.halt.values()) + self.pending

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
        self.tc.simulationStep()
        sim = self.tc.simulation
        self.departed += sim.getDepartedNumber(); self.arrived += sim.getArrivedNumber()
        self.teleports += sim.getStartingTeleportNumber(); self.collisions += sim.getCollidingVehiclesNumber()
        self._read()
        if self.record is not None:
            self.record(self)
        q = self.total_queue()
        self.queue_sum += q
        if self.mode == "green": self.green_time += 1
        self.mode_time += 1
        self.t += 1
        return -q * REWARD_SCALE

    # ------------------------------------------------------------ results
    def finish(self):
        """Close SUMO and return episode metrics."""
        in_net = self.tc.vehicle.getIDCount()
        m = {"avgQueue": self.queue_sum / max(1, self.t), "switches": self.switches,
             "teleports": self.teleports, "collisions": self.collisions,
             "departed": self.departed, "arrived": self.arrived, "inNetwork": in_net,
             "throughput": self.arrived * 3600 / max(1, self.t)}
        self.close()
        if self.tripinfo:
            waits, stops, n = 0.0, 0, 0
            for ti in ET.parse(self.trip_path).getroot().iter("tripinfo"):
                waits += float(ti.get("waitingTime")) + max(0.0, float(ti.get("departDelay", 0)))
                stops += int(ti.get("waitingCount")); n += 1
            os.remove(self.trip_path)
            m.update(avgWait=waits / max(1, n), stopsPerVeh=stops / max(1, n), vehicles=n)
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
