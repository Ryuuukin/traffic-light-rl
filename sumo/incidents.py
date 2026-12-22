"""Incidents: road accidents and road works that block one lane for a while.

An incident is a stationary obstacle placed on one incoming lane:
  accident   two crashed cars (10 m), usually for 10-30 minutes
  roadworks  a fenced dig zone (default 60 m) - "one lane taken away"

Vehicles react like real drivers:
  * they change lanes to get around the obstacle (SUMO lane-change model);
  * if the obstacle is so close to the stop line that the movement served only by
    that lane becomes impossible (e.g. the left-turn lane is dug up), the drivers
    behind it give up the turn and go straight instead ("detour"); they are counted.

The obstacle is a normal SUMO vehicle with id "obs_*" that stands still. Loop
detectors see it like any stopped car, so controllers are NOT told where the
incident is - they have to cope from what their sensors show. Obstacles are left
out of every metric and of the reward.

Text format (CLI, notebook):  LANE@DIST:START-END[:KIND[:LENGTH]]
  W2C_3@20:600-1800            accident on the Abay eastbound left-turn lane,
                               20 m before the stop line, from minute 10 to 30
  N2C_1@0:0-3600:roadworks:120 Seifullin southbound middle lane dug up for the
                               last 120 m before the junction, the whole hour
"""
from dataclasses import dataclass, asdict
import numpy as np

INCOMING = ["W2C", "E2C", "N2C", "S2C"]
LANE_LEN = 386.4                    # length of every incoming lane (m)
MERGE_ROOM = 50.0                   # less room than this after the obstacle = turn impossible
KINDS = {"accident": 10.0, "roadworks": 60.0}

LANE_NAMES = {
    "W2C_0": "Abay eastbound, bus lane", "W2C_1": "Abay eastbound, straight+right",
    "W2C_2": "Abay eastbound, straight", "W2C_3": "Abay eastbound, left turn",
    "E2C_0": "Abay westbound, bus lane", "E2C_1": "Abay westbound, straight+right",
    "E2C_2": "Abay westbound, straight", "E2C_3": "Abay westbound, left turn",
    "N2C_0": "Seifullin southbound, straight+right", "N2C_1": "Seifullin southbound, straight",
    "N2C_2": "Seifullin southbound, left turn",
    "S2C_0": "Seifullin northbound, straight+right", "S2C_1": "Seifullin northbound, straight",
    "S2C_2": "Seifullin northbound, left turn",
}
LANE_NAMES_RU = {
    "W2C_0": "Абая на восток, автобусная", "W2C_1": "Абая на восток, прямо+направо",
    "W2C_2": "Абая на восток, прямо", "W2C_3": "Абая на восток, налево",
    "E2C_0": "Абая на запад, автобусная", "E2C_1": "Абая на запад, прямо+направо",
    "E2C_2": "Абая на запад, прямо", "E2C_3": "Абая на запад, налево",
    "N2C_0": "Сейфуллина на юг, прямо+направо", "N2C_1": "Сейфуллина на юг, прямо",
    "N2C_2": "Сейфуллина на юг, налево",
    "S2C_0": "Сейфуллина на север, прямо+направо", "S2C_1": "Сейфуллина на север, прямо",
    "S2C_2": "Сейфуллина на север, налево",
}
# exit edge for "straight on" from each approach (used for detours)
STRAIGHT = {"W2C": "C2E", "E2C": "C2W", "N2C": "C2S", "S2C": "C2N"}


@dataclass
class Incident:
    lane: str                 # incoming lane id, e.g. "W2C_3"
    dist: float = 20.0        # distance from the stop line to the obstacle front (m)
    start: int = 600          # s
    end: int = 1800           # s
    kind: str = "accident"
    length: float = None      # obstacle length (m); default by kind

    def __post_init__(self):
        if self.lane not in LANE_NAMES:
            raise ValueError(f"unknown lane {self.lane}; choose one of {sorted(LANE_NAMES)}")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {list(KINDS)}")
        if self.length is None:
            self.length = KINDS[self.kind]
        self.dist = float(min(max(self.dist, 0.0), LANE_LEN - 10.0))
        self.length = float(min(max(self.length, 5.0), LANE_LEN - self.dist - 5.0))

    @property
    def edge(self): return self.lane.rsplit("_", 1)[0]
    @property
    def index(self): return int(self.lane.rsplit("_", 1)[1])
    @property
    def front(self): return LANE_LEN - self.dist            # lane position of the front end
    @property
    def back(self): return self.front - self.length

    def label(self, ru=False):
        names = LANE_NAMES_RU if ru else LANE_NAMES
        kind = {"accident": "авария", "roadworks": "ремонт"}[self.kind] if ru else self.kind
        return f"{kind}: {names[self.lane]}, {self.dist:.0f} m, {self.start//60}-{self.end//60} min"

    def to_dict(self): return asdict(self)


def parse(text):
    """'W2C_3@20:600-1800:accident' -> Incident (see module docstring)."""
    lane, rest = text.split("@")
    parts = rest.split(":")
    dist = float(parts[0])
    start, end = (int(float(x)) for x in parts[1].split("-"))
    kind = parts[2] if len(parts) > 2 else "accident"
    length = float(parts[3]) if len(parts) > 3 else None
    return Incident(lane, dist, start, end, kind, length)


def random_incident(rng, horizon=3600):
    """Random incident for training (domain randomisation)."""
    lane = str(rng.choice(sorted(LANE_NAMES)))
    kind = "accident" if rng.random() < 0.6 else "roadworks"
    dist = float(rng.choice([0.0, rng.uniform(0, 40), rng.uniform(40, 300)]))
    length = None if kind == "accident" else float(rng.uniform(30, 150))
    start = int(rng.uniform(0, 0.6) * horizon)
    end = int(min(horizon, start + rng.uniform(0.15, 0.6) * horizon))
    return Incident(lane, dist, start, end, kind, length)


# ---------------------------------------------------------------- inside SUMO
class IncidentManager:
    """Places / removes obstacles and handles detours. Called by SumoEnv every step."""

    def __init__(self, env, incidents):
        self.env, self.incidents = env, list(incidents)
        self.active = {}                      # incident index -> obstacle vehicle id
        self.detoured = set()
        self.unstopped = set()
        self.involved = set()                 # cars removed because the obstacle landed on them
        self.placed = 0
        self.ready = False

    def _setup(self):
        tc = self.env.tc
        if "obstacle" not in tc.vehicletype.getIDList():
            tc.vehicletype.copy("DEFAULT_VEHTYPE", "obstacle")
            tc.vehicletype.setVehicleClass("obstacle", "ignoring")
            tc.vehicletype.setColor("obstacle", (255, 40, 40, 255))
            tc.vehicletype.setMinGap("obstacle", 0.5)
        # which lanes of each approach lead to each exit (for detour decisions)
        self.serving = {e: {} for e in INCOMING}
        for e in INCOMING:
            for k in range(tc.edge.getLaneNumber(e)):
                lane = f"{e}_{k}"
                if "passenger" not in tc.lane.getAllowed(lane) and tc.lane.getAllowed(lane):
                    continue                  # bus lane: cars never use it
                for link in tc.lane.getLinks(lane):
                    to_edge = link[0].rsplit("_", 1)[0]
                    self.serving[e].setdefault(to_edge, set()).add(k)
        for e in INCOMING:
            tc.route.add(f"r_obs_{e}", [e])
        self.ready = True

    def _spot_free(self, inc, t):
        """True when nobody overlaps the obstacle and the car behind can still stop.
        (Waits at most 120 s, then the obstacle is placed anyway and the cars it lands
        on count as involved in the incident: they are taken off the road.)"""
        if t - inc.start >= 120:
            return True
        tc = self.env.tc
        for v in tc.lane.getLastStepVehicleIDs(inc.lane):
            pos = tc.vehicle.getLanePosition(v)            # front bumper
            tail = pos - tc.vehicle.getLength(v)
            if tail < inc.front + 1.0 and pos > inc.back - 1.0:
                return False                               # overlaps
            if pos <= inc.back - 1.0:
                sp = tc.vehicle.getSpeed(v)
                if inc.back - pos < sp * sp / (2 * 4.0) + 3.0:
                    return False                           # could not brake in time
        return True

    def _place(self, i, inc):
        tc = self.env.tc
        vid = f"obs_{i}"
        tid = f"obstacle_{i}"
        tc.vehicletype.copy("obstacle", tid)
        tc.vehicletype.setLength(tid, inc.length)
        if inc.kind == "roadworks":
            tc.vehicletype.setColor(tid, (255, 150, 0, 255))
        for v in tc.lane.getLastStepVehicleIDs(inc.lane):
            pos = tc.vehicle.getLanePosition(v)
            if pos - tc.vehicle.getLength(v) < inc.front + 1.0 and pos > inc.back - 1.0:
                self.involved.add(v)
                tc.vehicle.remove(v)
        self.placed += 1
        tc.vehicle.add(vid, f"r_obs_{inc.edge}", tid, depart="now", departLane=str(inc.index),
                       departPos=f"{min(inc.front, LANE_LEN - 0.5):.1f}", departSpeed="0", insertionChecks="none")
        self.active[i] = vid
        self.unstopped.add(vid)

    def _remove(self, i):
        vid = self.active.pop(i)
        try:
            self.env.tc.vehicle.remove(vid)
        except Exception:
            pass

    def add(self, inc):
        """Add an incident while the simulation runs (demo)."""
        self.incidents.append(inc)

    def clear(self, t):
        """End every incident now (demo)."""
        for inc in self.incidents:
            inc.end = min(inc.end, t)

    def blocked_lanes(self):
        """{edge: set(lane index)} of lanes whose movement is impossible (no room to merge back)."""
        out = {}
        for i in self.active:
            inc = self.incidents[i]
            if inc.dist < MERGE_ROOM:
                out.setdefault(inc.edge, set()).add(inc.index)
        return out

    def step(self, t):
        """Called before each simulation step at time t."""
        if not self.incidents:
            return
        if not self.ready:
            self._setup()
        for i, inc in enumerate(self.incidents):
            if inc.start <= t < inc.end and i not in self.active and self._spot_free(inc, t):
                self._place(i, inc)
            elif (t >= inc.end or t < inc.start) and i in self.active:
                self._remove(i)
        # keep obstacles still (they are vehicles: make sure they never drive off)
        tc = self.env.tc
        ids = set(tc.vehicle.getIDList())
        for i, vid in self.active.items():
            if vid in ids:
                tc.vehicle.setSpeed(vid, 0)
                if vid in self.unstopped:          # a stopped vehicle is never teleported away
                    inc = self.incidents[i]
                    try:
                        tc.vehicle.setStop(vid, inc.edge, pos=tc.vehicle.getLanePosition(vid),
                                           laneIndex=inc.index, duration=inc.end - t + 10)
                        self.unstopped.discard(vid)
                    except Exception:
                        pass
        self._detours(ids)

    def _detours(self, ids):
        blocked = self.blocked_lanes()
        if not blocked:
            return
        tc = self.env.tc
        for e, lanes in blocked.items():
            back = min(self.incidents[i].back for i in self.active
                       if self.incidents[i].edge == e and self.incidents[i].index in lanes)
            for v in tc.edge.getLastStepVehicleIDs(e):
                if v.startswith("obs_") or v in self.detoured:
                    continue
                if tc.vehicle.getLanePosition(v) > back - 1.0:
                    continue                  # already level with / past the obstacle
                route = tc.vehicle.getRoute(v)
                ri = tc.vehicle.getRouteIndex(v)
                if ri + 1 >= len(route):
                    continue
                nxt = route[ri + 1]
                serving = self.serving[e].get(nxt, set())
                if serving and serving <= lanes:            # every lane to that exit is blocked
                    alt = STRAIGHT[e]
                    alt_lanes = self.serving[e].get(alt, set())
                    if alt_lanes and not alt_lanes <= lanes:
                        try:
                            tc.vehicle.changeTarget(v, alt)
                            self.detoured.add(v)
                        except Exception:
                            pass
