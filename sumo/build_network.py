"""Build the SUMO network of the Abay Ave - Seifullin Ave intersection (Almaty).

Layout (approximation, to be checked against satellite imagery / 2GIS):
  * Abay Ave runs west-east, 4 lanes per direction:
      lane 0 = bus lane (buses only), lane 1 = straight + right,
      lane 2 = straight, lane 3 = left turn only (protected arrow).
  * Seifullin Ave runs north-south, 3 lanes per direction:
      lane 0 = straight + right, lane 1 = straight, lane 2 = left turn only.
  * Approaches are 400 m long; speed limit 60 km/h.
Run:  python build_network.py
"""
import os, subprocess, sumolib

HERE = os.path.dirname(os.path.abspath(__file__))
NET_DIR = os.path.join(HERE, "network")
ARM = 400.0          # metres
SPEED = 16.67        # 60 km/h

NODES = """<nodes>
  <node id="C" x="0" y="0" type="traffic_light" tl="C"/>
  <node id="W" x="-{a}" y="0" type="priority"/>
  <node id="E" x="{a}" y="0" type="priority"/>
  <node id="N" x="0" y="{a}" type="priority"/>
  <node id="S" x="0" y="-{a}" type="priority"/>
</nodes>
""".format(a=ARM)

def abay_edge(eid, frm, to):
    return f"""  <edge id="{eid}" from="{frm}" to="{to}" numLanes="4" speed="{SPEED}" priority="3">
    <lane index="0" allow="bus"/>
  </edge>
"""

def seif_edge(eid, frm, to):
    return f'  <edge id="{eid}" from="{frm}" to="{to}" numLanes="3" speed="{SPEED}" priority="2"/>\n'

EDGES = "<edges>\n" + "".join([
    abay_edge("W2C", "W", "C"), abay_edge("C2E", "C", "E"),   # Abay eastbound
    abay_edge("E2C", "E", "C"), abay_edge("C2W", "C", "W"),   # Abay westbound
    seif_edge("N2C", "N", "C"), seif_edge("C2S", "C", "S"),   # Seifullin southbound
    seif_edge("S2C", "S", "C"), seif_edge("C2N", "C", "N"),   # Seifullin northbound
]) + "</edges>\n"

# (from, fromLane, to, toLane)
CONNS = [
    # Abay eastbound (W2C): right turn goes south, left turn goes north
    ("W2C", 0, "C2E", 0), ("W2C", 0, "C2S", 0),          # buses: straight / right
    ("W2C", 1, "C2E", 1), ("W2C", 1, "C2S", 0),          # straight + right
    ("W2C", 2, "C2E", 2),
    ("W2C", 3, "C2N", 2),                                # left (arrow)
    # Abay westbound (E2C): right goes north, left goes south
    ("E2C", 0, "C2W", 0), ("E2C", 0, "C2N", 0),
    ("E2C", 1, "C2W", 1), ("E2C", 1, "C2N", 0),
    ("E2C", 2, "C2W", 2),
    ("E2C", 3, "C2S", 2),
    # Seifullin southbound (N2C): right goes west, left goes east
    ("N2C", 0, "C2S", 0), ("N2C", 0, "C2W", 1),
    ("N2C", 1, "C2S", 1),
    ("N2C", 2, "C2E", 3),
    # Seifullin northbound (S2C): right goes east, left goes west
    ("S2C", 0, "C2N", 0), ("S2C", 0, "C2E", 1),
    ("S2C", 1, "C2N", 1),
    ("S2C", 2, "C2W", 3),
]
CONN_XML = "<connections>\n" + "".join(
    f'  <connection from="{f}" fromLane="{fl}" to="{t}" toLane="{tl}"/>\n' for f, fl, t, tl in CONNS) + "</connections>\n"

INCOMING = ["W2C", "E2C", "N2C", "S2C"]


def write(name, text):
    with open(os.path.join(NET_DIR, name), "w") as f:
        f.write(text)


def main():
    os.makedirs(NET_DIR, exist_ok=True)
    write("nodes.nod.xml", NODES)
    write("edges.edg.xml", EDGES)
    write("connections.con.xml", CONN_XML)
    net_file = os.path.join(NET_DIR, "abay_seifullin.net.xml")
    subprocess.run([sumolib.checkBinary("netconvert"),
                    "-n", os.path.join(NET_DIR, "nodes.nod.xml"),
                    "-e", os.path.join(NET_DIR, "edges.edg.xml"),
                    "-x", os.path.join(NET_DIR, "connections.con.xml"),
                    "--no-turnarounds", "true",
                    "--junctions.corner-detail", "5",
                    "--tls.default-type", "static",
                    "-o", net_file], check=True)
    # Lane-area (E2) detectors on every incoming lane:
    #   q_*  : whole approach (395 m)   -> queue sensors (state + reward)
    #   g_*  :  30 m before the stop line -> gap detectors (actuated baseline)
    net = sumolib.net.readNet(net_file)
    det = ['<additional>']
    for eid in INCOMING:
        for lane in net.getEdge(eid).getLanes():
            L = lane.getLength(); lid = lane.getID()
            det.append(f'  <laneAreaDetector id="q_{lid}" lane="{lid}" pos="5.00" endPos="{L-0.1:.2f}" freq="3600" file="NUL" friendlyPos="true"/>')
            det.append(f'  <laneAreaDetector id="g_{lid}" lane="{lid}" pos="{L-30:.2f}" endPos="{L-0.1:.2f}" freq="3600" file="NUL" friendlyPos="true"/>')
    det.append('</additional>\n')
    write("detectors.add.xml", "\n".join(det))
    print("network written to", net_file)


if __name__ == "__main__":
    main()
