"""Write the failure chain into Neo4j.

(:Run)-[:REGRESSED_TO]->(:Run)
(:Event)-[:PRECEDES]->(:Run)
(:Hypothesis)-[:EXPLAINS {score}]->(:Run)
(:Hypothesis)-[:SUPPORTED_BY]->(:Event)
(:Metrics)-[:OBSERVED_DURING]->(:Run)
"""
from neo4j import GraphDatabase

from . import config as C

RUN_KEYS = ("run_id", "scenario", "model", "start", "end", "accuracy", "halluc_rate",
            "p95_latency_s", "error_rate")


def _run_props(r):
    return {k: r[k] for k in RUN_KEYS if k in r}


def write_report(report):
    driver = GraphDatabase.driver(C.NEO4J_URI, auth=(C.NEO4J_USER, C.NEO4J_PASS))
    with driver.session() as s:
        for r in report:
            p, c = _run_props(r["prev"]), _run_props(r["cur"])
            s.run("MERGE (a:Run {run_id:$a.run_id}) SET a += $a "
                  "MERGE (b:Run {run_id:$b.run_id}) SET b += $b "
                  "MERGE (a)-[x:REGRESSED_TO]->(b) SET x.flags=$flags",
                  a=p, b=c, flags=r["flags"])
            stats = {k: v for k, v in (r["stats"] or {}).items() if v is not None}
            if stats:
                s.run("MATCH (b:Run {run_id:$rid}) "
                      "MERGE (m:Metrics {run_id:$rid}) SET m += $stats "
                      "MERGE (m)-[:OBSERVED_DURING]->(b)", rid=c["run_id"], stats=stats)
            ev_nodes = []
            for e in r["events"]:
                eid = f"{e['type']}@{int(e['ts'])}"
                ev_nodes.append(eid)
                s.run("MATCH (b:Run {run_id:$rid}) "
                      "MERGE (e:Event {id:$eid}) SET e.type=$t, e.ts=$ts, e.detail=$d "
                      "MERGE (e)-[:PRECEDES]->(b)",
                      rid=c["run_id"], eid=eid, t=e["type"], ts=e["ts"], d=str(e.get("detail", {})))
            for h in r["hypotheses"]:
                hid = f"{c['run_id']}:{h.cause}"
                s.run("MATCH (b:Run {run_id:$rid}) "
                      "MERGE (h:Hypothesis {id:$hid}) SET h.cause=$cause, h.score=$score, h.evidence=$ev "
                      "MERGE (h)-[x:EXPLAINS]->(b) SET x.score=$score",
                      rid=c["run_id"], hid=hid, cause=h.cause, score=h.score, ev=h.evidence)
                for i in h.event_ids:
                    if i < len(ev_nodes):
                        s.run("MATCH (h:Hypothesis {id:$hid}), (e:Event {id:$eid}) MERGE (h)-[:SUPPORTED_BY]->(e)",
                              hid=hid, eid=ev_nodes[i])
    driver.close()
