# ruff: noqa: S608
"""Generate and live-verify the v4 Recurring-Schema Fleet SQL benchmark (prompts/fleet_sql_tasks.jsonl).

Tests the real-world Mesh-LLM #2575 thesis: node-local specialization on a recurring 7-table
fleet operations database with explicit business-rule invariants given identically in the
system prompt to Base 4B, Tuned 4B, and the live #3298 MoA Teacher.

Splits:
- 160 train SQL tasks across 8 analytical families on the 7-table fleet schema
- 25 train_replay plain-text tasks (preventing JSON-overfit on general chat)
- 50 strictly held-out unseen eval SQL tasks across all 8 analytical families
- 10 control plain-text tasks (exact same 10 from v1/v2/v3)

Every SQL task is live-verified at score == 100 in real read-only in-memory SQLite across
3 rich, distinct multi-table DB fixtures (1 public + 2 adversarial hidden fixtures).
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any


def _normalize_prompt(text: str) -> str:
    return " ".join(text.split()).lower()


def _write_and_verify_suite(out_path: Path, payload: str) -> bool:
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    tmp_path.write_text(payload, encoding="utf-8")
    try:
        bin_path = shutil.which("mesh-distill")
        if bin_path:
            subprocess.run([bin_path, "verify-suite", "--tasks", str(tmp_path)], check=True)  # noqa: S603
            verified = True
        else:
            print(
                "warning: mesh-distill not found on PATH; wrote unverified suite",
                file=sys.stderr,
            )
            verified = False
        tmp_path.replace(out_path)
        return verified
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


FLEET_DDL = """CREATE TABLE clusters(id INT PRIMARY KEY, name TEXT, region TEXT, tier TEXT, archived_at INT);
CREATE TABLE nodes(id INT PRIMARY KEY, cluster_id INT, hostname TEXT, gpu_model TEXT, vram_gb INT, status TEXT, decommissioned_at INT);
CREATE TABLE services(id INT PRIMARY KEY, name TEXT, team TEXT, criticality INT, sla_ms INT);
CREATE TABLE deployments(id INT PRIMARY KEY, service_id INT, node_id INT, version TEXT, deployed_epoch INT, active INT);
CREATE TABLE incidents(id INT PRIMARY KEY, service_id INT, node_id INT, severity TEXT, opened_epoch INT, resolved_epoch INT, cancelled INT);
CREATE TABLE metrics_hourly(id INT PRIMARY KEY, node_id INT, hour_epoch INT, cpu_pct REAL, mem_pct REAL, p95_ms INT, req_count INT, err_count INT);
CREATE TABLE maint_windows(id INT PRIMARY KEY, node_id INT, start_epoch INT, end_epoch INT, reason TEXT);"""

FLEET_SQL_SYSTEM_PROMPT = (
    "You write deterministic, read-only SQLite SELECT/WITH queries for a 7-table Fleet Operations database.\n"
    "Reply with ONLY one raw JSON object and nothing else (no markdown fences, no prose).\n"
    "Exact keys required in this exact order:\n"
    '- "kind": "sql"\n'
    '- "plan": 1-3 concise sentences listing the tables, joins, business-rule filters, and edge cases BEFORE writing SQL\n'
    '- "solution": a single read-only SQLite SELECT/WITH query\n\n'
    "Schema:\n"
    f"{FLEET_DDL}\n"
    "Enum conventions: clusters.tier in ('prod','staging','dev'); nodes.status in ('ready','degraded','offline'); "
    "incidents.severity in ('sev1','sev2','sev3').\n\n"
    "Mandatory Fleet Business Rules (apply unless the question explicitly asks otherwise):\n"
    "1. Active inventory: Active clusters have archived_at IS NULL. Active nodes have decommissioned_at IS NULL AND belong to an active cluster (clusters.archived_at IS NULL). Active deployments have active = 1 (and run on active nodes).\n"
    "2. Valid incidents: Exclude cancelled = 1. Unresolved incidents have resolved_epoch IS NULL. Resolved duration in minutes = ROUND((resolved_epoch - opened_epoch) / 60.0, 1).\n"
    "3. Maintenance exclusion: A metrics_hourly row is IN maintenance iff EXISTS a maint_windows row for the same node_id with hour_epoch >= start_epoch AND hour_epoch < end_epoch. For production metrics, SLA breaches, and error rates, exclude in-maintenance metric rows via NOT EXISTS (and use active nodes).\n"
    "4. Weighted float math: Never rely on SQLite integer division; use 100.0 / CAST(... AS REAL). Weighted error rate (%) = CASE WHEN COALESCE(SUM(req_count),0)=0 THEN 0.0 ELSE ROUND(SUM(err_count)*100.0/SUM(req_count), 2) END.\n"
    "5. Zero-row preservation: When asked for 'every active cluster/node/service/team', use LEFT JOIN with child-table filters in ON or a pre-filtered CTE (never in the outer WHERE) and COALESCE counts/sums to 0.\n"
    "6. UTC dates & ordering: Use strftime('%Y-%m-%d', epoch, 'unixepoch') for UTC dates and follow the exact requested column order and ORDER BY."
)

# 3 rich, distinct multi-table SQLite fixtures.
# Every fixture deliberately includes: archived clusters, decommissioned nodes, inactive deployments,
# cancelled & unresolved incidents, overlapping maintenance windows, zero-activity entities, and ties.
PUB_SQL = (
    FLEET_DDL
    + """
INSERT INTO clusters VALUES
  (1,'eu-prod-1','eu-west','prod',NULL),
  (2,'us-prod-1','us-east','prod',NULL),
  (3,'eu-stg-1','eu-west','staging',NULL),
  (4,'old-prod','us-east','prod',1735689600),
  (5,'ap-dev-1','ap-south','dev',NULL);
INSERT INTO nodes VALUES
  (10,1,'eu-gpu-01','L4',24,'ready',NULL),
  (11,1,'eu-gpu-02','A100',40,'degraded',NULL),
  (12,1,'eu-old-03','T4',16,'offline',1736000000),
  (13,2,'us-gpu-01','A100',80,'ready',NULL),
  (14,2,'us-gpu-02','L4',24,'offline',NULL),
  (15,3,'stg-gpu-01','T4',16,'ready',NULL),
  (16,4,'arch-gpu-01','A100',80,'ready',NULL);
INSERT INTO services VALUES
  (100,'gateway','platform',1,200),
  (101,'router','platform',1,150),
  (102,'indexer','search',2,500),
  (103,'billing','finops',1,300),
  (104,'sandbox','ml',3,1000);
INSERT INTO deployments VALUES
  (1,100,10,'v2.1',1740000000,1),
  (2,100,11,'v2.0',1739900000,1),
  (3,100,10,'v2.0',1739800000,0),
  (4,101,10,'v1.4',1740010000,1),
  (5,101,13,'v1.4',1740020000,1),
  (6,102,13,'v3.0',1740030000,1),
  (7,102,12,'v3.0',1740000000,1),
  (8,103,15,'v1.0',1740040000,1),
  (9,103,16,'v1.0',1740040000,1);
INSERT INTO incidents VALUES
  (1,100,10,'sev1',1740787200,1740790800,0),
  (2,100,11,'sev2',1740794400,1740796200,0),
  (3,100,10,'sev1',1740800000,1740801800,1),
  (4,101,13,'sev1',1740873600,NULL,0),
  (5,102,13,'sev3',1740877200,1740880800,0),
  (6,103,15,'sev2',1740884400,1740886200,0),
  (7,101,12,'sev2',1740888000,1740891600,0),
  (8,103,16,'sev1',1740890000,1740893600,0);
INSERT INTO maint_windows VALUES
  (1,11,1740787200,1740794400,'kernel-upgrade'),
  (2,13,1740873600,1740877200,'gpu-driver');
INSERT INTO metrics_hourly VALUES
  (1,10,1740787200,65.0,70.0,180,1000,5),
  (2,10,1740790800,82.0,75.0,240,1000,25),
  (3,11,1740787200,95.0,92.0,600,500,100),
  (4,11,1740794400,72.0,80.0,220,800,16),
  (5,12,1740787200,99.0,99.0,999,100,50),
  (6,13,1740873600,90.0,85.0,900,400,80),
  (7,13,1740877200,55.0,60.0,160,2000,10),
  (8,14,1740877200,10.0,20.0,50,0,0),
  (9,15,1740877200,40.0,45.0,320,500,15),
  (10,16,1740877200,88.0,88.0,700,300,30);
"""
)

HID1_SQL = (
    FLEET_DDL
    + """
INSERT INTO clusters VALUES
  (1,'de-prod-1','eu-central','prod',NULL),
  (2,'uk-prod-1','eu-west','prod',NULL),
  (3,'us-stg-1','us-west','staging',NULL),
  (4,'legacy-eu','eu-central','prod',1730000000),
  (5,'empty-prod','us-west','prod',NULL);
INSERT INTO nodes VALUES
  (20,1,'de-01','H100',80,'ready',NULL),
  (21,1,'de-02','H100',80,'ready',NULL),
  (22,2,'uk-01','L4',24,'degraded',NULL),
  (23,2,'uk-old','L4',24,'offline',1739000000),
  (24,3,'us-stg-01','Orin',8,'ready',NULL),
  (25,4,'leg-01','A100',40,'ready',NULL);
INSERT INTO services VALUES
  (200,'inference','ml',1,120),
  (201,'auth','security',1,100),
  (202,'metrics','observability',2,400),
  (203,'docs','platform',3,800);
INSERT INTO deployments VALUES
  (10,200,20,'v4.2',1741000000,1),
  (11,200,21,'v4.2',1741005000,1),
  (12,200,22,'v4.1',1740900000,1),
  (13,201,20,'v1.9',1741010000,1),
  (14,201,24,'v1.9',1741015000,1),
  (15,202,22,'v2.3',1741020000,1),
  (16,202,23,'v2.3',1740800000,1),
  (17,201,20,'v1.8',1740500000,0),
  (18,200,25,'v4.0',1740600000,1);
INSERT INTO incidents VALUES
  (10,200,20,'sev1',1741305600,1741306500,0),
  (11,200,22,'sev2',1741309200,1741312800,0),
  (12,201,20,'sev1',1741312800,NULL,0),
  (13,201,24,'sev3',1741392000,1741393800,0),
  (14,202,22,'sev2',1741395600,1741399200,1),
  (15,200,23,'sev1',1741399200,1741402800,0),
  (16,200,25,'sev2',1741400000,1741401800,0);
INSERT INTO maint_windows VALUES
  (10,20,1741305600,1741309200,'nvlink-check'),
  (11,22,1741392000,1741399200,'firmware');
INSERT INTO metrics_hourly VALUES
  (20,20,1741305600,98.0,95.0,500,100,40),
  (21,20,1741309200,60.0,62.0,130,3000,9),
  (22,21,1741309200,50.0,55.0,95,2000,4),
  (23,22,1741309200,77.0,81.0,150,1500,30),
  (24,22,1741392000,92.0,90.0,700,200,50),
  (25,22,1741399200,70.0,75.0,110,1000,5),
  (26,24,1741392000,35.0,40.0,105,600,3),
  (27,23,1741309200,99.0,99.0,999,50,25),
  (28,25,1741309200,88.0,88.0,600,500,50);
"""
)

HID2_SQL = (
    FLEET_DDL
    + """
INSERT INTO clusters VALUES
  (1,'edge-a','eu-west','prod',NULL),
  (2,'edge-b','ap-east','dev',NULL),
  (3,'dead-c','ap-east','prod',1738000000);
INSERT INTO nodes VALUES
  (30,1,'orin-1','Orin',8,'ready',NULL),
  (31,1,'orin-2','Orin',8,'degraded',NULL),
  (32,2,'nuc-1','iGPU',64,'ready',NULL),
  (33,3,'dead-1','A100',80,'ready',NULL);
INSERT INTO services VALUES
  (300,'moa-gw','core',1,250),
  (301,'capture','core',2,500),
  (302,'idle-svc','ops',3,1000);
INSERT INTO deployments VALUES
  (30,300,30,'v1.0',1742000000,1),
  (31,300,31,'v1.1',1742003600,1),
  (32,301,32,'v0.9',1742007200,1),
  (33,300,33,'v1.0',1742000000,1);
INSERT INTO incidents VALUES
  (30,300,30,'sev2',1742083200,1742084100,0),
  (31,300,31,'sev1',1742086800,1742090400,0),
  (32,301,32,'sev3',1742090400,NULL,1),
  (33,300,33,'sev1',1742094000,NULL,0);
INSERT INTO maint_windows VALUES
  (30,31,1742083200,1742086800,'reboot');
INSERT INTO metrics_hourly VALUES
  (30,30,1742083200,45.0,50.0,260,300,1),
  (31,30,1742086800,55.0,60.0,200,700,2),
  (32,31,1742083200,99.0,99.0,999,50,25),
  (33,31,1742086800,80.0,85.0,300,0,0),
  (34,32,1742086800,20.0,25.0,100,1000,0),
  (35,33,1742086800,95.0,95.0,800,100,10);
"""
)


def _exec_ref(setup_sql: str, query: str) -> list[list[Any]]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(setup_sql)
        cur = conn.execute(query)
        return [list(r) for r in cur.fetchall()]
    finally:
        conn.close()


def _make_fleet_sql(tid: str, split: str, question: str, ref_sql: str) -> dict[str, Any]:
    pub_out = _exec_ref(PUB_SQL, ref_sql)
    hid1_out = _exec_ref(HID1_SQL, ref_sql)
    hid2_out = _exec_ref(HID2_SQL, ref_sql)
    prompt = (
        f"Write a single read-only SQLite SELECT/WITH query against the fleet database:\n{question}"
    )
    return {
        "id": tid,
        "split": split,
        "task_type": "exec",
        "schema_mode": "plan_first",
        "exec_kind": "sql",
        "system_prompt": FLEET_SQL_SYSTEM_PROMPT,
        "prompt": prompt,
        "public_cases": [{"setup_sql": PUB_SQL, "expected": pub_out}],
        "hidden_cases": [
            {"setup_sql": HID1_SQL, "expected": hid1_out},
            {"setup_sql": HID2_SQL, "expected": hid2_out},
        ],
        "reference_solution": ref_sql,
    }


# Common CTE fragments for clean, readable, verified reference SQL.
ACTIVE_NODES_CTE = (
    "active_nodes AS ("
    "SELECT n.* FROM nodes n JOIN clusters c ON c.id = n.cluster_id "
    "WHERE c.archived_at IS NULL AND n.decommissioned_at IS NULL)"
)
PROD_METRICS_CTE = (
    "prod_metrics AS ("
    "SELECT m.* FROM metrics_hourly m "
    "JOIN nodes n ON n.id = m.node_id "
    "JOIN clusters c ON c.id = n.cluster_id "
    "WHERE c.archived_at IS NULL AND n.decommissioned_at IS NULL "
    "AND NOT EXISTS (SELECT 1 FROM maint_windows w WHERE w.node_id = m.node_id "
    "AND m.hour_epoch >= w.start_epoch AND m.hour_epoch < w.end_epoch))"
)
ACTIVE_DEPS_CTE = (
    "active_deps AS ("
    "SELECT d.* FROM deployments d "
    "JOIN nodes n ON n.id = d.node_id "
    "JOIN clusters c ON c.id = n.cluster_id "
    "WHERE d.active = 1 AND c.archived_at IS NULL AND n.decommissioned_at IS NULL)"
)
VALID_INC_CTE = (
    "valid_inc AS ("
    "SELECT i.* FROM incidents i "
    "JOIN nodes n ON n.id = i.node_id "
    "JOIN clusters c ON c.id = n.cluster_id "
    "WHERE i.cancelled = 0 AND c.archived_at IS NULL AND n.decommissioned_at IS NULL)"
)


def _build_train_tasks() -> list[dict[str, Any]]:
    """Build 160 diverse analytical fleet SQL train queries across 8 families (20 each)."""
    specs: list[tuple[str, str]] = [
        # =====================================================================
        # FAMILY 1 (1-20): Active Inventory, Clusters, Nodes, Capacity Rollups
        # =====================================================================
        (
            "Return `[hostname, gpu_model, vram_gb]` for every active node, ordered by `vram_gb DESC, hostname ASC`.",
            "SELECT n.hostname, n.gpu_model, n.vram_gb FROM nodes n JOIN clusters c ON c.id = n.cluster_id WHERE c.archived_at IS NULL AND n.decommissioned_at IS NULL ORDER BY n.vram_gb DESC, n.hostname ASC",
        ),
        (
            "Return `[cluster_name, active_node_count]` for every active cluster (`0` if none), ordered by `active_node_count DESC, cluster_name ASC`.",
            "SELECT c.name, COUNT(n.id) AS active_node_count FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY active_node_count DESC, c.name ASC",
        ),
        (
            "Return `[cluster_name, total_vram_gb]` summing `vram_gb` of active nodes for every active cluster (`0` if none), ordered by `total_vram_gb DESC, cluster_name ASC`.",
            "SELECT c.name, COALESCE(SUM(n.vram_gb), 0) AS total_vram_gb FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY total_vram_gb DESC, c.name ASC",
        ),
        (
            "Return `[region, active_cluster_count, active_node_count]` across all active clusters grouped by `region`, ordered by `region ASC`.",
            "SELECT c.region, COUNT(DISTINCT c.id), COUNT(n.id) FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.region ORDER BY c.region ASC",
        ),
        (
            "Return `[tier, active_node_count, total_vram_gb]` across active clusters grouped by `tier` (include active tiers with 0 active nodes), ordered by `tier ASC`.",
            "SELECT c.tier, COUNT(n.id), COALESCE(SUM(n.vram_gb), 0) FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.tier ORDER BY c.tier ASC",
        ),
        (
            "Return `[gpu_model, node_count, total_vram_gb]` for active nodes grouped by `gpu_model`, ordered by `total_vram_gb DESC, gpu_model ASC`.",
            "SELECT n.gpu_model, COUNT(*), SUM(n.vram_gb) FROM nodes n JOIN clusters c ON c.id = n.cluster_id WHERE c.archived_at IS NULL AND n.decommissioned_at IS NULL GROUP BY n.gpu_model ORDER BY SUM(n.vram_gb) DESC, n.gpu_model ASC",
        ),
        (
            "Return `[hostname]` of active nodes in `prod` clusters whose `status != 'ready'`, ordered by `hostname ASC`.",
            "SELECT n.hostname FROM nodes n JOIN clusters c ON c.id = n.cluster_id WHERE c.archived_at IS NULL AND n.decommissioned_at IS NULL AND c.tier = 'prod' AND n.status != 'ready' ORDER BY n.hostname ASC",
        ),
        (
            "Return `[cluster_name]` of active clusters that currently have ZERO active nodes, ordered by `cluster_name ASC`.",
            "SELECT c.name FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.id, c.name HAVING COUNT(n.id) = 0 ORDER BY c.name ASC",
        ),
        (
            "Return `[status, active_node_count]` for active nodes grouped by `status`, ordered by `active_node_count DESC, status ASC`.",
            "SELECT n.status, COUNT(*) FROM nodes n JOIN clusters c ON c.id = n.cluster_id WHERE c.archived_at IS NULL AND n.decommissioned_at IS NULL GROUP BY n.status ORDER BY COUNT(*) DESC, n.status ASC",
        ),
        (
            "Return `[cluster_name, ready_nodes, non_ready_nodes]` for every active cluster (`0` if none), ordered by `cluster_name ASC`.",
            "SELECT c.name, SUM(CASE WHEN n.id IS NOT NULL AND n.status = 'ready' THEN 1 ELSE 0 END), SUM(CASE WHEN n.id IS NOT NULL AND n.status != 'ready' THEN 1 ELSE 0 END) FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY c.name ASC",
        ),
        (
            "Return `[region, max_vram_gb]` for every region having at least one active node, ordered by `max_vram_gb DESC, region ASC`.",
            "SELECT c.region, MAX(n.vram_gb) FROM nodes n JOIN clusters c ON c.id = n.cluster_id WHERE c.archived_at IS NULL AND n.decommissioned_at IS NULL GROUP BY c.region ORDER BY MAX(n.vram_gb) DESC, c.region ASC",
        ),
        (
            "Return `[hostname, cluster_name, region]` for active `ready` nodes with `vram_gb >= 24`, ordered by `hostname ASC`.",
            "SELECT n.hostname, c.name, c.region FROM nodes n JOIN clusters c ON c.id = n.cluster_id WHERE c.archived_at IS NULL AND n.decommissioned_at IS NULL AND n.status = 'ready' AND n.vram_gb >= 24 ORDER BY n.hostname ASC",
        ),
        (
            "Return `[cluster_name, ready_pct]` for every active cluster where `ready_pct` is `ROUND(ready_nodes * 100.0 / active_nodes, 1)` (`0.0` if 0 active nodes), ordered by `cluster_name ASC`.",
            "SELECT c.name, CASE WHEN COUNT(n.id)=0 THEN 0.0 ELSE ROUND(SUM(CASE WHEN n.status='ready' THEN 1 ELSE 0 END)*100.0/COUNT(n.id), 1) END FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY c.name ASC",
        ),
        (
            "Return `[hostname, cluster_name]` for explicitly INACTIVE nodes (either `decommissioned_at IS NOT NULL` OR belonging to an archived cluster), ordered by `hostname ASC`.",
            "SELECT n.hostname, c.name FROM nodes n JOIN clusters c ON c.id = n.cluster_id WHERE n.decommissioned_at IS NOT NULL OR c.archived_at IS NOT NULL ORDER BY n.hostname ASC",
        ),
        (
            "Return `[cluster_name, avg_vram_gb]` rounded to 1 decimal for active clusters having at least one active node, ordered by `avg_vram_gb DESC, cluster_name ASC`.",
            "SELECT c.name, ROUND(AVG(n.vram_gb), 1) FROM clusters c JOIN nodes n ON n.cluster_id = c.id WHERE c.archived_at IS NULL AND n.decommissioned_at IS NULL GROUP BY c.id, c.name ORDER BY ROUND(AVG(n.vram_gb), 1) DESC, c.name ASC",
        ),
        (
            "Return `[region, prod_vram_gb]` summing `vram_gb` of active nodes in `prod` clusters per `region` (only regions with `prod` active clusters, `0` if 0 nodes), ordered by `region ASC`.",
            "SELECT c.region, COALESCE(SUM(n.vram_gb), 0) FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL AND c.tier = 'prod' GROUP BY c.region ORDER BY c.region ASC",
        ),
        (
            "Return `[hostname, vram_gb]` of the active node(s) with the maximum `vram_gb` across the entire active fleet, ordered by `hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT hostname, vram_gb FROM active_nodes WHERE vram_gb = (SELECT MAX(vram_gb) FROM active_nodes) ORDER BY hostname ASC",
        ),
        (
            "Return `[cluster_name, distinct_gpu_models]` for every active cluster (`0` if no active nodes), ordered by `distinct_gpu_models DESC, cluster_name ASC`.",
            "SELECT c.name, COUNT(DISTINCT n.gpu_model) FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY COUNT(DISTINCT n.gpu_model) DESC, c.name ASC",
        ),
        (
            "Return `[hostname, vram_share_pct]` for every active node where `vram_share_pct = ROUND(vram_gb * 100.0 / total_active_vram_gb, 2)`, ordered by `vram_share_pct DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, tot AS (SELECT SUM(vram_gb) AS s FROM active_nodes) SELECT a.hostname, ROUND(a.vram_gb * 100.0 / tot.s, 2) FROM active_nodes a CROSS JOIN tot ORDER BY ROUND(a.vram_gb * 100.0 / tot.s, 2) DESC, a.hostname ASC",
        ),
        (
            "Return `[cluster_name, hostname, vram_gb]` for the highest-VRAM active node in each active cluster that has active nodes (tie-break smallest `hostname`), ordered by `cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, ranked AS (SELECT c.name AS cname, a.hostname, a.vram_gb, ROW_NUMBER() OVER (PARTITION BY a.cluster_id ORDER BY a.vram_gb DESC, a.hostname ASC) AS rn FROM active_nodes a JOIN clusters c ON c.id = a.cluster_id) SELECT cname, hostname, vram_gb FROM ranked WHERE rn = 1 ORDER BY cname ASC",
        ),
        # =====================================================================
        # FAMILY 2 (21-40): Services, Deployments, Version Drift, Coverage
        # =====================================================================
        (
            "Return `[service_name, active_deployment_count]` for every service (`0` if none; active deployments on active nodes only), ordered by `active_deployment_count DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name, COUNT(d.id) FROM services s LEFT JOIN active_deps d ON d.service_id = s.id GROUP BY s.id, s.name ORDER BY COUNT(d.id) DESC, s.name ASC",
        ),
        (
            "Return `[service_name]` of services that currently have ZERO active deployments on active nodes, ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name FROM services s LEFT JOIN active_deps d ON d.service_id = s.id WHERE d.id IS NULL ORDER BY s.name ASC",
        ),
        (
            "Return `[service_name, distinct_versions]` for services running more than 1 distinct version across active deployments on active nodes (version drift), ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name, COUNT(DISTINCT d.version) FROM services s JOIN active_deps d ON d.service_id = s.id GROUP BY s.id, s.name HAVING COUNT(DISTINCT d.version) > 1 ORDER BY s.name ASC",
        ),
        (
            "Return `[team, service_count, active_deployment_count]` for every team (`0` if no active deployments), ordered by `team ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.team, COUNT(DISTINCT s.id), COUNT(d.id) FROM services s LEFT JOIN active_deps d ON d.service_id = s.id GROUP BY s.team ORDER BY s.team ASC",
        ),
        (
            "Return `[hostname, active_service_count]` for every active node (`0` if none), ordered by `active_service_count DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT a.hostname, COUNT(DISTINCT d.service_id) FROM active_nodes a LEFT JOIN deployments d ON d.node_id = a.id AND d.active = 1 GROUP BY a.id, a.hostname ORDER BY COUNT(DISTINCT d.service_id) DESC, a.hostname ASC",
        ),
        (
            "Return `[hostname]` of active nodes hosting ZERO active deployments, ordered by `hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT a.hostname FROM active_nodes a LEFT JOIN deployments d ON d.node_id = a.id AND d.active = 1 WHERE d.id IS NULL ORDER BY a.hostname ASC",
        ),
        (
            "Return `[service_name, distinct_active_clusters]` for every service (`0` if none), ordered by `distinct_active_clusters DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name, COUNT(DISTINCT n.cluster_id) FROM services s LEFT JOIN active_deps d ON d.service_id = s.id LEFT JOIN nodes n ON n.id = d.node_id GROUP BY s.id, s.name ORDER BY COUNT(DISTINCT n.cluster_id) DESC, s.name ASC",
        ),
        (
            "Return `[service_name, distinct_regions]` for every service (`0` if none), ordered by `distinct_regions DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name, COUNT(DISTINCT c.region) FROM services s LEFT JOIN active_deps d ON d.service_id = s.id LEFT JOIN nodes n ON n.id = d.node_id LEFT JOIN clusters c ON c.id = n.cluster_id GROUP BY s.id, s.name ORDER BY COUNT(DISTINCT c.region) DESC, s.name ASC",
        ),
        (
            "Return `[service_name, latest_deployed_date]` (`strftime('%Y-%m-%d', MAX(deployed_epoch), 'unixepoch')`) for services with at least one active deployment on active nodes, ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name, strftime('%Y-%m-%d', MAX(d.deployed_epoch), 'unixepoch') FROM services s JOIN active_deps d ON d.service_id = s.id GROUP BY s.id, s.name ORDER BY s.name ASC",
        ),
        (
            "Return `[service_name, hostname, version]` for all active deployments of criticality-1 services on active nodes, ordered by `service_name ASC, hostname ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name, n.hostname, d.version FROM active_deps d JOIN services s ON s.id = d.service_id JOIN nodes n ON n.id = d.node_id WHERE s.criticality = 1 ORDER BY s.name ASC, n.hostname ASC",
        ),
        (
            "Return `[cluster_name, active_service_count]` counting distinct services with active deployments in each active cluster (`0` if none), ordered by `active_service_count DESC, cluster_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT c.name, COUNT(DISTINCT d.service_id) FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL LEFT JOIN active_deps d ON d.node_id = n.id WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY COUNT(DISTINCT d.service_id) DESC, c.name ASC",
        ),
        (
            "Return `[service_name, prod_node_count]` counting distinct active `prod`-cluster nodes running each service (`0` if none) for EVERY service, ordered by `prod_node_count DESC, service_name ASC`.",
            "WITH prod_deps AS (SELECT d.service_id, d.node_id FROM deployments d JOIN nodes n ON n.id = d.node_id JOIN clusters c ON c.id = n.cluster_id WHERE d.active = 1 AND c.archived_at IS NULL AND n.decommissioned_at IS NULL AND c.tier = 'prod') SELECT s.name, COUNT(DISTINCT p.node_id) FROM services s LEFT JOIN prod_deps p ON p.service_id = s.id GROUP BY s.id, s.name ORDER BY COUNT(DISTINCT p.node_id) DESC, s.name ASC",
        ),
        (
            "Return `[service_name]` of criticality-1 services that have fewer than 2 active deployments on active `prod` nodes (redundancy risk), ordered by `service_name ASC`.",
            "WITH prod_deps AS (SELECT d.service_id, d.node_id FROM deployments d JOIN nodes n ON n.id = d.node_id JOIN clusters c ON c.id = n.cluster_id WHERE d.active = 1 AND c.archived_at IS NULL AND n.decommissioned_at IS NULL AND c.tier = 'prod') SELECT s.name FROM services s LEFT JOIN prod_deps p ON p.service_id = s.id WHERE s.criticality = 1 GROUP BY s.id, s.name HAVING COUNT(DISTINCT p.node_id) < 2 ORDER BY s.name ASC",
        ),
        (
            "Return `[service_name, total_vram_gb]` summing `vram_gb` of distinct active nodes running each service (`0` if none) for every service, ordered by `total_vram_gb DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, svc_nodes AS (SELECT DISTINCT d.service_id, n.id AS node_id, n.vram_gb FROM active_deps d JOIN nodes n ON n.id = d.node_id) SELECT s.name, COALESCE(SUM(sn.vram_gb), 0) FROM services s LEFT JOIN svc_nodes sn ON sn.service_id = s.id GROUP BY s.id, s.name ORDER BY COALESCE(SUM(sn.vram_gb), 0) DESC, s.name ASC",
        ),
        (
            "Return `[team, distinct_active_nodes]` counting distinct active nodes hosting at least one active deployment for each team (`0` if none), ordered by `distinct_active_nodes DESC, team ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.team, COUNT(DISTINCT d.node_id) FROM services s LEFT JOIN active_deps d ON d.service_id = s.id GROUP BY s.team ORDER BY COUNT(DISTINCT d.node_id) DESC, s.team ASC",
        ),
        (
            "Return `[service_name, latest_version]` of the most recently deployed (`MAX(deployed_epoch)`, tie-break lexicographically largest `version`) active deployment per service (only services with active deployments), ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, ranked AS (SELECT s.name, d.version, ROW_NUMBER() OVER (PARTITION BY s.id ORDER BY d.deployed_epoch DESC, d.version DESC) AS rn FROM active_deps d JOIN services s ON s.id = d.service_id) SELECT name, version FROM ranked WHERE rn = 1 ORDER BY name ASC",
        ),
        (
            "Return `[hostname, service_name, version]` for active deployments running on active nodes whose `status != 'ready'`, ordered by `hostname ASC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT n.hostname, s.name, d.version FROM active_deps d JOIN nodes n ON n.id = d.node_id JOIN services s ON s.id = d.service_id WHERE n.status != 'ready' ORDER BY n.hostname ASC, s.name ASC",
        ),
        (
            "Return `[service_name, inactive_deployment_count]` counting explicitly inactive (`active = 0`) deployment rows per service for EVERY service (`0` if none), ordered by `inactive_deployment_count DESC, service_name ASC`.",
            "SELECT s.name, COUNT(d.id) FROM services s LEFT JOIN deployments d ON d.service_id = s.id AND d.active = 0 GROUP BY s.id, s.name ORDER BY COUNT(d.id) DESC, s.name ASC",
        ),
        (
            "Return `[hostname, cluster_name]` of active nodes hosting 2 or more distinct active services, ordered by `hostname ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT n.hostname, c.name FROM active_deps d JOIN nodes n ON n.id = d.node_id JOIN clusters c ON c.id = n.cluster_id GROUP BY n.id, n.hostname, c.name HAVING COUNT(DISTINCT d.service_id) >= 2 ORDER BY n.hostname ASC",
        ),
        (
            "Return `[service_name]` of services that have an active deployment on an INACTIVE node (decommissioned node or archived cluster — stale deployment leak), ordered by `service_name ASC`.",
            "SELECT DISTINCT s.name FROM deployments d JOIN services s ON s.id = d.service_id JOIN nodes n ON n.id = d.node_id JOIN clusters c ON c.id = n.cluster_id WHERE d.active = 1 AND (n.decommissioned_at IS NOT NULL OR c.archived_at IS NOT NULL) ORDER BY s.name ASC",
        ),
        # =====================================================================
        # FAMILY 3 (41-60): Valid Incidents, Severity, Unresolved, MTTR
        # =====================================================================
        (
            "Return `[service_name, valid_incident_count]` counting valid (`cancelled = 0`, active-node) incidents for EVERY service (`0` if none), ordered by `valid_incident_count DESC, service_name ASC`.",
            f"WITH {VALID_INC_CTE} SELECT s.name, COUNT(v.id) FROM services s LEFT JOIN valid_inc v ON v.service_id = s.id GROUP BY s.id, s.name ORDER BY COUNT(v.id) DESC, s.name ASC",
        ),
        (
            "Return `[severity, incident_count]` for valid incidents on active nodes grouped by `severity`, ordered by `severity ASC`.",
            f"WITH {VALID_INC_CTE} SELECT severity, COUNT(*) FROM valid_inc GROUP BY severity ORDER BY severity ASC",
        ),
        (
            "Return `[incident_id, service_name, hostname, severity]` for all valid UNRESOLVED (`resolved_epoch IS NULL`) incidents on active nodes, ordered by `incident_id ASC`.",
            f"WITH {VALID_INC_CTE} SELECT v.id, s.name, n.hostname, v.severity FROM valid_inc v JOIN services s ON s.id = v.service_id JOIN nodes n ON n.id = v.node_id WHERE v.resolved_epoch IS NULL ORDER BY v.id ASC",
        ),
        (
            "Return `[service_name, avg_mttr_min]` computing average resolved duration in minutes (`ROUND(AVG((resolved_epoch - opened_epoch)/60.0), 1)`) for valid resolved incidents on active nodes (only services with >=1 resolved valid incident), ordered by `avg_mttr_min DESC, service_name ASC`.",
            f"WITH {VALID_INC_CTE} SELECT s.name, ROUND(AVG((v.resolved_epoch - v.opened_epoch) / 60.0), 1) FROM valid_inc v JOIN services s ON s.id = v.service_id WHERE v.resolved_epoch IS NOT NULL GROUP BY s.id, s.name ORDER BY ROUND(AVG((v.resolved_epoch - v.opened_epoch) / 60.0), 1) DESC, s.name ASC",
        ),
        (
            "Return `[team, sev1_count, total_valid_incidents]` for every team (`0` if none; valid active-node incidents only), ordered by `sev1_count DESC, total_valid_incidents DESC, team ASC`.",
            f"WITH {VALID_INC_CTE} SELECT s.team, SUM(CASE WHEN v.severity = 'sev1' THEN 1 ELSE 0 END), COUNT(v.id) FROM services s LEFT JOIN valid_inc v ON v.service_id = s.id GROUP BY s.team ORDER BY SUM(CASE WHEN v.severity = 'sev1' THEN 1 ELSE 0 END) DESC, COUNT(v.id) DESC, s.team ASC",
        ),
        (
            "Return `[cluster_name, valid_incident_count]` for every active cluster (`0` if none), ordered by `valid_incident_count DESC, cluster_name ASC`.",
            f"WITH {VALID_INC_CTE} SELECT c.name, COUNT(v.id) FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL LEFT JOIN valid_inc v ON v.node_id = n.id WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY COUNT(v.id) DESC, c.name ASC",
        ),
        (
            "Return `[hostname, valid_incident_count]` for every active node (`0` if none), ordered by `valid_incident_count DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {VALID_INC_CTE} SELECT a.hostname, COUNT(v.id) FROM active_nodes a LEFT JOIN valid_inc v ON v.node_id = a.id GROUP BY a.id, a.hostname ORDER BY COUNT(v.id) DESC, a.hostname ASC",
        ),
        (
            "Return `[utc_date, incident_count]` grouping valid active-node incidents by UTC opened date (`strftime('%Y-%m-%d', opened_epoch, 'unixepoch')`), ordered by `utc_date ASC`.",
            f"WITH {VALID_INC_CTE} SELECT strftime('%Y-%m-%d', opened_epoch, 'unixepoch') AS d, COUNT(*) FROM valid_inc GROUP BY d ORDER BY d ASC",
        ),
        (
            "Return `[incident_id, service_name, duration_min]` for all valid resolved incidents on active nodes where `duration_min = ROUND((resolved_epoch - opened_epoch)/60.0, 1)`, ordered by `duration_min DESC, incident_id ASC`.",
            f"WITH {VALID_INC_CTE} SELECT v.id, s.name, ROUND((v.resolved_epoch - v.opened_epoch)/60.0, 1) AS dur FROM valid_inc v JOIN services s ON s.id = v.service_id WHERE v.resolved_epoch IS NOT NULL ORDER BY dur DESC, v.id ASC",
        ),
        (
            "Return `[service_name]` of services that had ZERO valid active-node incidents, ordered by `service_name ASC`.",
            f"WITH {VALID_INC_CTE} SELECT s.name FROM services s LEFT JOIN valid_inc v ON v.service_id = s.id WHERE v.id IS NULL ORDER BY s.name ASC",
        ),
        (
            "Return `[hostname, max_duration_min]` for active nodes with at least one valid resolved incident, ordered by `max_duration_min DESC, hostname ASC`.",
            f"WITH {VALID_INC_CTE} SELECT n.hostname, MAX(ROUND((v.resolved_epoch - v.opened_epoch)/60.0, 1)) AS mx FROM valid_inc v JOIN nodes n ON n.id = v.node_id WHERE v.resolved_epoch IS NOT NULL GROUP BY n.id, n.hostname ORDER BY mx DESC, n.hostname ASC",
        ),
        (
            "Return `[region, unresolved_incident_count]` for every region having at least one active cluster (`0` if none; valid active-node incidents only), ordered by `region ASC`.",
            f"WITH {VALID_INC_CTE} SELECT c.region, SUM(CASE WHEN v.id IS NOT NULL AND v.resolved_epoch IS NULL THEN 1 ELSE 0 END) FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL LEFT JOIN valid_inc v ON v.node_id = n.id WHERE c.archived_at IS NULL GROUP BY c.region ORDER BY c.region ASC",
        ),
        (
            "Return `[service_name, sev1_or_sev2_count]` counting valid active-node incidents with `severity IN ('sev1','sev2')` for every service (`0` if none), ordered by `sev1_or_sev2_count DESC, service_name ASC`.",
            f"WITH {VALID_INC_CTE} SELECT s.name, SUM(CASE WHEN v.severity IN ('sev1','sev2') THEN 1 ELSE 0 END) FROM services s LEFT JOIN valid_inc v ON v.service_id = s.id GROUP BY s.id, s.name ORDER BY SUM(CASE WHEN v.severity IN ('sev1','sev2') THEN 1 ELSE 0 END) DESC, s.name ASC",
        ),
        (
            "Return `[incident_id, service_name, hostname]` for valid active-node incidents whose `opened_epoch` fell inside a maintenance window (`opened_epoch >= start_epoch AND opened_epoch < end_epoch`) on that same node, ordered by `incident_id ASC`.",
            f"WITH {VALID_INC_CTE} SELECT v.id, s.name, n.hostname FROM valid_inc v JOIN services s ON s.id = v.service_id JOIN nodes n ON n.id = v.node_id WHERE EXISTS (SELECT 1 FROM maint_windows w WHERE w.node_id = v.node_id AND v.opened_epoch >= w.start_epoch AND v.opened_epoch < w.end_epoch) ORDER BY v.id ASC",
        ),
        (
            "Return `[incident_id, service_name, hostname]` for valid active-node incidents opened OUTSIDE any maintenance window on that node, ordered by `incident_id ASC`.",
            f"WITH {VALID_INC_CTE} SELECT v.id, s.name, n.hostname FROM valid_inc v JOIN services s ON s.id = v.service_id JOIN nodes n ON n.id = v.node_id WHERE NOT EXISTS (SELECT 1 FROM maint_windows w WHERE w.node_id = v.node_id AND v.opened_epoch >= w.start_epoch AND v.opened_epoch < w.end_epoch) ORDER BY v.id ASC",
        ),
        (
            "Return `[service_name, total_downtime_min]` summing resolved incident duration in minutes (`ROUND(COALESCE(SUM((resolved_epoch - opened_epoch)/60.0), 0), 1)`) for EVERY service (valid active-node resolved incidents), ordered by `total_downtime_min DESC, service_name ASC`.",
            f"WITH {VALID_INC_CTE} SELECT s.name, ROUND(COALESCE(SUM(CASE WHEN v.resolved_epoch IS NOT NULL THEN (v.resolved_epoch - v.opened_epoch)/60.0 END), 0), 1) AS tot FROM services s LEFT JOIN valid_inc v ON v.service_id = s.id GROUP BY s.id, s.name ORDER BY tot DESC, s.name ASC",
        ),
        (
            "Return `[team, avg_mttr_min]` for teams with at least one valid resolved active-node incident, ordered by `avg_mttr_min ASC, team ASC`.",
            f"WITH {VALID_INC_CTE} SELECT s.team, ROUND(AVG((v.resolved_epoch - v.opened_epoch)/60.0), 1) AS avg_m FROM valid_inc v JOIN services s ON s.id = v.service_id WHERE v.resolved_epoch IS NOT NULL GROUP BY s.team ORDER BY avg_m ASC, s.team ASC",
        ),
        (
            "Return `[tier, valid_incident_count, cancelled_incident_count]` across active clusters grouped by `tier` (for active nodes only), ordered by `tier ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT c.tier, SUM(CASE WHEN i.id IS NOT NULL AND i.cancelled = 0 THEN 1 ELSE 0 END), SUM(CASE WHEN i.id IS NOT NULL AND i.cancelled = 1 THEN 1 ELSE 0 END) FROM clusters c LEFT JOIN active_nodes a ON a.cluster_id = c.id LEFT JOIN incidents i ON i.node_id = a.id WHERE c.archived_at IS NULL GROUP BY c.tier ORDER BY c.tier ASC",
        ),
        (
            "Return `[service_name, latest_incident_id, severity]` for the most recently opened (`MAX(opened_epoch)`, tie-break largest `id`) valid active-node incident per service (only services with valid incidents), ordered by `service_name ASC`.",
            f"WITH {VALID_INC_CTE}, r AS (SELECT s.name, v.id, v.severity, ROW_NUMBER() OVER (PARTITION BY s.id ORDER BY v.opened_epoch DESC, v.id DESC) AS rn FROM valid_inc v JOIN services s ON s.id = v.service_id) SELECT name, id, severity FROM r WHERE rn = 1 ORDER BY name ASC",
        ),
        (
            "Return `[cluster_name, resolved_pct]` for active clusters having >=1 valid active-node incident, where `resolved_pct = ROUND(resolved_count * 100.0 / total_valid, 1)`, ordered by `cluster_name ASC`.",
            f"WITH {VALID_INC_CTE} SELECT c.name, ROUND(SUM(CASE WHEN v.resolved_epoch IS NOT NULL THEN 1 ELSE 0 END)*100.0/COUNT(*), 1) FROM valid_inc v JOIN nodes n ON n.id = v.node_id JOIN clusters c ON c.id = n.cluster_id GROUP BY c.id, c.name ORDER BY c.name ASC",
        ),
        # =====================================================================
        # FAMILY 4 (61-80): Production Metrics & Maintenance-Window Exclusion
        # =====================================================================
        (
            "Return `[hostname, prod_req_count, prod_err_count, err_rate_pct]` over production (non-maintenance) metrics for every active node (`0` / `0.0` if none), ordered by `err_rate_pct DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE} SELECT a.hostname, COALESCE(SUM(p.req_count), 0), COALESCE(SUM(p.err_count), 0), CASE WHEN COALESCE(SUM(p.req_count), 0)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END AS rate FROM active_nodes a LEFT JOIN prod_metrics p ON p.node_id = a.id GROUP BY a.id, a.hostname ORDER BY rate DESC, a.hostname ASC",
        ),
        (
            "Return `[cluster_name, prod_req_count, err_rate_pct]` over production (non-maintenance) metrics for every active cluster (`0` / `0.0` if none), ordered by `err_rate_pct DESC, cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE} SELECT c.name, COALESCE(SUM(p.req_count), 0), CASE WHEN COALESCE(SUM(p.req_count), 0)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END AS rate FROM clusters c LEFT JOIN active_nodes a ON a.cluster_id = c.id LEFT JOIN prod_metrics p ON p.node_id = a.id WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY rate DESC, c.name ASC",
        ),
        (
            "Return `[hostname, avg_cpu_pct, avg_mem_pct]` rounded to 1 decimal over production (non-maintenance) metrics for active nodes with >=1 production metric row, ordered by `avg_cpu_pct DESC, hostname ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT n.hostname, ROUND(AVG(p.cpu_pct), 1) AS ac, ROUND(AVG(p.mem_pct), 1) FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.id, n.hostname ORDER BY ac DESC, n.hostname ASC",
        ),
        (
            "Return `[hostname, max_p95_ms]` over production (non-maintenance) metrics for active nodes with >=1 production metric row, ordered by `max_p95_ms DESC, hostname ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT n.hostname, MAX(p.p95_ms) AS mp FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.id, n.hostname ORDER BY mp DESC, n.hostname ASC",
        ),
        (
            "Return `[hostname, prod_metric_rows, maint_metric_rows]` counting non-maintenance vs in-maintenance `metrics_hourly` rows for every active node (`0` if none), ordered by `hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT a.hostname, SUM(CASE WHEN m.id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM maint_windows w WHERE w.node_id = m.node_id AND m.hour_epoch >= w.start_epoch AND m.hour_epoch < w.end_epoch) THEN 1 ELSE 0 END), SUM(CASE WHEN m.id IS NOT NULL AND EXISTS (SELECT 1 FROM maint_windows w WHERE w.node_id = m.node_id AND m.hour_epoch >= w.start_epoch AND m.hour_epoch < w.end_epoch) THEN 1 ELSE 0 END) FROM active_nodes a LEFT JOIN metrics_hourly m ON m.node_id = a.id GROUP BY a.id, a.hostname ORDER BY a.hostname ASC",
        ),
        (
            "Return `[utc_date, total_req, err_rate_pct]` over production (non-maintenance) metrics grouped by UTC date of `hour_epoch`, ordered by `utc_date ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT strftime('%Y-%m-%d', hour_epoch, 'unixepoch') AS d, SUM(req_count), CASE WHEN SUM(req_count)=0 THEN 0.0 ELSE ROUND(SUM(err_count)*100.0/SUM(req_count), 2) END FROM prod_metrics GROUP BY d ORDER BY d ASC",
        ),
        (
            "Return `[region, prod_req_count, err_rate_pct]` over production metrics for every region with at least one active cluster (`0` / `0.0` if none), ordered by `region ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE} SELECT c.region, COALESCE(SUM(p.req_count), 0), CASE WHEN COALESCE(SUM(p.req_count), 0)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END FROM clusters c LEFT JOIN active_nodes a ON a.cluster_id = c.id LEFT JOIN prod_metrics p ON p.node_id = a.id WHERE c.archived_at IS NULL GROUP BY c.region ORDER BY c.region ASC",
        ),
        (
            "Return `[hostname]` of active nodes that have >=1 production metric row with `cpu_pct >= 70.0` OR `mem_pct >= 80.0`, ordered by `hostname ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT DISTINCT n.hostname FROM prod_metrics p JOIN nodes n ON n.id = p.node_id WHERE p.cpu_pct >= 70.0 OR p.mem_pct >= 80.0 ORDER BY n.hostname ASC",
        ),
        (
            "Return `[hostname]` of active nodes with ZERO production metric rows (either no metrics at all or all metrics fell in maintenance), ordered by `hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE} SELECT a.hostname FROM active_nodes a LEFT JOIN prod_metrics p ON p.node_id = a.id WHERE p.id IS NULL ORDER BY a.hostname ASC",
        ),
        (
            "Return `[tier, avg_p95_ms]` rounded to 1 decimal over production metrics for tiers having >=1 production metric row, ordered by `avg_p95_ms DESC, tier ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT c.tier, ROUND(AVG(p.p95_ms), 1) AS ap FROM prod_metrics p JOIN nodes n ON n.id = p.node_id JOIN clusters c ON c.id = n.cluster_id GROUP BY c.tier ORDER BY ap DESC, c.tier ASC",
        ),
        (
            "Return `[gpu_model, total_prod_reqs, err_rate_pct]` over production metrics grouped by `gpu_model` (only active GPU models with >=1 production metric row), ordered by `total_prod_reqs DESC, gpu_model ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT n.gpu_model, SUM(p.req_count) AS tr, CASE WHEN SUM(p.req_count)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.gpu_model ORDER BY tr DESC, n.gpu_model ASC",
        ),
        (
            "Return `[hostname, suppressed_err_count]` summing `err_count` ONLY from in-maintenance metric rows for active nodes that have at least one in-maintenance metric row, ordered by `suppressed_err_count DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT a.hostname, SUM(m.err_count) AS se FROM active_nodes a JOIN metrics_hourly m ON m.node_id = a.id WHERE EXISTS (SELECT 1 FROM maint_windows w WHERE w.node_id = m.node_id AND m.hour_epoch >= w.start_epoch AND m.hour_epoch < w.end_epoch) GROUP BY a.id, a.hostname ORDER BY se DESC, a.hostname ASC",
        ),
        (
            "Return `[hostname, peak_hour_utc, max_p95_ms]` for each active node with production metrics showing the `strftime('%Y-%m-%d', hour_epoch, 'unixepoch')` of its highest `p95_ms` production hour (tie-break earliest `hour_epoch`), ordered by `hostname ASC`.",
            f"WITH {PROD_METRICS_CTE}, r AS (SELECT n.hostname, strftime('%Y-%m-%d', p.hour_epoch, 'unixepoch') AS d, p.p95_ms, ROW_NUMBER() OVER (PARTITION BY n.id ORDER BY p.p95_ms DESC, p.hour_epoch ASC) AS rn FROM prod_metrics p JOIN nodes n ON n.id = p.node_id) SELECT hostname, d, p95_ms FROM r WHERE rn = 1 ORDER BY hostname ASC",
        ),
        (
            "Return `[cluster_name, total_maint_hours]` summing `(end_epoch - start_epoch) / 3600.0` rounded to 1 decimal across `maint_windows` on active nodes for EVERY active cluster (`0.0` if none), ordered by `total_maint_hours DESC, cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT c.name, ROUND(COALESCE(SUM((w.end_epoch - w.start_epoch)/3600.0), 0.0), 1) AS mh FROM clusters c LEFT JOIN active_nodes a ON a.cluster_id = c.id LEFT JOIN maint_windows w ON w.node_id = a.id WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY mh DESC, c.name ASC",
        ),
        (
            "Return `[hostname, prod_req_share_pct]` for active nodes with `SUM(req_count) > 0` in production metrics, where share is `ROUND(node_reqs * 100.0 / fleet_prod_reqs, 2)`, ordered by `prod_req_share_pct DESC, hostname ASC`.",
            f"WITH {PROD_METRICS_CTE}, per AS (SELECT n.hostname, SUM(p.req_count) AS r FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.id, n.hostname HAVING SUM(p.req_count) > 0), tot AS (SELECT SUM(r) AS tr FROM per) SELECT per.hostname, ROUND(per.r * 100.0 / tot.tr, 2) AS sh FROM per CROSS JOIN tot ORDER BY sh DESC, per.hostname ASC",
        ),
        (
            "Return `[hostname, err_rate_pct]` of active nodes whose production error rate is strictly greater than `1.0` percent, ordered by `err_rate_pct DESC, hostname ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT n.hostname, ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) AS rate FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.id, n.hostname HAVING SUM(p.req_count) > 0 AND ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) > 1.0 ORDER BY rate DESC, n.hostname ASC",
        ),
        (
            "Return `[hostname, zero_req_hours]` counting production metric rows where `req_count = 0` for every active node (`0` if none), ordered by `zero_req_hours DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE} SELECT a.hostname, SUM(CASE WHEN p.id IS NOT NULL AND p.req_count = 0 THEN 1 ELSE 0 END) AS z FROM active_nodes a LEFT JOIN prod_metrics p ON p.node_id = a.id GROUP BY a.id, a.hostname ORDER BY z DESC, a.hostname ASC",
        ),
        (
            "Return `[reason, window_count, total_hours]` for `maint_windows` on active nodes grouped by `reason` (`total_hours` rounded to 1 decimal), ordered by `total_hours DESC, reason ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT w.reason, COUNT(*), ROUND(SUM((w.end_epoch - w.start_epoch)/3600.0), 1) AS th FROM maint_windows w JOIN active_nodes a ON a.id = w.node_id GROUP BY w.reason ORDER BY th DESC, w.reason ASC",
        ),
        (
            "Return `[hostname, cpu_minus_mem]` where `cpu_minus_mem = ROUND(AVG(cpu_pct) - AVG(mem_pct), 1)` over production metrics for active nodes with production metrics, ordered by `cpu_minus_mem DESC, hostname ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT n.hostname, ROUND(AVG(p.cpu_pct) - AVG(p.mem_pct), 1) AS diff FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.id, n.hostname ORDER BY diff DESC, n.hostname ASC",
        ),
        (
            "Return `[cluster_name, max_prod_cpu_pct]` for active clusters with production metrics, ordered by `max_prod_cpu_pct DESC, cluster_name ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT c.name, MAX(p.cpu_pct) AS mc FROM prod_metrics p JOIN nodes n ON n.id = p.node_id JOIN clusters c ON c.id = n.cluster_id GROUP BY c.id, c.name ORDER BY mc DESC, c.name ASC",
        ),
        # =====================================================================
        # FAMILY 5 (81-100): Cross-Table SLA Breaches (Services + Deployments + Prod Metrics)
        # =====================================================================
        (
            "Return `[service_name, breach_hours]` counting production (non-maintenance) metric rows on nodes actively running that service where `p95_ms > services.sla_ms`, for EVERY service (`0` if none), ordered by `breach_hours DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, SUM(CASE WHEN p.p95_ms > s.sla_ms THEN 1 ELSE 0 END) AS bh FROM services s LEFT JOIN svc_node sn ON sn.service_id = s.id LEFT JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.id, s.name ORDER BY bh DESC, s.name ASC",
        ),
        (
            "Return `[service_name, hostname, max_p95_ms, sla_ms]` for `(service, active node)` pairs actively deployed together that had at least one production SLA breach (`p95_ms > sla_ms`), ordered by `service_name ASC, hostname ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, n.hostname, MAX(p.p95_ms), s.sla_ms FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN nodes n ON n.id = sn.node_id JOIN prod_metrics p ON p.node_id = sn.node_id WHERE p.p95_ms > s.sla_ms GROUP BY s.id, s.name, n.id, n.hostname, s.sla_ms ORDER BY s.name ASC, n.hostname ASC",
        ),
        (
            "Return `[service_name, sla_compliance_pct]` for services with >=1 production metric row on their actively deployed nodes, where `sla_compliance_pct = ROUND(SUM(CASE WHEN p95_ms <= sla_ms THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1)`, ordered by `sla_compliance_pct ASC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, ROUND(SUM(CASE WHEN p.p95_ms <= s.sla_ms THEN 1 ELSE 0 END)*100.0/COUNT(*), 1) AS comp FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.id, s.name ORDER BY comp ASC, s.name ASC",
        ),
        (
            "Return `[team, breach_hours]` summing production SLA breach hours (`p95_ms > sla_ms` on distinct actively deployed `(service, node)` pairs) for EVERY team (`0` if none), ordered by `breach_hours DESC, team ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.team, SUM(CASE WHEN p.p95_ms > s.sla_ms THEN 1 ELSE 0 END) AS bh FROM services s LEFT JOIN svc_node sn ON sn.service_id = s.id LEFT JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.team ORDER BY bh DESC, s.team ASC",
        ),
        (
            "Return `[service_name, prod_req_count, err_rate_pct]` aggregating production metrics across distinct active nodes running each service, for EVERY service (`0` / `0.0` if none), ordered by `err_rate_pct DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, COALESCE(SUM(p.req_count), 0), CASE WHEN COALESCE(SUM(p.req_count), 0)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END AS rate FROM services s LEFT JOIN svc_node sn ON sn.service_id = s.id LEFT JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.id, s.name ORDER BY rate DESC, s.name ASC",
        ),
        (
            "Return `[service_name]` of criticality-1 services that suffered at least one production SLA breach (`p95_ms > sla_ms`), ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT DISTINCT s.name FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id WHERE s.criticality = 1 AND p.p95_ms > s.sla_ms ORDER BY s.name ASC",
        ),
        (
            "Return `[service_name, worst_overrun_ms]` where `worst_overrun_ms = MAX(p95_ms - sla_ms)` across production SLA breaches (only services with >=1 breach), ordered by `worst_overrun_ms DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, MAX(p.p95_ms - s.sla_ms) AS ov FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id WHERE p.p95_ms > s.sla_ms GROUP BY s.id, s.name ORDER BY ov DESC, s.name ASC",
        ),
        (
            "Return `[cluster_name, breaching_service_count]` counting distinct services with >=1 production SLA breach in each active cluster (`0` if none), ordered by `breaching_service_count DESC, cluster_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, breaches AS (SELECT DISTINCT n.cluster_id, s.id AS service_id FROM active_deps d JOIN services s ON s.id = d.service_id JOIN nodes n ON n.id = d.node_id JOIN prod_metrics p ON p.node_id = d.node_id WHERE p.p95_ms > s.sla_ms) SELECT c.name, COUNT(b.service_id) AS bc FROM clusters c LEFT JOIN breaches b ON b.cluster_id = c.id WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY bc DESC, c.name ASC",
        ),
        (
            "Return `[hostname, tightest_sla_ms]` showing the minimum `sla_ms` among services actively deployed on each active node (only active nodes with >=1 active deployment), ordered by `tightest_sla_ms ASC, hostname ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT n.hostname, MIN(s.sla_ms) AS ms FROM active_deps d JOIN nodes n ON n.id = d.node_id JOIN services s ON s.id = d.service_id GROUP BY n.id, n.hostname ORDER BY ms ASC, n.hostname ASC",
        ),
        (
            "Return `[service_name]` of services actively deployed on >=1 active node with production metrics that had ZERO production SLA breaches, ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.id, s.name HAVING SUM(CASE WHEN p.p95_ms > s.sla_ms THEN 1 ELSE 0 END) = 0 ORDER BY s.name ASC",
        ),
        (
            "Return `[utc_date, breach_service_hours]` counting `(service_id, node_id, hour_epoch)` production SLA breaches grouped by UTC date, ordered by `utc_date ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT strftime('%Y-%m-%d', p.hour_epoch, 'unixepoch') AS d, COUNT(*) FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id WHERE p.p95_ms > s.sla_ms GROUP BY d ORDER BY d ASC",
        ),
        (
            "Return `[service_name, avg_p95_ms, sla_ms]` rounded to 1 decimal over production metrics on actively deployed nodes (only services with production metrics), ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, ROUND(AVG(p.p95_ms), 1), s.sla_ms FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.id, s.name, s.sla_ms ORDER BY s.name ASC",
        ),
        (
            "Return `[service_name, maint_breach_hours]` counting IN-MAINTENANCE metric rows where `p95_ms > sla_ms` on actively deployed nodes for every service (`0` if none), ordered by `maint_breach_hours DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps), maint_m AS (SELECT m.* FROM metrics_hourly m WHERE EXISTS (SELECT 1 FROM maint_windows w WHERE w.node_id = m.node_id AND m.hour_epoch >= w.start_epoch AND m.hour_epoch < w.end_epoch)) SELECT s.name, SUM(CASE WHEN mm.p95_ms > s.sla_ms THEN 1 ELSE 0 END) AS mbh FROM services s LEFT JOIN svc_node sn ON sn.service_id = s.id LEFT JOIN maint_m mm ON mm.node_id = sn.node_id GROUP BY s.id, s.name ORDER BY mbh DESC, s.name ASC",
        ),
        (
            "Return `[region, breach_hours]` counting production SLA breaches across actively deployed `(service, node)` pairs for every active-cluster region (`0` if none), ordered by `breach_hours DESC, region ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT d.service_id, d.node_id, n.cluster_id FROM active_deps d JOIN nodes n ON n.id = d.node_id), br AS (SELECT sn.cluster_id, COUNT(*) AS cnt FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id WHERE p.p95_ms > s.sla_ms GROUP BY sn.cluster_id) SELECT c.region, COALESCE(SUM(br.cnt), 0) AS bh FROM clusters c LEFT JOIN br ON br.cluster_id = c.id WHERE c.archived_at IS NULL GROUP BY c.region ORDER BY bh DESC, c.region ASC",
        ),
        (
            "Return `[service_name, headroom_ms]` where `headroom_ms = sla_ms - MAX(p95_ms)` over production metrics (negative means breach) for services with production metrics, ordered by `headroom_ms ASC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, s.sla_ms - MAX(p.p95_ms) AS hr FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.id, s.name, s.sla_ms ORDER BY hr ASC, s.name ASC",
        ),
        (
            "Return `[hostname, breached_services]` counting distinct actively deployed services whose `sla_ms < p95_ms` in >=1 production metric hour on that node, for every active node (`0` if none), ordered by `breached_services DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, br AS (SELECT DISTINCT d.node_id, s.id AS service_id FROM active_deps d JOIN services s ON s.id = d.service_id JOIN prod_metrics p ON p.node_id = d.node_id WHERE p.p95_ms > s.sla_ms) SELECT a.hostname, COUNT(br.service_id) AS bs FROM active_nodes a LEFT JOIN br ON br.node_id = a.id GROUP BY a.id, a.hostname ORDER BY bs DESC, a.hostname ASC",
        ),
        (
            "Return `[service_name, prod_req_count]` for services whose production error rate across actively deployed nodes is strictly below `1.0` percent (and `SUM(req_count) > 0`), ordered by `prod_req_count DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, SUM(p.req_count) AS rq FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.id, s.name HAVING SUM(p.req_count) > 0 AND ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) < 1.0 ORDER BY rq DESC, s.name ASC",
        ),
        (
            "Return `[tier, sla_compliance_pct]` over production metrics on actively deployed `(service, node)` pairs grouped by cluster `tier` (only tiers with >=1 pair-hour), ordered by `tier ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT d.service_id, d.node_id, c.tier FROM active_deps d JOIN nodes n ON n.id = d.node_id JOIN clusters c ON c.id = n.cluster_id) SELECT sn.tier, ROUND(SUM(CASE WHEN p.p95_ms <= s.sla_ms THEN 1 ELSE 0 END)*100.0/COUNT(*), 1) FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY sn.tier ORDER BY sn.tier ASC",
        ),
        (
            "Return `[service_name, worst_node]` showing the `hostname` with the highest `MAX(p95_ms)` production latency among active nodes running that service (tie-break smallest `hostname`; only services with production metrics), ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps), per AS (SELECT s.name AS sname, n.hostname, MAX(p.p95_ms) AS mp, ROW_NUMBER() OVER (PARTITION BY s.id ORDER BY MAX(p.p95_ms) DESC, n.hostname ASC) AS rn FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN nodes n ON n.id = sn.node_id JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.id, s.name, n.id, n.hostname) SELECT sname, hostname FROM per WHERE rn = 1 ORDER BY sname ASC",
        ),
        (
            "Return `[service_name, err_per_1k_req]` where `err_per_1k_req = CASE WHEN COALESCE(SUM(req_count),0)=0 THEN 0.0 ELSE ROUND(SUM(err_count)*1000.0/SUM(req_count), 2) END` over production metrics on actively deployed nodes for every service, ordered by `err_per_1k_req DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, CASE WHEN COALESCE(SUM(p.req_count),0)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*1000.0/SUM(p.req_count), 2) END AS e1k FROM services s LEFT JOIN svc_node sn ON sn.service_id = s.id LEFT JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.id, s.name ORDER BY e1k DESC, s.name ASC",
        ),
        # =====================================================================
        # FAMILY 6 (101-120): Multi-Signal Health, Risk & Correlation Queries
        # =====================================================================
        (
            "Return `[service_name, active_nodes, valid_incidents, breach_hours]` combining all three signals for EVERY service (`0` if none), ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {VALID_INC_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps), dep_c AS (SELECT service_id, COUNT(*) AS n FROM svc_node GROUP BY service_id), inc_c AS (SELECT service_id, COUNT(*) AS n FROM valid_inc GROUP BY service_id), br_c AS (SELECT sn.service_id, COUNT(*) AS n FROM svc_node sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id WHERE p.p95_ms > s.sla_ms GROUP BY sn.service_id) SELECT s.name, COALESCE(dep_c.n, 0), COALESCE(inc_c.n, 0), COALESCE(br_c.n, 0) FROM services s LEFT JOIN dep_c ON dep_c.service_id = s.id LEFT JOIN inc_c ON inc_c.service_id = s.id LEFT JOIN br_c ON br_c.service_id = s.id ORDER BY s.name ASC",
        ),
        (
            "Return `[hostname]` of active nodes that have BOTH >=1 valid incident AND >=1 active deployment, ordered by `hostname ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {VALID_INC_CTE} SELECT DISTINCT n.hostname FROM active_deps d JOIN valid_inc v ON v.node_id = d.node_id JOIN nodes n ON n.id = d.node_id ORDER BY n.hostname ASC",
        ),
        (
            "Return `[service_name]` of services that had >=1 valid active-node incident AND >=1 production SLA breach, ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {VALID_INC_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT DISTINCT s.name FROM services s WHERE EXISTS (SELECT 1 FROM valid_inc v WHERE v.service_id = s.id) AND EXISTS (SELECT 1 FROM svc_node sn JOIN prod_metrics p ON p.node_id = sn.node_id WHERE sn.service_id = s.id AND p.p95_ms > s.sla_ms) ORDER BY s.name ASC",
        ),
        (
            "Return `[cluster_name, active_nodes, valid_incidents, prod_reqs]` for every active cluster (`0` if none), ordered by `cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {VALID_INC_CTE}, {PROD_METRICS_CTE}, nc AS (SELECT cluster_id, COUNT(*) AS n FROM active_nodes GROUP BY cluster_id), ic AS (SELECT a.cluster_id, COUNT(*) AS n FROM valid_inc v JOIN active_nodes a ON a.id = v.node_id GROUP BY a.cluster_id), mc AS (SELECT a.cluster_id, SUM(p.req_count) AS n FROM prod_metrics p JOIN active_nodes a ON a.id = p.node_id GROUP BY a.cluster_id) SELECT c.name, COALESCE(nc.n, 0), COALESCE(ic.n, 0), COALESCE(mc.n, 0) FROM clusters c LEFT JOIN nc ON nc.cluster_id = c.id LEFT JOIN ic ON ic.cluster_id = c.id LEFT JOIN mc ON mc.cluster_id = c.id WHERE c.archived_at IS NULL ORDER BY c.name ASC",
        ),
        (
            "Return `[hostname, risk_score]` for every active node where `risk_score = (CASE WHEN status!='ready' THEN 2 ELSE 0 END) + valid_incident_count * 3 + (CASE WHEN prod_err_rate > 1.0 THEN 2 ELSE 0 END)`, ordered by `risk_score DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {VALID_INC_CTE}, {PROD_METRICS_CTE}, ic AS (SELECT node_id, COUNT(*) AS n FROM valid_inc GROUP BY node_id), er AS (SELECT node_id, CASE WHEN SUM(req_count)=0 THEN 0.0 ELSE ROUND(SUM(err_count)*100.0/SUM(req_count), 2) END AS r FROM prod_metrics GROUP BY node_id) SELECT a.hostname, (CASE WHEN a.status != 'ready' THEN 2 ELSE 0 END) + COALESCE(ic.n, 0)*3 + (CASE WHEN COALESCE(er.r, 0.0) > 1.0 THEN 2 ELSE 0 END) AS rs FROM active_nodes a LEFT JOIN ic ON ic.node_id = a.id LEFT JOIN er ON er.node_id = a.id ORDER BY rs DESC, a.hostname ASC",
        ),
        (
            "Return `[team, active_services, total_valid_incidents, unresolved_incidents]` for every team (`0` if none), ordered by `team ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {VALID_INC_CTE}, dep_s AS (SELECT DISTINCT service_id FROM active_deps), ic AS (SELECT service_id, COUNT(*) AS tot, SUM(CASE WHEN resolved_epoch IS NULL THEN 1 ELSE 0 END) AS unr FROM valid_inc GROUP BY service_id) SELECT s.team, COUNT(DISTINCT dep_s.service_id), COALESCE(SUM(ic.tot), 0), COALESCE(SUM(ic.unr), 0) FROM services s LEFT JOIN dep_s ON dep_s.service_id = s.id LEFT JOIN ic ON ic.service_id = s.id GROUP BY s.team ORDER BY s.team ASC",
        ),
        (
            "Return `[hostname]` of active `ready` nodes that had ZERO valid incidents AND production error rate `<= 1.0` percent (or no production requests), ordered by `hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {VALID_INC_CTE}, {PROD_METRICS_CTE}, er AS (SELECT node_id, CASE WHEN SUM(req_count)=0 THEN 0.0 ELSE ROUND(SUM(err_count)*100.0/SUM(req_count), 2) END AS r FROM prod_metrics GROUP BY node_id) SELECT a.hostname FROM active_nodes a LEFT JOIN er ON er.node_id = a.id WHERE a.status = 'ready' AND NOT EXISTS (SELECT 1 FROM valid_inc v WHERE v.node_id = a.id) AND COALESCE(er.r, 0.0) <= 1.0 ORDER BY a.hostname ASC",
        ),
        (
            "Return `[service_name, incidents_per_active_node]` rounded to 2 decimals (`0.0` if 0 active nodes) for every service, ordered by `incidents_per_active_node DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {VALID_INC_CTE}, dc AS (SELECT service_id, COUNT(DISTINCT node_id) AS n FROM active_deps GROUP BY service_id), ic AS (SELECT service_id, COUNT(*) AS n FROM valid_inc GROUP BY service_id) SELECT s.name, CASE WHEN COALESCE(dc.n, 0)=0 THEN 0.0 ELSE ROUND(COALESCE(ic.n, 0)*1.0/dc.n, 2) END AS ratio FROM services s LEFT JOIN dc ON dc.service_id = s.id LEFT JOIN ic ON ic.service_id = s.id ORDER BY ratio DESC, s.name ASC",
        ),
        (
            "Return `[cluster_name]` of active clusters where EVERY active node has `status = 'ready'` (exclude clusters with 0 active nodes), ordered by `cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT c.name FROM clusters c JOIN active_nodes a ON a.cluster_id = c.id GROUP BY c.id, c.name HAVING SUM(CASE WHEN a.status != 'ready' THEN 1 ELSE 0 END) = 0 ORDER BY c.name ASC",
        ),
        (
            "Return `[hostname, active_deployments, maint_window_count]` for every active node (`0` if none), ordered by `hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, dc AS (SELECT node_id, COUNT(*) AS n FROM deployments WHERE active = 1 GROUP BY node_id), mc AS (SELECT node_id, COUNT(*) AS n FROM maint_windows GROUP BY node_id) SELECT a.hostname, COALESCE(dc.n, 0), COALESCE(mc.n, 0) FROM active_nodes a LEFT JOIN dc ON dc.node_id = a.id LEFT JOIN mc ON mc.node_id = a.id ORDER BY a.hostname ASC",
        ),
        (
            "Return `[service_name, has_unresolved_sev1]` (`1` if service has >=1 unresolved valid `sev1` incident on an active node, else `0`) for every service, ordered by `has_unresolved_sev1 DESC, service_name ASC`.",
            f"WITH {VALID_INC_CTE} SELECT s.name, CASE WHEN EXISTS (SELECT 1 FROM valid_inc v WHERE v.service_id = s.id AND v.severity = 'sev1' AND v.resolved_epoch IS NULL) THEN 1 ELSE 0 END AS flag FROM services s ORDER BY flag DESC, s.name ASC",
        ),
        (
            "Return `[hostname, reqs_per_vram_gb]` where `reqs_per_vram_gb = ROUND(COALESCE(SUM(prod_req_count), 0) * 1.0 / vram_gb, 1)` for every active node, ordered by `reqs_per_vram_gb DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE} SELECT a.hostname, ROUND(COALESCE(SUM(p.req_count), 0)*1.0/a.vram_gb, 1) AS rpv FROM active_nodes a LEFT JOIN prod_metrics p ON p.node_id = a.id GROUP BY a.id, a.hostname, a.vram_gb ORDER BY rpv DESC, a.hostname ASC",
        ),
        (
            "Return `[cluster_name, avg_incidents_per_node]` rounded to 2 decimals (`0.0` if 0 active nodes) for every active cluster, ordered by `avg_incidents_per_node DESC, cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {VALID_INC_CTE}, nc AS (SELECT cluster_id, COUNT(*) AS n FROM active_nodes GROUP BY cluster_id), ic AS (SELECT a.cluster_id, COUNT(*) AS n FROM valid_inc v JOIN active_nodes a ON a.id = v.node_id GROUP BY a.cluster_id) SELECT c.name, CASE WHEN COALESCE(nc.n,0)=0 THEN 0.0 ELSE ROUND(COALESCE(ic.n,0)*1.0/nc.n, 2) END AS avg_i FROM clusters c LEFT JOIN nc ON nc.cluster_id = c.id LEFT JOIN ic ON ic.cluster_id = c.id WHERE c.archived_at IS NULL ORDER BY avg_i DESC, c.name ASC",
        ),
        (
            "Return `[service_name]` of services that have active deployments ONLY in `prod` clusters (at least 1 active deployment, zero in non-`prod` active clusters), ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name FROM services s JOIN active_deps d ON d.service_id = s.id JOIN nodes n ON n.id = d.node_id JOIN clusters c ON c.id = n.cluster_id GROUP BY s.id, s.name HAVING SUM(CASE WHEN c.tier != 'prod' THEN 1 ELSE 0 END) = 0 ORDER BY s.name ASC",
        ),
        (
            "Return `[service_name]` of services whose active deployments span BOTH `prod` and non-`prod` active clusters, ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name FROM services s JOIN active_deps d ON d.service_id = s.id JOIN nodes n ON n.id = d.node_id JOIN clusters c ON c.id = n.cluster_id GROUP BY s.id, s.name HAVING SUM(CASE WHEN c.tier = 'prod' THEN 1 ELSE 0 END) > 0 AND SUM(CASE WHEN c.tier != 'prod' THEN 1 ELSE 0 END) > 0 ORDER BY s.name ASC",
        ),
        (
            "Return `[hostname]` of active nodes that have production metrics AND ZERO active deployments (orphaned traffic), ordered by `hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE} SELECT DISTINCT a.hostname FROM active_nodes a JOIN prod_metrics p ON p.node_id = a.id WHERE NOT EXISTS (SELECT 1 FROM deployments d WHERE d.node_id = a.id AND d.active = 1) ORDER BY a.hostname ASC",
        ),
        (
            "Return `[service_name, incident_node_not_deployed_count]` counting valid active-node incidents whose `(service_id, node_id)` has NO active deployment right now (historical/shifted node), for every service (`0` if none), ordered by `service_name ASC`.",
            f"WITH {VALID_INC_CTE}, {ACTIVE_DEPS_CTE} SELECT s.name, SUM(CASE WHEN v.id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM active_deps d WHERE d.service_id = v.service_id AND d.node_id = v.node_id) THEN 1 ELSE 0 END) FROM services s LEFT JOIN valid_inc v ON v.service_id = s.id GROUP BY s.id, s.name ORDER BY s.name ASC",
        ),
        (
            "Return `[region, prod_err_count, valid_incident_count]` for every active-cluster region (`0` if none), ordered by `region ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE}, {VALID_INC_CTE}, ec AS (SELECT a.cluster_id, SUM(p.err_count) AS e FROM prod_metrics p JOIN active_nodes a ON a.id = p.node_id GROUP BY a.cluster_id), ic AS (SELECT a.cluster_id, COUNT(*) AS n FROM valid_inc v JOIN active_nodes a ON a.id = v.node_id GROUP BY a.cluster_id) SELECT c.region, COALESCE(SUM(ec.e), 0), COALESCE(SUM(ic.n), 0) FROM clusters c LEFT JOIN ec ON ec.cluster_id = c.id LEFT JOIN ic ON ic.cluster_id = c.id WHERE c.archived_at IS NULL GROUP BY c.region ORDER BY c.region ASC",
        ),
        (
            "Return `[gpu_model, valid_incident_count]` counting valid active-node incidents per `gpu_model` across all active GPU models (`0` if none), ordered by `valid_incident_count DESC, gpu_model ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {VALID_INC_CTE} SELECT a.gpu_model, COUNT(v.id) FROM active_nodes a LEFT JOIN valid_inc v ON v.node_id = a.id GROUP BY a.gpu_model ORDER BY COUNT(v.id) DESC, a.gpu_model ASC",
        ),
        (
            "Return `[team, total_vram_gb]` summing `vram_gb` of distinct active nodes running each team's active services (`0` if none) for every team, ordered by `total_vram_gb DESC, team ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, tn AS (SELECT DISTINCT s.team, n.id AS node_id, n.vram_gb FROM services s JOIN active_deps d ON d.service_id = s.id JOIN nodes n ON n.id = d.node_id) SELECT teams.team, COALESCE(SUM(tn.vram_gb), 0) AS tv FROM (SELECT DISTINCT team FROM services) teams LEFT JOIN tn ON tn.team = teams.team GROUP BY teams.team ORDER BY tv DESC, teams.team ASC",
        ),
        # =====================================================================
        # FAMILY 7 (121-140): Window Functions, Ranking, Top-K & Comparisons
        # =====================================================================
        (
            "Return `[cluster_name, hostname, err_rate_pct]` for the single highest production-error-rate active node in each active cluster that has production metrics (tie-break smallest `hostname`), ordered by `cluster_name ASC`.",
            f"WITH {PROD_METRICS_CTE}, per AS (SELECT c.name AS cname, n.hostname, CASE WHEN SUM(p.req_count)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END AS rate FROM prod_metrics p JOIN nodes n ON n.id = p.node_id JOIN clusters c ON c.id = n.cluster_id GROUP BY c.id, c.name, n.id, n.hostname), r AS (SELECT cname, hostname, rate, ROW_NUMBER() OVER (PARTITION BY cname ORDER BY rate DESC, hostname ASC) AS rn FROM per) SELECT cname, hostname, rate FROM r WHERE rn = 1 ORDER BY cname ASC",
        ),
        (
            "Return `[rank, hostname, total_prod_reqs]` dense-ranking active nodes with production metrics by `total_prod_reqs DESC` (`DENSE_RANK()`), ordered by `rank ASC, hostname ASC`.",
            f"WITH {PROD_METRICS_CTE}, per AS (SELECT n.hostname, SUM(p.req_count) AS tr FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.id, n.hostname) SELECT DENSE_RANK() OVER (ORDER BY tr DESC) AS rk, hostname, tr FROM per ORDER BY rk ASC, hostname ASC",
        ),
        (
            "Return `[hostname, total_prod_reqs]` of the top 3 active nodes by production request count (tie-break smallest `hostname`), ordered by `total_prod_reqs DESC, hostname ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT n.hostname, SUM(p.req_count) AS tr FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.id, n.hostname ORDER BY tr DESC, n.hostname ASC LIMIT 3",
        ),
        (
            "Return `[hostname, avg_cpu_pct]` of active nodes whose production `AVG(cpu_pct)` is strictly above the overall fleet average production `cpu_pct`, ordered by `avg_cpu_pct DESC, hostname ASC`.",
            f"WITH {PROD_METRICS_CTE}, flt AS (SELECT AVG(cpu_pct) AS a FROM prod_metrics) SELECT n.hostname, ROUND(AVG(p.cpu_pct), 1) AS ac FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.id, n.hostname HAVING AVG(p.cpu_pct) > (SELECT a FROM flt) ORDER BY ac DESC, n.hostname ASC",
        ),
        (
            "Return `[service_name, valid_incidents]` of services having strictly MORE valid active-node incidents than the average valid incident count across all services (counting services with 0 incidents in the average), ordered by `valid_incidents DESC, service_name ASC`.",
            f"WITH {VALID_INC_CTE}, per AS (SELECT s.name, COUNT(v.id) AS c FROM services s LEFT JOIN valid_inc v ON v.service_id = s.id GROUP BY s.id, s.name), av AS (SELECT AVG(c) AS a FROM per) SELECT name, c FROM per WHERE c > (SELECT a FROM av) ORDER BY c DESC, name ASC",
        ),
        (
            "Return `[cluster_name, vram_rank, total_vram_gb]` ranking every active cluster by active-node `total_vram_gb DESC` using `DENSE_RANK()`, ordered by `vram_rank ASC, cluster_name ASC`.",
            "WITH per AS (SELECT c.name, COALESCE(SUM(n.vram_gb), 0) AS tv FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.id, c.name) SELECT name, DENSE_RANK() OVER (ORDER BY tv DESC) AS rk, tv FROM per ORDER BY rk ASC, name ASC",
        ),
        (
            "Return `[hostname, hour_epoch, p95_ms, prev_p95_ms]` for production metrics on active nodes having a previous production metric hour (`LAG(p95_ms)` partitioned by `node_id` ordered by `hour_epoch`), excluding rows where `prev_p95_ms IS NULL`, ordered by `hostname ASC, hour_epoch ASC`.",
            f"WITH {PROD_METRICS_CTE}, w AS (SELECT n.hostname, p.hour_epoch, p.p95_ms, LAG(p.p95_ms) OVER (PARTITION BY p.node_id ORDER BY p.hour_epoch ASC) AS prev_p FROM prod_metrics p JOIN nodes n ON n.id = p.node_id) SELECT hostname, hour_epoch, p95_ms, prev_p FROM w WHERE prev_p IS NOT NULL ORDER BY hostname ASC, hour_epoch ASC",
        ),
        (
            "Return `[hostname, hour_epoch, p95_delta]` for production metric hours where `p95_ms` strictly increased vs the node's immediately preceding production metric hour, ordered by `p95_delta DESC, hostname ASC, hour_epoch ASC`.",
            f"WITH {PROD_METRICS_CTE}, w AS (SELECT n.hostname, p.hour_epoch, p.p95_ms - LAG(p.p95_ms) OVER (PARTITION BY p.node_id ORDER BY p.hour_epoch ASC) AS delta FROM prod_metrics p JOIN nodes n ON n.id = p.node_id) SELECT hostname, hour_epoch, delta FROM w WHERE delta > 0 ORDER BY delta DESC, hostname ASC, hour_epoch ASC",
        ),
        (
            "Return `[team, top_service, valid_incidents]` showing each team's service with the most valid active-node incidents (tie-break smallest `service_name`, include teams with 0 incidents), ordered by `team ASC`.",
            f"WITH {VALID_INC_CTE}, per AS (SELECT s.team, s.name, COUNT(v.id) AS c FROM services s LEFT JOIN valid_inc v ON v.service_id = s.id GROUP BY s.id, s.team, s.name), r AS (SELECT team, name, c, ROW_NUMBER() OVER (PARTITION BY team ORDER BY c DESC, name ASC) AS rn FROM per) SELECT team, name, c FROM r WHERE rn = 1 ORDER BY team ASC",
        ),
        (
            "Return `[utc_date, daily_reqs, running_reqs]` computing cumulative production requests over UTC dates (`SUM(...) OVER (ORDER BY utc_date)`), ordered by `utc_date ASC`.",
            f"WITH {PROD_METRICS_CTE}, d AS (SELECT strftime('%Y-%m-%d', hour_epoch, 'unixepoch') AS dt, SUM(req_count) AS rq FROM prod_metrics GROUP BY dt) SELECT dt, rq, SUM(rq) OVER (ORDER BY dt ASC) FROM d ORDER BY dt ASC",
        ),
        (
            "Return `[hostname, vram_gb, cluster_vram_pct]` for every active node where `cluster_vram_pct = ROUND(vram_gb * 100.0 / SUM(vram_gb) OVER (PARTITION BY cluster_id), 1)`, ordered by `hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT hostname, vram_gb, ROUND(vram_gb * 100.0 / SUM(vram_gb) OVER (PARTITION BY cluster_id), 1) FROM active_nodes ORDER BY hostname ASC",
        ),
        (
            "Return `[service_name, sla_ms]` of the top 2 strictest (lowest `sla_ms`) services (tie-break smallest `service_name`), ordered by `sla_ms ASC, service_name ASC`.",
            "SELECT name, sla_ms FROM services ORDER BY sla_ms ASC, name ASC LIMIT 2",
        ),
        (
            "Return `[criticality, service_count, avg_sla_ms]` rounded to 1 decimal grouped by `criticality`, ordered by `criticality ASC`.",
            "SELECT criticality, COUNT(*), ROUND(AVG(sla_ms), 1) FROM services GROUP BY criticality ORDER BY criticality ASC",
        ),
        (
            "Return `[cluster_name, node_vram_rank, hostname, vram_gb]` ranking active nodes inside each active cluster by `vram_gb DESC, hostname ASC` using `ROW_NUMBER()`, ordered by `cluster_name ASC, node_vram_rank ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT c.name, ROW_NUMBER() OVER (PARTITION BY a.cluster_id ORDER BY a.vram_gb DESC, a.hostname ASC) AS rn, a.hostname, a.vram_gb FROM active_nodes a JOIN clusters c ON c.id = a.cluster_id ORDER BY c.name ASC, rn ASC",
        ),
        (
            "Return `[service_name, mttr_rank, avg_mttr_min]` dense-ranking services with >=1 valid resolved active-node incident by `avg_mttr_min DESC`, ordered by `mttr_rank ASC, service_name ASC`.",
            f"WITH {VALID_INC_CTE}, per AS (SELECT s.name, ROUND(AVG((v.resolved_epoch - v.opened_epoch)/60.0), 1) AS m FROM valid_inc v JOIN services s ON s.id = v.service_id WHERE v.resolved_epoch IS NOT NULL GROUP BY s.id, s.name) SELECT name, DENSE_RANK() OVER (ORDER BY m DESC) AS rk, m FROM per ORDER BY rk ASC, name ASC",
        ),
        (
            "Return `[hostname, prod_err_count]` of active nodes whose total production `err_count` is strictly greater than the median-or-average? Wait: strictly greater than the fleet average production `err_count` per node (across nodes with production metrics), ordered by `prod_err_count DESC, hostname ASC`.",
            f"WITH {PROD_METRICS_CTE}, per AS (SELECT n.hostname, SUM(p.err_count) AS ec FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.id, n.hostname) SELECT hostname, ec FROM per WHERE ec > (SELECT AVG(ec) FROM per) ORDER BY ec DESC, hostname ASC",
        ),
        (
            "Return `[region, top_cluster, active_node_count]` showing each active region's cluster with the most active nodes (tie-break smallest `cluster_name`), ordered by `region ASC`.",
            "WITH per AS (SELECT c.region, c.name, COUNT(n.id) AS cnt FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.id, c.region, c.name), r AS (SELECT region, name, cnt, ROW_NUMBER() OVER (PARTITION BY region ORDER BY cnt DESC, name ASC) AS rn FROM per) SELECT region, name, cnt FROM r WHERE rn = 1 ORDER BY region ASC",
        ),
        (
            "Return `[hostname, hour_epoch, req_count, running_node_reqs]` computing cumulative production `req_count` per active node ordered by `hour_epoch ASC`, ordered by `hostname ASC, hour_epoch ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT n.hostname, p.hour_epoch, p.req_count, SUM(p.req_count) OVER (PARTITION BY p.node_id ORDER BY p.hour_epoch ASC) FROM prod_metrics p JOIN nodes n ON n.id = p.node_id ORDER BY n.hostname ASC, p.hour_epoch ASC",
        ),
        (
            "Return `[service_name, total_reqs]` of the top 2 services by production requests across actively deployed nodes (tie-break smallest `service_name`; include 0-req services only if needed to fill top 2), ordered by `total_reqs DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, COALESCE(SUM(p.req_count), 0) AS tr FROM services s LEFT JOIN svc_node sn ON sn.service_id = s.id LEFT JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.id, s.name ORDER BY tr DESC, s.name ASC LIMIT 2",
        ),
        (
            "Return `[incident_id, service_name, opened_epoch, gap_hours]` showing the hours (`ROUND((opened_epoch - LAG(opened_epoch))/3600.0, 1)`) since the immediately preceding valid active-node incident for the SAME service (omit first incident per service), ordered by `service_name ASC, opened_epoch ASC`.",
            f"WITH {VALID_INC_CTE}, w AS (SELECT v.id, s.name, v.opened_epoch, ROUND((v.opened_epoch - LAG(v.opened_epoch) OVER (PARTITION BY v.service_id ORDER BY v.opened_epoch ASC, v.id ASC))/3600.0, 1) AS gap FROM valid_inc v JOIN services s ON s.id = v.service_id) SELECT id, name, opened_epoch, gap FROM w WHERE gap IS NOT NULL ORDER BY name ASC, opened_epoch ASC",
        ),
        # =====================================================================
        # FAMILY 8 (141-160): Edge-Case Audits, Set Differences, Multi-Condition
        # =====================================================================
        (
            "Return `[cluster_name]` of active clusters that have >=1 active node AND ZERO valid active-node incidents, ordered by `cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {VALID_INC_CTE} SELECT DISTINCT c.name FROM clusters c JOIN active_nodes a ON a.cluster_id = c.id WHERE NOT EXISTS (SELECT 1 FROM valid_inc v JOIN active_nodes a2 ON a2.id = v.node_id WHERE a2.cluster_id = c.id) ORDER BY c.name ASC",
        ),
        (
            "Return `[service_name]` of services that have active deployments on active nodes AND ZERO valid active-node incidents, ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {VALID_INC_CTE} SELECT DISTINCT s.name FROM services s JOIN active_deps d ON d.service_id = s.id WHERE NOT EXISTS (SELECT 1 FROM valid_inc v WHERE v.service_id = s.id) ORDER BY s.name ASC",
        ),
        (
            "Return `[hostname]` of active nodes that have >=1 maintenance window AND >=1 production metric row, ordered by `hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE} SELECT DISTINCT a.hostname FROM active_nodes a WHERE EXISTS (SELECT 1 FROM maint_windows w WHERE w.node_id = a.id) AND EXISTS (SELECT 1 FROM prod_metrics p WHERE p.node_id = a.id) ORDER BY a.hostname ASC",
        ),
        (
            "Return `[hostname]` of active nodes that had an in-maintenance metric row with `p95_ms >= 500` AND whose production (non-maintenance) `MAX(p95_ms)` stayed `< 500`, ordered by `hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE} SELECT a.hostname FROM active_nodes a WHERE EXISTS (SELECT 1 FROM metrics_hourly m JOIN maint_windows w ON w.node_id = m.node_id AND m.hour_epoch >= w.start_epoch AND m.hour_epoch < w.end_epoch WHERE m.node_id = a.id AND m.p95_ms >= 500) AND COALESCE((SELECT MAX(p.p95_ms) FROM prod_metrics p WHERE p.node_id = a.id), 0) < 500 ORDER BY a.hostname ASC",
        ),
        (
            "Return `[service_name, deployed_on_degraded_or_offline]` (`1` if any active deployment of that service runs on a non-`ready` active node, else `0`) for every service, ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name, CASE WHEN EXISTS (SELECT 1 FROM active_deps d JOIN nodes n ON n.id = d.node_id WHERE d.service_id = s.id AND n.status != 'ready') THEN 1 ELSE 0 END FROM services s ORDER BY s.name ASC",
        ),
        (
            "Return `[hostname, version_count]` counting distinct versions (both active and inactive) ever deployed to each active node (`0` if none), ordered by `version_count DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT a.hostname, COUNT(DISTINCT d.version) FROM active_nodes a LEFT JOIN deployments d ON d.node_id = a.id GROUP BY a.id, a.hostname ORDER BY COUNT(DISTINCT d.version) DESC, a.hostname ASC",
        ),
        (
            "Return `[team]` of teams that own >=1 criticality-1 service AND have ZERO unresolved valid active-node incidents across all their services, ordered by `team ASC`.",
            f"WITH {VALID_INC_CTE} SELECT DISTINCT s.team FROM services s WHERE s.criticality = 1 AND NOT EXISTS (SELECT 1 FROM valid_inc v JOIN services s2 ON s2.id = v.service_id WHERE s2.team = s.team AND v.resolved_epoch IS NULL) ORDER BY s.team ASC",
        ),
        (
            "Return `[cluster_name, active_deployments]` for active `prod` clusters ONLY (`0` if none), ordered by `active_deployments DESC, cluster_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT c.name, COUNT(d.id) FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL LEFT JOIN active_deps d ON d.node_id = n.id WHERE c.archived_at IS NULL AND c.tier = 'prod' GROUP BY c.id, c.name ORDER BY COUNT(d.id) DESC, c.name ASC",
        ),
        (
            "Return `[hostname, prod_avg_p95, maint_avg_p95]` rounded to 1 decimal (`NULL` if no rows in that bucket) for active nodes that have BOTH production and maintenance metric rows, ordered by `hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE}, mm AS (SELECT m.node_id, ROUND(AVG(m.p95_ms), 1) AS ma FROM metrics_hourly m WHERE EXISTS (SELECT 1 FROM maint_windows w WHERE w.node_id = m.node_id AND m.hour_epoch >= w.start_epoch AND m.hour_epoch < w.end_epoch) GROUP BY m.node_id), pm AS (SELECT node_id, ROUND(AVG(p95_ms), 1) AS pa FROM prod_metrics GROUP BY node_id) SELECT a.hostname, pm.pa, mm.ma FROM active_nodes a JOIN pm ON pm.node_id = a.id JOIN mm ON mm.node_id = a.id ORDER BY a.hostname ASC",
        ),
        (
            "Return `[service_name, prod_cluster_count, non_prod_cluster_count]` counting distinct active `prod` vs non-`prod` clusters running each service for EVERY service (`0` if none), ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name, COUNT(DISTINCT CASE WHEN c.tier = 'prod' THEN c.id END), COUNT(DISTINCT CASE WHEN c.tier != 'prod' THEN c.id END) FROM services s LEFT JOIN active_deps d ON d.service_id = s.id LEFT JOIN nodes n ON n.id = d.node_id LEFT JOIN clusters c ON c.id = n.cluster_id GROUP BY s.id, s.name ORDER BY s.name ASC",
        ),
        (
            "Return `[hostname, latest_deploy_version]` for active nodes with >=1 active deployment showing the `version` of their most recent active deployment (tie-break largest `version`), ordered by `hostname ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, r AS (SELECT n.hostname, d.version, ROW_NUMBER() OVER (PARTITION BY n.id ORDER BY d.deployed_epoch DESC, d.version DESC) AS rn FROM active_deps d JOIN nodes n ON n.id = d.node_id) SELECT hostname, version FROM r WHERE rn = 1 ORDER BY hostname ASC",
        ),
        (
            "Return `[region]` of active regions that have at least one active `A100` or `H100` node, ordered by `region ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT DISTINCT c.region FROM active_nodes a JOIN clusters c ON c.id = a.cluster_id WHERE a.gpu_model IN ('A100', 'H100') ORDER BY c.region ASC",
        ),
        (
            "Return `[service_name, active_node_vram_min, active_node_vram_max]` for services with >=1 active deployment on active nodes, ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name, MIN(n.vram_gb), MAX(n.vram_gb) FROM active_deps d JOIN services s ON s.id = d.service_id JOIN nodes n ON n.id = d.node_id GROUP BY s.id, s.name ORDER BY s.name ASC",
        ),
        (
            "Return `[cluster_name, err_delta]` comparing raw (including maintenance) vs production (excluding maintenance) error rate on active nodes: `ROUND(raw_err_rate - prod_err_rate, 2)` for active clusters with >=1 production request, ordered by `err_delta DESC, cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE}, raw_c AS (SELECT a.cluster_id, CASE WHEN SUM(m.req_count)=0 THEN 0.0 ELSE ROUND(SUM(m.err_count)*100.0/SUM(m.req_count), 2) END AS rr FROM metrics_hourly m JOIN active_nodes a ON a.id = m.node_id GROUP BY a.cluster_id), prod_c AS (SELECT a.cluster_id, SUM(p.req_count) AS rq, CASE WHEN SUM(p.req_count)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END AS pr FROM prod_metrics p JOIN active_nodes a ON a.id = p.node_id GROUP BY a.cluster_id HAVING SUM(p.req_count) > 0) SELECT c.name, ROUND(raw_c.rr - prod_c.pr, 2) AS d FROM clusters c JOIN prod_c ON prod_c.cluster_id = c.id JOIN raw_c ON raw_c.cluster_id = c.id ORDER BY d DESC, c.name ASC",
        ),
        (
            "Return `[hostname]` of active nodes that have >=2 production metric rows AND every single one of their production metric rows had `err_count > 0`, ordered by `hostname ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT n.hostname FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.id, n.hostname HAVING COUNT(*) >= 2 AND SUM(CASE WHEN p.err_count = 0 THEN 1 ELSE 0 END) = 0 ORDER BY n.hostname ASC",
        ),
        (
            "Return `[service_name]` of services whose active deployments all run on `ready` active nodes (at least 1 active deployment), ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name FROM services s JOIN active_deps d ON d.service_id = s.id JOIN nodes n ON n.id = d.node_id GROUP BY s.id, s.name HAVING SUM(CASE WHEN n.status != 'ready' THEN 1 ELSE 0 END) = 0 ORDER BY s.name ASC",
        ),
        (
            "Return `[incident_id, service_name, hostname, opened_date]` for valid active-node `sev1` incidents where `opened_date = strftime('%Y-%m-%d', opened_epoch, 'unixepoch')`, ordered by `opened_epoch ASC, incident_id ASC`.",
            f"WITH {VALID_INC_CTE} SELECT v.id, s.name, n.hostname, strftime('%Y-%m-%d', v.opened_epoch, 'unixepoch') FROM valid_inc v JOIN services s ON s.id = v.service_id JOIN nodes n ON n.id = v.node_id WHERE v.severity = 'sev1' ORDER BY v.opened_epoch ASC, v.id ASC",
        ),
        (
            "Return `[hostname, incident_count, active_service_count]` for active nodes that have strictly more valid incidents than active deployed services, ordered by `hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {VALID_INC_CTE}, ic AS (SELECT node_id, COUNT(*) AS n FROM valid_inc GROUP BY node_id), dc AS (SELECT node_id, COUNT(DISTINCT service_id) AS n FROM deployments WHERE active = 1 GROUP BY node_id) SELECT a.hostname, COALESCE(ic.n, 0), COALESCE(dc.n, 0) FROM active_nodes a LEFT JOIN ic ON ic.node_id = a.id LEFT JOIN dc ON dc.node_id = a.id WHERE COALESCE(ic.n, 0) > COALESCE(dc.n, 0) ORDER BY a.hostname ASC",
        ),
        (
            "Return `[team, breach_service_count]` counting distinct services owned by each team that had >=1 production SLA breach, for EVERY team (`0` if none), ordered by `breach_service_count DESC, team ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, bs AS (SELECT DISTINCT d.service_id FROM active_deps d JOIN services s ON s.id = d.service_id JOIN prod_metrics p ON p.node_id = d.node_id WHERE p.p95_ms > s.sla_ms) SELECT s.team, COUNT(bs.service_id) AS c FROM services s LEFT JOIN bs ON bs.service_id = s.id GROUP BY s.team ORDER BY c DESC, s.team ASC",
        ),
        (
            "Return `[cluster_name, active_node_count, prod_err_rate_pct]` for active clusters with >=1 active node, ordered by `prod_err_rate_pct ASC, cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE}, nc AS (SELECT cluster_id, COUNT(*) AS n FROM active_nodes GROUP BY cluster_id), er AS (SELECT a.cluster_id, CASE WHEN SUM(p.req_count)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END AS r FROM prod_metrics p JOIN active_nodes a ON a.id = p.node_id GROUP BY a.cluster_id) SELECT c.name, nc.n, COALESCE(er.r, 0.0) AS rate FROM clusters c JOIN nc ON nc.cluster_id = c.id LEFT JOIN er ON er.cluster_id = c.id WHERE c.archived_at IS NULL ORDER BY rate ASC, c.name ASC",
        ),
    ]
    # Clean phrasing on train #136
    specs[135] = (
        "Return `[hostname, prod_err_count]` of active nodes whose total production `err_count` is strictly greater than the average total production `err_count` per node (across active nodes with production metrics), ordered by `prod_err_count DESC, hostname ASC`.",
        specs[135][1],
    )
    assert len(specs) == 160, f"expected 160 train specs, got {len(specs)}"
    return [
        _make_fleet_sql(f"train-fsql-{i:03d}", "train", q, sql)
        for i, (q, sql) in enumerate(specs, start=1)
    ]


def _build_eval_tasks() -> list[dict[str, Any]]:
    """Build 50 strictly unseen held-out analytical fleet SQL queries across all 8 families."""
    specs: list[tuple[str, str]] = [
        # 1-7: Inventory & Capacity
        (
            "Return `[region, ready_vram_gb]` summing `vram_gb` of active `ready` nodes for every active-cluster region (`0` if none), ordered by `ready_vram_gb DESC, region ASC`.",
            "SELECT c.region, COALESCE(SUM(CASE WHEN n.status = 'ready' THEN n.vram_gb ELSE 0 END), 0) AS rv FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.region ORDER BY rv DESC, c.region ASC",
        ),
        (
            "Return `[cluster_name, offline_node_count]` counting active nodes with `status = 'offline'` for every active cluster (`0` if none), ordered by `offline_node_count DESC, cluster_name ASC`.",
            "SELECT c.name, SUM(CASE WHEN n.id IS NOT NULL AND n.status = 'offline' THEN 1 ELSE 0 END) AS oc FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY oc DESC, c.name ASC",
        ),
        (
            "Return `[gpu_model, ready_pct]` where `ready_pct = ROUND(ready_count * 100.0 / total_active, 1)` for every `gpu_model` present among active nodes, ordered by `ready_pct DESC, gpu_model ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT gpu_model, ROUND(SUM(CASE WHEN status='ready' THEN 1 ELSE 0 END)*100.0/COUNT(*), 1) AS rp FROM active_nodes GROUP BY gpu_model ORDER BY rp DESC, gpu_model ASC",
        ),
        (
            "Return `[cluster_name, tier]` of active clusters whose total active-node VRAM is `>= 40` GB, ordered by `cluster_name ASC`.",
            "SELECT c.name, c.tier FROM clusters c JOIN nodes n ON n.cluster_id = c.id WHERE c.archived_at IS NULL AND n.decommissioned_at IS NULL GROUP BY c.id, c.name, c.tier HAVING SUM(n.vram_gb) >= 40 ORDER BY c.name ASC",
        ),
        (
            "Return `[hostname, cluster_name, vram_gb]` of active nodes whose `vram_gb` is strictly less than the average `vram_gb` of all active nodes, ordered by `vram_gb ASC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT a.hostname, c.name, a.vram_gb FROM active_nodes a JOIN clusters c ON c.id = a.cluster_id WHERE a.vram_gb < (SELECT AVG(vram_gb) FROM active_nodes) ORDER BY a.vram_gb ASC, a.hostname ASC",
        ),
        (
            "Return `[region, degraded_or_offline_count]` counting active nodes with `status != 'ready'` for every active-cluster region (`0` if none), ordered by `degraded_or_offline_count DESC, region ASC`.",
            "SELECT c.region, SUM(CASE WHEN n.id IS NOT NULL AND n.status != 'ready' THEN 1 ELSE 0 END) AS cnt FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL WHERE c.archived_at IS NULL GROUP BY c.region ORDER BY cnt DESC, c.region ASC",
        ),
        (
            "Return `[cluster_name, min_vram_gb, max_vram_gb]` for active clusters having >=2 active nodes, ordered by `cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT c.name, MIN(a.vram_gb), MAX(a.vram_gb) FROM clusters c JOIN active_nodes a ON a.cluster_id = c.id GROUP BY c.id, c.name HAVING COUNT(*) >= 2 ORDER BY c.name ASC",
        ),
        # 8-14: Deployments & Services
        (
            "Return `[team, distinct_active_clusters]` counting distinct active clusters hosting active deployments for each team (`0` if none), ordered by `distinct_active_clusters DESC, team ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.team, COUNT(DISTINCT n.cluster_id) AS cc FROM services s LEFT JOIN active_deps d ON d.service_id = s.id LEFT JOIN nodes n ON n.id = d.node_id GROUP BY s.team ORDER BY cc DESC, s.team ASC",
        ),
        (
            "Return `[service_name, earliest_active_deploy_date]` (`strftime('%Y-%m-%d', MIN(deployed_epoch), 'unixepoch')`) for services with >=1 active deployment on active nodes, ordered by `earliest_active_deploy_date ASC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name, strftime('%Y-%m-%d', MIN(d.deployed_epoch), 'unixepoch') AS ed FROM services s JOIN active_deps d ON d.service_id = s.id GROUP BY s.id, s.name ORDER BY ed ASC, s.name ASC",
        ),
        (
            "Return `[hostname, team_count]` counting distinct owning `team`s of services actively deployed on each active node (`0` if none), ordered by `team_count DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT a.hostname, COUNT(DISTINCT s.team) AS tc FROM active_nodes a LEFT JOIN deployments d ON d.node_id = a.id AND d.active = 1 LEFT JOIN services s ON s.id = d.service_id GROUP BY a.id, a.hostname ORDER BY tc DESC, a.hostname ASC",
        ),
        (
            "Return `[service_name, ready_node_count]` counting distinct `ready` active nodes actively running each service for EVERY service (`0` if none), ordered by `ready_node_count DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name, COUNT(DISTINCT CASE WHEN n.status = 'ready' THEN n.id END) AS rc FROM services s LEFT JOIN active_deps d ON d.service_id = s.id LEFT JOIN nodes n ON n.id = d.node_id GROUP BY s.id, s.name ORDER BY rc DESC, s.name ASC",
        ),
        (
            "Return `[cluster_name, crit1_service_count]` counting distinct criticality-1 services actively deployed in each active cluster (`0` if none), ordered by `crit1_service_count DESC, cluster_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT c.name, COUNT(DISTINCT CASE WHEN s.criticality = 1 THEN s.id END) AS cc FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL LEFT JOIN active_deps d ON d.node_id = n.id LEFT JOIN services s ON s.id = d.service_id WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY cc DESC, c.name ASC",
        ),
        (
            "Return `[service_name, version, node_count]` for active deployments on active nodes grouped by `(service_name, version)`, ordered by `service_name ASC, node_count DESC, version ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name, d.version, COUNT(DISTINCT d.node_id) AS nc FROM active_deps d JOIN services s ON s.id = d.service_id GROUP BY s.id, s.name, d.version ORDER BY s.name ASC, nc DESC, d.version ASC",
        ),
        (
            "Return `[service_name]` of services actively deployed in MORE than one distinct region (multi-region active services), ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE} SELECT s.name FROM services s JOIN active_deps d ON d.service_id = s.id JOIN nodes n ON n.id = d.node_id JOIN clusters c ON c.id = n.cluster_id GROUP BY s.id, s.name HAVING COUNT(DISTINCT c.region) > 1 ORDER BY s.name ASC",
        ),
        # 15-21: Valid Incidents & MTTR
        (
            "Return `[severity, avg_mttr_min]` rounded to 1 decimal across valid resolved active-node incidents grouped by `severity`, ordered by `avg_mttr_min DESC, severity ASC`.",
            f"WITH {VALID_INC_CTE} SELECT severity, ROUND(AVG((resolved_epoch - opened_epoch)/60.0), 1) AS m FROM valid_inc WHERE resolved_epoch IS NOT NULL GROUP BY severity ORDER BY m DESC, severity ASC",
        ),
        (
            "Return `[cluster_name, sev1_count]` counting valid active-node `sev1` incidents for EVERY active cluster (`0` if none), ordered by `sev1_count DESC, cluster_name ASC`.",
            f"WITH {VALID_INC_CTE} SELECT c.name, SUM(CASE WHEN v.severity = 'sev1' THEN 1 ELSE 0 END) AS s1 FROM clusters c LEFT JOIN nodes n ON n.cluster_id = c.id AND n.decommissioned_at IS NULL LEFT JOIN valid_inc v ON v.node_id = n.id WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY s1 DESC, c.name ASC",
        ),
        (
            "Return `[hostname, unresolved_count]` counting valid unresolved (`resolved_epoch IS NULL`) incidents for EVERY active node (`0` if none), ordered by `unresolved_count DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {VALID_INC_CTE} SELECT a.hostname, SUM(CASE WHEN v.id IS NOT NULL AND v.resolved_epoch IS NULL THEN 1 ELSE 0 END) AS uc FROM active_nodes a LEFT JOIN valid_inc v ON v.node_id = a.id GROUP BY a.id, a.hostname ORDER BY uc DESC, a.hostname ASC",
        ),
        (
            "Return `[service_name, min_duration_min, max_duration_min]` for services with >=1 valid resolved active-node incident, ordered by `service_name ASC`.",
            f"WITH {VALID_INC_CTE} SELECT s.name, MIN(ROUND((v.resolved_epoch - v.opened_epoch)/60.0, 1)), MAX(ROUND((v.resolved_epoch - v.opened_epoch)/60.0, 1)) FROM valid_inc v JOIN services s ON s.id = v.service_id WHERE v.resolved_epoch IS NOT NULL GROUP BY s.id, s.name ORDER BY s.name ASC",
        ),
        (
            "Return `[team, total_downtime_min]` summing resolved valid active-node incident minutes (`ROUND(COALESCE(SUM(...), 0.0), 1)`) for EVERY team, ordered by `total_downtime_min DESC, team ASC`.",
            f"WITH {VALID_INC_CTE} SELECT s.team, ROUND(COALESCE(SUM(CASE WHEN v.resolved_epoch IS NOT NULL THEN (v.resolved_epoch - v.opened_epoch)/60.0 END), 0.0), 1) AS td FROM services s LEFT JOIN valid_inc v ON v.service_id = s.id GROUP BY s.team ORDER BY td DESC, s.team ASC",
        ),
        (
            "Return `[utc_date, sev1_count, other_valid_count]` grouping valid active-node incidents by UTC opened date, ordered by `utc_date ASC`.",
            f"WITH {VALID_INC_CTE} SELECT strftime('%Y-%m-%d', opened_epoch, 'unixepoch') AS d, SUM(CASE WHEN severity='sev1' THEN 1 ELSE 0 END), SUM(CASE WHEN severity!='sev1' THEN 1 ELSE 0 END) FROM valid_inc GROUP BY d ORDER BY d ASC",
        ),
        (
            "Return `[incident_id, service_name, duration_min]` for valid resolved active-node incidents that lasted strictly longer than `30.0` minutes, ordered by `duration_min DESC, incident_id ASC`.",
            f"WITH {VALID_INC_CTE} SELECT v.id, s.name, ROUND((v.resolved_epoch - v.opened_epoch)/60.0, 1) AS dur FROM valid_inc v JOIN services s ON s.id = v.service_id WHERE v.resolved_epoch IS NOT NULL AND ROUND((v.resolved_epoch - v.opened_epoch)/60.0, 1) > 30.0 ORDER BY dur DESC, v.id ASC",
        ),
        # 22-28: Production Metrics & Maintenance Exclusion
        (
            "Return `[cluster_name, avg_prod_cpu_pct, avg_prod_mem_pct]` rounded to 1 decimal over production metrics for active clusters with >=1 production metric row, ordered by `avg_prod_cpu_pct DESC, cluster_name ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT c.name, ROUND(AVG(p.cpu_pct), 1) AS ac, ROUND(AVG(p.mem_pct), 1) FROM prod_metrics p JOIN nodes n ON n.id = p.node_id JOIN clusters c ON c.id = n.cluster_id GROUP BY c.id, c.name ORDER BY ac DESC, c.name ASC",
        ),
        (
            "Return `[hostname, total_maint_hours]` summing maintenance window duration in hours rounded to 1 decimal for EVERY active node (`0.0` if none), ordered by `total_maint_hours DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT a.hostname, ROUND(COALESCE(SUM((w.end_epoch - w.start_epoch)/3600.0), 0.0), 1) AS mh FROM active_nodes a LEFT JOIN maint_windows w ON w.node_id = a.id GROUP BY a.id, a.hostname ORDER BY mh DESC, a.hostname ASC",
        ),
        (
            "Return `[tier, total_prod_reqs, err_rate_pct]` over production metrics for every active-cluster `tier` (`0` / `0.0` if none), ordered by `tier ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE} SELECT c.tier, COALESCE(SUM(p.req_count), 0), CASE WHEN COALESCE(SUM(p.req_count), 0)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END FROM clusters c LEFT JOIN active_nodes a ON a.cluster_id = c.id LEFT JOIN prod_metrics p ON p.node_id = a.id WHERE c.archived_at IS NULL GROUP BY c.tier ORDER BY c.tier ASC",
        ),
        (
            "Return `[hostname, max_prod_cpu_pct, max_prod_p95_ms]` for active nodes with >=1 production metric row whose `MAX(cpu_pct) >= 60.0`, ordered by `max_prod_p95_ms DESC, hostname ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT n.hostname, MAX(p.cpu_pct), MAX(p.p95_ms) AS mp FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.id, n.hostname HAVING MAX(p.cpu_pct) >= 60.0 ORDER BY mp DESC, n.hostname ASC",
        ),
        (
            "Return `[cluster_name, suppressed_reqs, suppressed_errs]` summing `req_count` and `err_count` from in-maintenance metric rows on active nodes for every active cluster (`0` if none), ordered by `suppressed_errs DESC, cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, mm AS (SELECT a.cluster_id, m.req_count, m.err_count FROM metrics_hourly m JOIN active_nodes a ON a.id = m.node_id WHERE EXISTS (SELECT 1 FROM maint_windows w WHERE w.node_id = m.node_id AND m.hour_epoch >= w.start_epoch AND m.hour_epoch < w.end_epoch)) SELECT c.name, COALESCE(SUM(mm.req_count), 0), COALESCE(SUM(mm.err_count), 0) AS se FROM clusters c LEFT JOIN mm ON mm.cluster_id = c.id WHERE c.archived_at IS NULL GROUP BY c.id, c.name ORDER BY se DESC, c.name ASC",
        ),
        (
            "Return `[utc_date, active_reporting_nodes, max_p95_ms]` over production metrics grouped by UTC date, ordered by `utc_date ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT strftime('%Y-%m-%d', hour_epoch, 'unixepoch') AS d, COUNT(DISTINCT node_id), MAX(p95_ms) FROM prod_metrics GROUP BY d ORDER BY d ASC",
        ),
        (
            "Return `[hostname, success_rate_pct]` where `success_rate_pct = CASE WHEN SUM(req_count)=0 THEN 100.0 ELSE ROUND((SUM(req_count)-SUM(err_count))*100.0/SUM(req_count), 2) END` over production metrics for active nodes with production metrics, ordered by `success_rate_pct ASC, hostname ASC`.",
            f"WITH {PROD_METRICS_CTE} SELECT n.hostname, CASE WHEN SUM(p.req_count)=0 THEN 100.0 ELSE ROUND((SUM(p.req_count)-SUM(p.err_count))*100.0/SUM(p.req_count), 2) END AS sr FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.id, n.hostname ORDER BY sr ASC, n.hostname ASC",
        ),
        # 29-35: Cross-Table SLA Breaches
        (
            "Return `[service_name, breach_rate_pct]` where `breach_rate_pct = CASE WHEN COUNT(p.id)=0 THEN 0.0 ELSE ROUND(SUM(CASE WHEN p.p95_ms > s.sla_ms THEN 1 ELSE 0 END)*100.0/COUNT(p.id), 1) END` over production metrics on actively deployed nodes for EVERY service, ordered by `breach_rate_pct DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, svc_node AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, CASE WHEN COUNT(p.id)=0 THEN 0.0 ELSE ROUND(SUM(CASE WHEN p.p95_ms > s.sla_ms THEN 1 ELSE 0 END)*100.0/COUNT(p.id), 1) END AS br FROM services s LEFT JOIN svc_node sn ON sn.service_id = s.id LEFT JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.id, s.name ORDER BY br DESC, s.name ASC",
        ),
        (
            "Return `[service_name, breaching_node_count]` counting distinct active nodes where that actively deployed service breached `sla_ms` in >=1 production hour, for EVERY service (`0` if none), ordered by `breaching_node_count DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, br AS (SELECT DISTINCT d.service_id, d.node_id FROM active_deps d JOIN services s ON s.id = d.service_id JOIN prod_metrics p ON p.node_id = d.node_id WHERE p.p95_ms > s.sla_ms) SELECT s.name, COUNT(br.node_id) AS bn FROM services s LEFT JOIN br ON br.service_id = s.id GROUP BY s.id, s.name ORDER BY bn DESC, s.name ASC",
        ),
        (
            "Return `[team, prod_req_count, err_rate_pct]` over production metrics on distinct active nodes running each team's active services (deduplicate `(team, node_id)` so a node running two services for the same team is counted once per team), for EVERY team (`0` / `0.0` if none), ordered by `err_rate_pct DESC, team ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, tn AS (SELECT DISTINCT s.team, d.node_id FROM services s JOIN active_deps d ON d.service_id = s.id) SELECT teams.team, COALESCE(SUM(p.req_count), 0), CASE WHEN COALESCE(SUM(p.req_count), 0)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END AS rate FROM (SELECT DISTINCT team FROM services) teams LEFT JOIN tn ON tn.team = teams.team LEFT JOIN prod_metrics p ON p.node_id = tn.node_id GROUP BY teams.team ORDER BY rate DESC, teams.team ASC",
        ),
        (
            "Return `[cluster_name, sla_breach_hours]` counting production `(service_id, node_id, hour_epoch)` SLA breaches across actively deployed services for EVERY active cluster (`0` if none), ordered by `sla_breach_hours DESC, cluster_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, sn AS (SELECT DISTINCT d.service_id, d.node_id, n.cluster_id FROM active_deps d JOIN nodes n ON n.id = d.node_id), br AS (SELECT sn.cluster_id, COUNT(*) AS cnt FROM sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id WHERE p.p95_ms > s.sla_ms GROUP BY sn.cluster_id) SELECT c.name, COALESCE(br.cnt, 0) AS bh FROM clusters c LEFT JOIN br ON br.cluster_id = c.id WHERE c.archived_at IS NULL ORDER BY bh DESC, c.name ASC",
        ),
        (
            "Return `[service_name, max_p95_pct_of_sla]` where `max_p95_pct_of_sla = ROUND(MAX(p95_ms) * 100.0 / sla_ms, 1)` over production metrics on actively deployed nodes (only services with production metrics), ordered by `max_p95_pct_of_sla DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, sn AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, ROUND(MAX(p.p95_ms)*100.0/s.sla_ms, 1) AS pct FROM sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.id, s.name, s.sla_ms ORDER BY pct DESC, s.name ASC",
        ),
        (
            "Return `[hostname, service_name, breach_hours]` for actively deployed `(node, service)` pairs with >=1 production SLA breach, ordered by `breach_hours DESC, hostname ASC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, sn AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT n.hostname, s.name, COUNT(*) AS bh FROM sn JOIN nodes n ON n.id = sn.node_id JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id WHERE p.p95_ms > s.sla_ms GROUP BY n.id, n.hostname, s.id, s.name ORDER BY bh DESC, n.hostname ASC, s.name ASC",
        ),
        (
            "Return `[criticality, breach_hours]` counting production SLA breaches across actively deployed `(service, node)` pairs for every `criticality` present in `services` (`0` if none), ordered by `criticality ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, sn AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.criticality, SUM(CASE WHEN p.p95_ms > s.sla_ms THEN 1 ELSE 0 END) FROM services s LEFT JOIN sn ON sn.service_id = s.id LEFT JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY s.criticality ORDER BY s.criticality ASC",
        ),
        # 36-43: Multi-Signal Health & Window Analytics
        (
            "Return `[service_name, health_status]` for every service where `health_status` is `'critical'` if it has >=1 unresolved valid active-node `sev1` incident, `'degraded'` if not critical and has >=1 production SLA breach or >=1 valid active-node incident, `'unallocated'` if it has 0 active deployments on active nodes and no incidents, else `'healthy'`, ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {VALID_INC_CTE}, {PROD_METRICS_CTE}, sn AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, CASE WHEN EXISTS (SELECT 1 FROM valid_inc v WHERE v.service_id = s.id AND v.severity='sev1' AND v.resolved_epoch IS NULL) THEN 'critical' WHEN EXISTS (SELECT 1 FROM valid_inc v WHERE v.service_id = s.id) OR EXISTS (SELECT 1 FROM sn JOIN prod_metrics p ON p.node_id = sn.node_id WHERE sn.service_id = s.id AND p.p95_ms > s.sla_ms) THEN 'degraded' WHEN NOT EXISTS (SELECT 1 FROM sn WHERE sn.service_id = s.id) THEN 'unallocated' ELSE 'healthy' END FROM services s ORDER BY s.name ASC",
        ),
        (
            "Return `[cluster_name, rank_by_reqs, total_prod_reqs]` dense-ranking EVERY active cluster by total production requests (`0` if none), ordered by `rank_by_reqs ASC, cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE}, per AS (SELECT c.name, COALESCE(SUM(p.req_count), 0) AS tr FROM clusters c LEFT JOIN active_nodes a ON a.cluster_id = c.id LEFT JOIN prod_metrics p ON p.node_id = a.id WHERE c.archived_at IS NULL GROUP BY c.id, c.name) SELECT name, DENSE_RANK() OVER (ORDER BY tr DESC) AS rk, tr FROM per ORDER BY rk ASC, name ASC",
        ),
        (
            "Return `[region, hostname, avg_cpu_pct]` showing the single highest average production CPU active node in each region with production metrics (tie-break smallest `hostname`), ordered by `region ASC`.",
            f"WITH {PROD_METRICS_CTE}, per AS (SELECT c.region, n.hostname, ROUND(AVG(p.cpu_pct), 1) AS ac FROM prod_metrics p JOIN nodes n ON n.id = p.node_id JOIN clusters c ON c.id = n.cluster_id GROUP BY c.region, n.id, n.hostname), r AS (SELECT region, hostname, ac, ROW_NUMBER() OVER (PARTITION BY region ORDER BY ac DESC, hostname ASC) AS rn FROM per) SELECT region, hostname, ac FROM r WHERE rn = 1 ORDER BY region ASC",
        ),
        (
            "Return `[service_name, prod_err_rate_pct, valid_incidents]` for services that have BOTH `prod_err_rate_pct >= 1.0` AND `valid_incidents >= 1` (active nodes, non-maintenance metrics), ordered by `prod_err_rate_pct DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, {VALID_INC_CTE}, sn AS (SELECT DISTINCT service_id, node_id FROM active_deps), er AS (SELECT sn.service_id, CASE WHEN SUM(p.req_count)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END AS rate FROM sn JOIN prod_metrics p ON p.node_id = sn.node_id GROUP BY sn.service_id), ic AS (SELECT service_id, COUNT(*) AS cnt FROM valid_inc GROUP BY service_id) SELECT s.name, er.rate, ic.cnt FROM services s JOIN er ON er.service_id = s.id JOIN ic ON ic.service_id = s.id WHERE er.rate >= 1.0 AND ic.cnt >= 1 ORDER BY er.rate DESC, s.name ASC",
        ),
        (
            "Return `[hostname, cpu_rank_in_cluster, avg_prod_cpu]` ranking active nodes with production metrics inside each active cluster by `avg_prod_cpu DESC, hostname ASC` using `ROW_NUMBER()`, ordered by `hostname ASC`.",
            f"WITH {PROD_METRICS_CTE}, per AS (SELECT n.cluster_id, n.hostname, ROUND(AVG(p.cpu_pct), 1) AS ac FROM prod_metrics p JOIN nodes n ON n.id = p.node_id GROUP BY n.cluster_id, n.id, n.hostname) SELECT hostname, ROW_NUMBER() OVER (PARTITION BY cluster_id ORDER BY ac DESC, hostname ASC), ac FROM per ORDER BY hostname ASC",
        ),
        (
            "Return `[team, avg_sla_ms, breach_hours]` for every team (`avg_sla_ms` rounded to 1 decimal across all owned services; `breach_hours` over production metrics on actively deployed nodes, `0` if none), ordered by `team ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, sn AS (SELECT DISTINCT service_id, node_id FROM active_deps), br AS (SELECT sn.service_id, COUNT(*) AS cnt FROM sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id WHERE p.p95_ms > s.sla_ms GROUP BY sn.service_id) SELECT s.team, ROUND(AVG(s.sla_ms), 1), COALESCE(SUM(br.cnt), 0) FROM services s LEFT JOIN br ON br.service_id = s.id GROUP BY s.team ORDER BY s.team ASC",
        ),
        (
            "Return `[hostname, hour_epoch, err_rate_pct]` for production metric rows where that single hour's error rate (`ROUND(err_count*100.0/req_count, 2)`) exceeds the node's own overall production error rate (ignore rows with `req_count = 0`), ordered by `err_rate_pct DESC, hostname ASC, hour_epoch ASC`.",
            f"WITH {PROD_METRICS_CTE}, ov AS (SELECT node_id, ROUND(SUM(err_count)*100.0/SUM(req_count), 2) AS r FROM prod_metrics GROUP BY node_id HAVING SUM(req_count) > 0) SELECT n.hostname, p.hour_epoch, ROUND(p.err_count*100.0/p.req_count, 2) AS hr FROM prod_metrics p JOIN ov ON ov.node_id = p.node_id JOIN nodes n ON n.id = p.node_id WHERE p.req_count > 0 AND ROUND(p.err_count*100.0/p.req_count, 2) > ov.r ORDER BY hr DESC, n.hostname ASC, p.hour_epoch ASC",
        ),
        (
            "Return `[cluster_name, active_services, total_vram_gb, vram_per_service]` for active clusters with >=1 actively deployed service where `vram_per_service = ROUND(total_active_cluster_vram * 1.0 / active_services, 1)`, ordered by `vram_per_service DESC, cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {ACTIVE_DEPS_CTE}, vc AS (SELECT cluster_id, SUM(vram_gb) AS tv FROM active_nodes GROUP BY cluster_id), sc AS (SELECT a.cluster_id, COUNT(DISTINCT d.service_id) AS ns FROM active_deps d JOIN active_nodes a ON a.id = d.node_id GROUP BY a.cluster_id) SELECT c.name, sc.ns, vc.tv, ROUND(vc.tv * 1.0 / sc.ns, 1) AS vps FROM clusters c JOIN sc ON sc.cluster_id = c.id JOIN vc ON vc.cluster_id = c.id WHERE c.archived_at IS NULL ORDER BY vps DESC, c.name ASC",
        ),
        # 44-50: Complex Audits & Edge-Case Invariants
        (
            "Return `[service_name]` of services that had >=1 valid active-node incident opened OUTSIDE maintenance AND ZERO production SLA breaches, ordered by `service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {VALID_INC_CTE}, {PROD_METRICS_CTE}, sn AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name FROM services s WHERE EXISTS (SELECT 1 FROM valid_inc v WHERE v.service_id = s.id AND NOT EXISTS (SELECT 1 FROM maint_windows w WHERE w.node_id = v.node_id AND v.opened_epoch >= w.start_epoch AND v.opened_epoch < w.end_epoch)) AND NOT EXISTS (SELECT 1 FROM sn JOIN prod_metrics p ON p.node_id = sn.node_id WHERE sn.service_id = s.id AND p.p95_ms > s.sla_ms) ORDER BY s.name ASC",
        ),
        (
            "Return `[hostname, prod_req_count, valid_incidents]` for active nodes that have >=1 active deployment AND production `req_count` sum `>= 500`, ordered by `prod_req_count DESC, hostname ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE}, {VALID_INC_CTE}, rq AS (SELECT node_id, SUM(req_count) AS tr FROM prod_metrics GROUP BY node_id), ic AS (SELECT node_id, COUNT(*) AS cnt FROM valid_inc GROUP BY node_id) SELECT a.hostname, rq.tr, COALESCE(ic.cnt, 0) FROM active_nodes a JOIN rq ON rq.node_id = a.id LEFT JOIN ic ON ic.node_id = a.id WHERE rq.tr >= 500 AND EXISTS (SELECT 1 FROM deployments d WHERE d.node_id = a.id AND d.active = 1) ORDER BY rq.tr DESC, a.hostname ASC",
        ),
        (
            "Return `[cluster_name, active_vram_pct_of_fleet]` for EVERY active cluster (`0.0` if 0 active nodes), where percentage is `ROUND(cluster_vram * 100.0 / total_active_fleet_vram, 1)`, ordered by `active_vram_pct_of_fleet DESC, cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, tot AS (SELECT SUM(vram_gb) AS s FROM active_nodes), per AS (SELECT c.name, COALESCE(SUM(a.vram_gb), 0) AS cv FROM clusters c LEFT JOIN active_nodes a ON a.cluster_id = c.id WHERE c.archived_at IS NULL GROUP BY c.id, c.name) SELECT per.name, CASE WHEN tot.s = 0 THEN 0.0 ELSE ROUND(per.cv * 100.0 / tot.s, 1) END AS pct FROM per CROSS JOIN tot ORDER BY pct DESC, per.name ASC",
        ),
        (
            "Return `[service_name, total_valid_incidents, cancelled_incidents]` counting valid vs cancelled incidents on ACTIVE nodes for EVERY service (`0` if none), ordered by `service_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE} SELECT s.name, SUM(CASE WHEN i.id IS NOT NULL AND a.id IS NOT NULL AND i.cancelled = 0 THEN 1 ELSE 0 END), SUM(CASE WHEN i.id IS NOT NULL AND a.id IS NOT NULL AND i.cancelled = 1 THEN 1 ELSE 0 END) FROM services s LEFT JOIN incidents i ON i.service_id = s.id LEFT JOIN active_nodes a ON a.id = i.node_id GROUP BY s.id, s.name ORDER BY s.name ASC",
        ),
        (
            "Return `[gpu_model, avg_prod_p95_ms, valid_incidents]` for every active `gpu_model` that has >=1 production metric row (`avg_prod_p95_ms` rounded to 1 decimal; `valid_incidents` = `0` if none), ordered by `avg_prod_p95_ms DESC, gpu_model ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {PROD_METRICS_CTE}, {VALID_INC_CTE}, pm AS (SELECT a.gpu_model, ROUND(AVG(p.p95_ms), 1) AS ap FROM prod_metrics p JOIN active_nodes a ON a.id = p.node_id GROUP BY a.gpu_model), ic AS (SELECT a.gpu_model, COUNT(*) AS cnt FROM valid_inc v JOIN active_nodes a ON a.id = v.node_id GROUP BY a.gpu_model) SELECT pm.gpu_model, pm.ap, COALESCE(ic.cnt, 0) FROM pm LEFT JOIN ic ON ic.gpu_model = pm.gpu_model ORDER BY pm.ap DESC, pm.gpu_model ASC",
        ),
        (
            "Return `[service_name, prod_breach_err_rate_pct]` computing the weighted error rate ONLY across production metric hours that breached `sla_ms` for services with >=1 breaching hour (`0.0` if `SUM(req_count)=0`), ordered by `prod_breach_err_rate_pct DESC, service_name ASC`.",
            f"WITH {ACTIVE_DEPS_CTE}, {PROD_METRICS_CTE}, sn AS (SELECT DISTINCT service_id, node_id FROM active_deps) SELECT s.name, CASE WHEN SUM(p.req_count)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END AS rate FROM sn JOIN services s ON s.id = sn.service_id JOIN prod_metrics p ON p.node_id = sn.node_id WHERE p.p95_ms > s.sla_ms GROUP BY s.id, s.name ORDER BY rate DESC, s.name ASC",
        ),
        (
            "Return `[cluster_name, active_nodes, active_services, unresolved_incidents, err_rate_pct]` as a fleet executive scorecard for EVERY active cluster (`0` / `0.0` if none), ordered by `cluster_name ASC`.",
            f"WITH {ACTIVE_NODES_CTE}, {ACTIVE_DEPS_CTE}, {VALID_INC_CTE}, {PROD_METRICS_CTE}, nc AS (SELECT cluster_id, COUNT(*) AS n FROM active_nodes GROUP BY cluster_id), sc AS (SELECT a.cluster_id, COUNT(DISTINCT d.service_id) AS n FROM active_deps d JOIN active_nodes a ON a.id = d.node_id GROUP BY a.cluster_id), uc AS (SELECT a.cluster_id, COUNT(*) AS n FROM valid_inc v JOIN active_nodes a ON a.id = v.node_id WHERE v.resolved_epoch IS NULL GROUP BY a.cluster_id), er AS (SELECT a.cluster_id, CASE WHEN SUM(p.req_count)=0 THEN 0.0 ELSE ROUND(SUM(p.err_count)*100.0/SUM(p.req_count), 2) END AS r FROM prod_metrics p JOIN active_nodes a ON a.id = p.node_id GROUP BY a.cluster_id) SELECT c.name, COALESCE(nc.n, 0), COALESCE(sc.n, 0), COALESCE(uc.n, 0), COALESCE(er.r, 0.0) FROM clusters c LEFT JOIN nc ON nc.cluster_id = c.id LEFT JOIN sc ON sc.cluster_id = c.id LEFT JOIN uc ON uc.cluster_id = c.id LEFT JOIN er ON er.cluster_id = c.id WHERE c.archived_at IS NULL ORDER BY c.name ASC",
        ),
    ]
    assert len(specs) == 50, f"expected 50 eval specs, got {len(specs)}"
    return [
        _make_fleet_sql(f"eval-fsql-{i:02d}", "eval", q, sql)
        for i, (q, sql) in enumerate(specs, start=1)
    ]


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    v3_path = repo_root / "prompts" / "jq_exec_tasks.jsonl"
    out_path = repo_root / "prompts" / "fleet_sql_tasks.jsonl"

    replay: list[dict[str, Any]] = []
    control: list[dict[str, Any]] = []
    for raw in v3_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        t = json.loads(raw)
        if t["split"] == "train_replay":
            replay.append(t)
        elif t["split"] == "control":
            control.append(t)
    assert len(replay) == 25, f"expected 25 replay tasks, got {len(replay)}"
    assert len(control) == 10, f"expected 10 control tasks, got {len(control)}"

    train_sql = _build_train_tasks()
    eval_sql = _build_eval_tasks()
    all_tasks = [*train_sql, *replay, *eval_sql, *control]

    seen_prompts: dict[str, str] = {}
    for task in all_tasks:
        norm = _normalize_prompt(task["prompt"])
        if norm in seen_prompts:
            raise AssertionError(f"Duplicate prompt between {seen_prompts[norm]} and {task['id']}")
        seen_prompts[norm] = task["id"]

    sql_count = 0
    replay_ref_count = 0
    non_empty_all_3 = 0
    for task in all_tasks:
        if task.get("task_type") == "exec":
            sql_count += 1
            if (
                task["public_cases"][0]["expected"]
                and task["hidden_cases"][0]["expected"]
                and task["hidden_cases"][1]["expected"]
            ):
                non_empty_all_3 += 1
        elif task["split"] == "train_replay" and "reference_answer" in task:
            replay_ref_count += 1

    payload = "".join(json.dumps(task, separators=(",", ":")) + "\n" for task in all_tasks)
    verified = _write_and_verify_suite(out_path, payload)

    print(
        json.dumps(
            {
                "output": str(out_path),
                "total_tasks": len(all_tasks),
                "train_sql": len(train_sql),
                "train_replay": len(replay),
                "eval_sql": len(eval_sql),
                "control": len(control),
                "verification": "passed" if verified else "skipped (mesh-distill not in PATH)",
                "generated_sql_references": sql_count,
                "generated_replay_references": replay_ref_count,
                "verified_sql_references": sql_count if verified else 0,
                "verified_replay_references": replay_ref_count if verified else 0,
                "non_empty_on_all_3_fixtures": non_empty_all_3,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
