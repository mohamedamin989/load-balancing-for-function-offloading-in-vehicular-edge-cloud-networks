# -*- coding: utf-8 -*-
"""simulation_per_tick.py – Synthetic workload generator with *per‑tick* fair‑share
execution model for vehicular‑edge load‑balancing studies.

Changes compared with the single‑shot version (2025‑05‑28):

1.  **Per‑tick sharing** – Every DT seconds the model recomputes how much CPU
    each runnable task receives, based on fair‑share weights S:M:H = 4:2:1 and
    the current run‑queue length.  This replaces the former one‑shot latency
    estimate.
2.  **DVFS + oversubscription** remain exactly the same via `effective_mips()`.
3.  **Latency ground truth** – `exec_time_s` is now the *measured* wall‑clock
    time from admission to completion, so it is always accurate.
4.  **Row emission** – A dataset row is created at *admission* (to capture the
    predictive features) but written to CSV only after the task finishes, when
    the true latency is known.

The set of feature columns is unchanged, so any downstream preprocessing & NN
should continue to work.
"""

from __future__ import annotations
import math, random, csv, time
from typing import Dict, List
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# 1.  Workload & simulator parameters
# ─────────────────────────────────────────────────────────────────────────────
Q_FACTOR   = 0.05      # seconds per task already in execution queue (unused now)
MU_FACTOR  = 1.0       # seconds per 1.0 (i.e. 100 %) memory‑util pct (unused)
DT         = 0.05      # simulation tick [s]
TOTAL_ROWS = 20_000

ARRIVAL_LAMBDA = 2.0   # mean *batches* per simulated second
BATCH_MEAN     = 2.0   # mean tasks in each Poisson batch

# Server hardware (cores × per‑core MIPS, RAM GB)
SERVERS=[
    {'id':0,'cores':4,'base_mips':300,'mem':8},
    {'id':1,'cores':6,'base_mips':250,'mem':16},
    {'id':2,'cores':4,'base_mips':250,'mem':4},
    {'id':3,'cores':8,'base_mips':160,'mem':12},
    {'id':4,'cores':4,'base_mips':275,'mem':8},
]

# Task classes (Small / Medium / Heavy)
CLASSES = {
    "S": {"cpu": (20, 120),     "mem": (0.05, 0.20)},
    "M": {"cpu": (200, 1200),   "mem": (0.20, 0.80)},
    "H": {"cpu": (1200, 6000),  "mem": (0.80, 2.50)},
}

# Fair‑share weights – heavier weight ⇒ larger CPU slice
WEIGHTS = {"S": 2, "M": 2, "H": 1}

# ─────────────────────────────────────────────────────────────────────────────
# 2.  Helper: effective MIPS of a server given runnable task count k
# ─────────────────────────────────────────────────────────────────────────────

def effective_mips(cores: int, base: int, k: int) -> float:
    """Return aggregate throughput in MIPS after oversub, DVFS, ctx, jitter."""
    oversub = max(1, math.ceil(k / cores))
    util    = min(1.0, k / cores)

    # DVFS scaling
    if util < 0.5:
        dvfs = 1.10
    elif util < 0.9:
        dvfs = 1.00
    else:
        dvfs = 0.90

    # Context‑switch & cache penalty (capped at 20 %)
    ctx_penalty = min(0.20, 0.03 + 0.02 * (oversub - 1))

    jitter = np.random.lognormal(mean=0.0, sigma=0.05)

    agg_mips = cores * base * dvfs / oversub * (1.0 - ctx_penalty) * jitter
    return agg_mips

# ─────────────────────────────────────────────────────────────────────────────
# 3.  Utilisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def cpu_util_pct(cores: int, k_runnable: int) -> float:
    util = min(k_runnable, cores) / cores
    util += np.random.normal(0, 0.02)   # ±2 % jitter
    util = np.clip(util, 0.0, 1.0)
    return 100.0 * util


def mem_util_pct(mem_used_gb: float, total_gb: float) -> float:
    util = mem_used_gb / total_gb
    util += np.random.normal(0, 0.02)
    util = np.clip(util, 0.0, 1.0)
    return 100.0 * util

# ─────────────────────────────────────────────────────────────────────────────
# 4.  Task + server state structures
# ─────────────────────────────────────────────────────────────────────────────

queues: Dict[int, List[dict]] = {srv["id"]: [] for srv in SERVERS}
mem_used: Dict[int, float]   = {srv["id"]: 0.0 for srv in SERVERS}
waiting: List[dict] = []   # global FIFO for tasks that didn’t fit in RAM

rows: List[dict] = []      # completed dataset rows

# ─────────────────────────────────────────────────────────────────────────────
# 5.  Task generator
# ─────────────────────────────────────────────────────────────────────────────

def sample_task() -> dict:
    cls = random.choices(["S", "M", "H"], weights=[0.5, 0.35, 0.15])[0]
    cpu = random.uniform(*CLASSES[cls]["cpu"])      # MI
    mem = random.uniform(*CLASSES[cls]["mem"])      # GB
    return {"class": cls, "cpu": cpu, "mem": mem}

# ─────────────────────────────────────────────────────────────────────────────
# 6.  Admission helper (RAM‑aware)
# ─────────────────────────────────────────────────────────────────────────────

def try_admit(task: dict, srv: dict, now: float) -> None:
    """Admit task to *srv* if RAM is sufficient.  Captures feature row at admission."""
    sid = srv["id"]
    if mem_used[sid] + task["mem"] > srv["mem"]:
        return  # not enough memory

    k_before  = len(queues[sid])            # queue length before admit
    mem_pct   = mem_util_pct(mem_used[sid], srv["mem"])
    cpu_pct   = cpu_util_pct(srv["cores"], k_before)  # BEFORE admit

    # Capture ML features now; exec_time filled on completion
    row = {
        "task_class": task["class"],
        "server_queue_len": k_before,
        "server_mem_before_pct": mem_pct,
        "server_cpu_before_pct": cpu_pct,
        "server_cpu_mips": srv["cores"] * srv["base_mips"],
        "server_cores": srv["cores"],
        "server_base_mips": srv["base_mips"],
        "exec_time_s": None,            # placeholder
    }

    # Runtime bookkeeping
    task.update({
        "work_left": task["cpu"],
        "server": sid,
        "admit_time": now,
        "row": row,
    })

    queues[sid].append(task)
    mem_used[sid] += task["mem"]

# ─────────────────────────────────────────────────────────────────────────────
# 7.  Per‑tick ageing + completion handling
# ─────────────────────────────────────────────────────────────────────────────

def age_tasks(now: float):
    """Advance all runnable tasks by DT seconds using weighted fair‑share."""
    for srv in SERVERS:
        sid   = srv["id"]
        q_now = queues[sid]
        k_now = len(q_now)
        if k_now == 0:
            continue

        eff = effective_mips(srv["cores"], srv["base_mips"], k_now)  # aggregate MIPS
        tot_w = sum(WEIGHTS[t["class"]] for t in q_now)
        for task in q_now.copy():
            share_mi = eff * WEIGHTS[task["class"]] / tot_w * DT
            task["work_left"] -= share_mi
            if task["work_left"] <= 0:
                q_now.remove(task)
                mem_used[sid] -= task["mem"]
                task["row"]["exec_time_s"] = now + DT - task["admit_time"]
                rows.append(task["row"])

# ─────────────────────────────────────────────────────────────────────────────
# 8.  Simulation loop
# ─────────────────────────────────────────────────────────────────────────────

def run_sim(n_rows: int = TOTAL_ROWS, filename: str = "nn_dataset_per_tick.csv"):
    t = 0.0
    while len(rows) < n_rows:
        # 8.1  Age active tasks
        age_tasks(t)

        # 8.2  Drain waiting (FIFO)
        for task in waiting[:]:
            srv = random.choice(SERVERS)
            try_admit(task, srv, t)
            if task.get("server") is not None:
                waiting.remove(task)
            else:
                break  # head task still too big
            if len(rows) >= n_rows:
                break
        if len(rows) >= n_rows:
            continue

        # 8.3  New arrival batch (Poisson process)
        arrival_prob = 1.0 - math.exp(-ARRIVAL_LAMBDA * DT)
        if random.random() < arrival_prob:
            batch_size = max(1, np.random.poisson(BATCH_MEAN))
            for _ in range(batch_size):
                task = sample_task()
                srv  = random.choice(SERVERS)
                try_admit(task, srv, t)
                if task.get("server") is None:
                    waiting.append(task)
                if len(rows) >= n_rows:
                    break
        t += DT

    # 8.4  Write CSV
    with open(filename, "w", newline="") as f:
        fieldnames = list(rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows[:n_rows])
    print(f"Generated {n_rows} rows → {filename}")

if __name__ == "__main__":
    start = time.time()
    run_sim()
    print(f"Done in {time.time()-start:.1f}s")
