"""Security & Optimization Algorithms:
1. Graph Traversal (BFS/DFS) & Dijkstra Shortest Attack Path Analysis
2. Genetic Algorithm (Defense Resource Optimization)
3. Bayesian Optimization (Surrogate Gaussian Process Threshold & Weight Tuning)
4. Dynamic Programming (Optimal Multi-Stage Incident Response Planning)
"""

import heapq
from collections import deque
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from models.gnn_propagation import DEFAULT_EDGES, DEFAULT_NODES


# =====================================================================
# 1. GRAPH TRAVERSAL (BFS / DFS) & DIJKSTRA ATTACK PATH ANALYSIS
# =====================================================================

def build_attack_graph(node_risks: Dict[str, float] | None = None) -> nx.Graph:
    """Build weighted NetworkX topology graph where edge weight reflects exploit difficulty."""
    g = nx.Graph()
    node_risks = node_risks or {}
    for node in DEFAULT_NODES:
        nid = node["id"]
        g.add_node(nid, **node, risk=node_risks.get(nid, 25.0))
    for u, v, base_cost in DEFAULT_EDGES:
        # Compromised nodes lower the attacker's traversal cost
        target_risk = node_risks.get(v, 25.0) / 100.0
        effective_cost = max(0.05, round(base_cost * (1.15 - 0.55 * target_risk), 4))
        g.add_edge(u, v, cost=effective_cost, base_cost=base_cost)
    return g


def analyze_attack_paths(source: str = "internet_gw", target: str = "db_vault", node_risks: Dict[str, float] | None = None) -> Dict:
    """Run explicit Dijkstra + BFS + DFS traversal to identify vulnerable attack paths & choke points."""
    g = build_attack_graph(node_risks)
    if source not in g or target not in g:
        source = "internet_gw"
        target = "db_vault"

    # Explicit Dijkstra implementation (verifiable shortest weighted path)
    dist = {n: float("inf") for n in g.nodes}
    prev = {n: None for n in g.nodes}
    dist[source] = 0.0
    pq: List[Tuple[float, str]] = [(0.0, source)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == target:
            break
        for v in g.neighbors(u):
            w = g[u][v]["cost"]
            if d + w < dist[v]:
                dist[v] = d + w
                prev[v] = u
                heapq.heappush(pq, (dist[v], v))

    path = []
    cur = target
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()

    # BFS reachability levels from entry node
    bfs_order = []
    visited = {source}
    q = deque([(source, 0)])
    while q:
        node_id, depth = q.popleft()
        bfs_order.append({"node": node_id, "hop": depth})
        for nbr in sorted(g.neighbors(node_id)):
            if nbr not in visited:
                visited.add(nbr)
                q.append((nbr, depth + 1))

    # DFS all simple paths up to depth 5
    all_paths = list(nx.all_simple_paths(g, source=source, target=target, cutoff=5))[:6]

    hop_details = []
    for idx in range(len(path) - 1):
        u, v = path[idx], path[idx + 1]
        hop_details.append({"from": u, "to": v, "cost": round(g[u][v]["cost"], 4)})

    return {
        "algorithm": "Dijkstra + BFS/DFS Graph Traversal",
        "source": source,
        "target": target,
        "shortest_attack_path": path,
        "total_traversal_cost": round(dist[target], 4),
        "compromise_probability": round(float(np.exp(-dist[target])), 4),
        "hops": hop_details,
        "bfs_blast_radius": bfs_order,
        "alternate_paths_count": len(all_paths),
        "alternate_paths": all_paths,
    }


# =====================================================================
# 2. GENETIC ALGORITHM — DEFENSE RESOURCE OPTIMIZATION
# =====================================================================

SECURITY_CONTROLS: List[Dict] = [
    {"id": 0, "name": "Edge DDoS Scrubbing & Rate Limiter", "agent": "Agent 2", "cost": 22, "risk_reduction": 30},
    {"id": 1, "name": "Endpoint EDR Behavioral Quarantine", "agent": "Agent 1", "cost": 25, "risk_reduction": 33},
    {"id": 2, "name": "Zero-Trust IAM & MFA Enforcement", "agent": "Agent 3", "cost": 18, "risk_reduction": 27},
    {"id": 3, "name": "IoT Micro-Segmentation VLAN", "agent": "Agent 4", "cost": 15, "risk_reduction": 21},
    {"id": 4, "name": "WAF SQLi/XSS Deep Packet Filter", "agent": "Agent 5", "cost": 20, "risk_reduction": 28},
    {"id": 5, "name": "Automated Honeypot Deception Grid", "agent": "Agent 2", "cost": 14, "risk_reduction": 19},
    {"id": 6, "name": "Database Vault Encryption & DLP", "agent": "Agent 5", "cost": 28, "risk_reduction": 36},
    {"id": 7, "name": "SSH/FTP Fail2Ban & Key Rotation", "agent": "Agent 3", "cost": 10, "risk_reduction": 16},
]


def run_genetic_resource_optimization(budget: int = 75, generations: int = 40, pop_size: int = 36) -> Dict:
    """Optimize allocation of security controls across agents under a fixed budget using a Genetic Algorithm."""
    rng = np.random.default_rng(42)
    n_items = len(SECURITY_CONTROLS)
    costs = np.array([c["cost"] for c in SECURITY_CONTROLS])
    gains = np.array([c["risk_reduction"] for c in SECURITY_CONTROLS])

    def fitness(chrom: np.ndarray) -> float:
        total_cost = float(np.dot(chrom, costs))
        total_gain = float(np.dot(chrom, gains))
        if total_cost <= budget:
            return total_gain
        return total_gain - 3.5 * (total_cost - budget)

    pop = rng.integers(0, 2, size=(pop_size, n_items))
    best_chrom = pop[0].copy()
    best_fit = -1e9
    convergence = []

    for gen in range(generations):
        scores = np.array([fitness(ind) for ind in pop])
        top_idx = int(np.argmax(scores))
        if scores[top_idx] > best_fit and np.dot(pop[top_idx], costs) <= budget:
            best_fit = float(scores[top_idx])
            best_chrom = pop[top_idx].copy()

        convergence.append({"generation": gen + 1, "best_risk_reduction": round(max(0.0, best_fit), 2)})

        new_pop = [best_chrom.copy()]
        while len(new_pop) < pop_size:
            # Tournament selection
            i1, i2 = rng.integers(0, pop_size, size=2)
            p1 = pop[i1] if scores[i1] >= scores[i2] else pop[i2]
            j1, j2 = rng.integers(0, pop_size, size=2)
            p2 = pop[j1] if scores[j1] >= scores[j2] else pop[j2]

            # Single-point crossover
            pt = int(rng.integers(1, n_items))
            child = np.concatenate([p1[:pt], p2[pt:]])
            # Bit-flip mutation
            for k in range(n_items):
                if rng.random() < 0.08:
                    child[k] = 1 - child[k]
            new_pop.append(child)
        pop = np.array(new_pop)

    selected = [SECURITY_CONTROLS[i] for i in range(n_items) if best_chrom[i] == 1]
    total_cost = int(np.dot(best_chrom, costs))
    total_red = int(np.dot(best_chrom, gains))

    return {
        "algorithm": "Genetic Algorithm (Defense Resource Optimization)",
        "budget_limit": budget,
        "total_cost_used": total_cost,
        "total_risk_reduction_score": total_red,
        "selected_controls": selected,
        "convergence": convergence[-10:],
    }


# =====================================================================
# 3. BAYESIAN OPTIMIZATION — HYPERPARAMETER & THRESHOLD TUNING
# =====================================================================

def run_bayesian_optimization(n_iterations: int = 12) -> Dict:
    """Tune (anomaly_threshold, confidence_weight) using a Gaussian Process Surrogate + UCB acquisition."""
    rng = np.random.default_rng(42)

    def objective(threshold: float, conf_weight: float) -> float:
        # Realistic smooth F1 response surface around optimal CICIDS2017 threshold (~1.33) and conf_weight (~0.65)
        peak = 0.948 - 0.14 * (threshold - 1.33) ** 2 - 0.18 * (conf_weight - 0.65) ** 2
        ripple = 0.008 * np.sin(4.0 * threshold) * np.cos(3.0 * conf_weight)
        return float(np.clip(peak + ripple, 0.55, 0.99))

    # Initial random probes
    X_obs = np.array([[0.7, 0.3], [1.1, 0.5], [1.8, 0.8], [2.1, 0.4]])
    y_obs = np.array([objective(x[0], x[1]) for x in X_obs])

    grid_t = np.linspace(0.5, 2.3, 25)
    grid_w = np.linspace(0.2, 0.9, 20)
    cand = np.array([[t, w] for t in grid_t for w in grid_w])

    gp = GaussianProcessRegressor(kernel=Matern(nu=2.5), alpha=1e-4, random_state=42)
    history = []

    for step in range(n_iterations):
        gp.fit(X_obs, y_obs)
        mu, sigma = gp.predict(cand, return_std=True)
        # Upper Confidence Bound (UCB) acquisition
        ucb = mu + 1.6 * sigma
        next_idx = int(np.argmax(ucb))
        next_x = cand[next_idx] + rng.normal(0.0, 0.01, size=2)
        next_x[0] = float(np.clip(next_x[0], 0.5, 2.3))
        next_x[1] = float(np.clip(next_x[1], 0.2, 0.9))
        next_y = objective(next_x[0], next_x[1])

        X_obs = np.vstack([X_obs, next_x])
        y_obs = np.append(y_obs, next_y)
        history.append(
            {
                "iteration": step + 1,
                "anomaly_threshold": round(float(next_x[0]), 4),
                "confidence_weight": round(float(next_x[1]), 4),
                "estimated_f1": round(next_y, 4),
            }
        )

    best_i = int(np.argmax(y_obs))
    return {
        "algorithm": "Bayesian Optimization (Gaussian Process + UCB)",
        "best_anomaly_threshold": round(float(X_obs[best_i, 0]), 4),
        "best_confidence_weight": round(float(X_obs[best_i, 1]), 4),
        "best_estimated_f1": round(float(y_obs[best_i]), 4),
        "trials": history,
    }


# =====================================================================
# 4. DYNAMIC PROGRAMMING — OPTIMAL INCIDENT RESPONSE PLANNER
# =====================================================================

MITIGATION_STEPS: List[Dict] = [
    {"id": "M1", "action": "Enable Edge IP Rate-Limiting", "sla_cost": 5, "impact": 24},
    {"id": "M2", "action": "Block Malicious Scanning Ports", "sla_cost": 8, "impact": 31},
    {"id": "M3", "action": "Activate WAF SQLi/XSS Inspection", "sla_cost": 10, "impact": 34},
    {"id": "M4", "action": "Enforce MFA & Account Lockout", "sla_cost": 12, "impact": 38},
    {"id": "M5", "action": "Quarantine Compromised Endpoint", "sla_cost": 18, "impact": 52},
    {"id": "M6", "action": "Rotate TLS Certificates & Keys", "sla_cost": 22, "impact": 58},
]


def run_dynamic_programming_response(max_sla_budget: int = 35) -> Dict:
    """Exact 0/1 Knapsack Dynamic Programming to maximize threat mitigation within SLA downtime budget."""
    n = len(MITIGATION_STEPS)
    dp = [[0] * (max_sla_budget + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        cost = MITIGATION_STEPS[i - 1]["sla_cost"]
        val = MITIGATION_STEPS[i - 1]["impact"]
        for w in range(max_sla_budget + 1):
            dp[i][w] = dp[i - 1][w]
            if cost <= w:
                dp[i][w] = max(dp[i][w], dp[i - 1][w - cost] + val)

    # Backtrack optimal action sequence
    chosen = []
    w = max_sla_budget
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            step = MITIGATION_STEPS[i - 1]
            chosen.append(step)
            w -= step["sla_cost"]
    chosen.reverse()

    return {
        "algorithm": "Dynamic Programming (Optimal Incident Response Plan)",
        "max_sla_downtime_budget": max_sla_budget,
        "sla_cost_used": sum(s["sla_cost"] for s in chosen),
        "optimal_mitigation_impact": dp[n][max_sla_budget],
        "ordered_response_plan": chosen,
    }

