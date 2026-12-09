import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import { AttackPathResult, TopologyEdge, TopologyNode } from "../types";

const NODE_COORDS: Record<string, { x: number; y: number }> = {
  internet_gw: { x: 90, y: 185 },
  dmz_web: { x: 255, y: 80 },
  endpoint_ws: { x: 255, y: 185 },
  iot_hub: { x: 255, y: 295 },
  auth_iam: { x: 440, y: 125 },
  app_cluster: { x: 440, y: 255 },
  db_vault: { x: 640, y: 155 },
  backup_nas: { x: 640, y: 270 },
};

export const AttackGraphPanel: React.FC = () => {
  const [nodes, setNodes] = useState<TopologyNode[]>([]);
  const [edges, setEdges] = useState<TopologyEdge[]>([]);
  const [pathInfo, setPathInfo] = useState<AttackPathResult | null>(null);
  const [backend, setBackend] = useState<string>("");
  const [source, setSource] = useState("internet_gw");
  const [target, setTarget] = useState("db_vault");
  const [loading, setLoading] = useState(false);

  const loadGraph = async (src = source, dst = target) => {
    setLoading(true);
    try {
      const data = await api.getTopology(src, dst);
      setNodes(data.topology.nodes);
      setEdges(data.topology.edges);
      setBackend(data.topology.backend);
      setPathInfo(data.attack_path_analysis);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadGraph();
  }, []);

  const isEdgeOnPath = (u: string, v: string) => {
    if (!pathInfo) return false;
    const p = pathInfo.shortest_attack_path;
    for (let i = 0; i < p.length - 1; i++) {
      if ((p[i] === u && p[i + 1] === v) || (p[i] === v && p[i + 1] === u)) {
        return true;
      }
    }
    return false;
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-cyber-border bg-cyber-card p-5">
        <div>
          <h2 className="text-xl font-bold text-white">GNN Attack Propagation & Dijkstra Path Analyzer</h2>
          <p className="text-sm text-slate-300">
            Graph Neural Network models lateral movement risk across enterprise assets ({backend || "PyTorch GCN"}).
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <select
            value={source}
            onChange={(e) => setSource(e.target.value)}
            className="rounded-lg border border-cyber-border bg-cyber-panel px-3 py-2 text-sm text-slate-100"
          >
            {Object.keys(NODE_COORDS).map((id) => (
              <option key={id} value={id}>
                Entry: {id}
              </option>
            ))}
          </select>
          <select
            value={target}
            onChange={(e) => setTarget(e.target.value)}
            className="rounded-lg border border-cyber-border bg-cyber-panel px-3 py-2 text-sm text-slate-100"
          >
            {Object.keys(NODE_COORDS).map((id) => (
              <option key={id} value={id}>
                Target: {id}
              </option>
            ))}
          </select>
          <button
            onClick={() => loadGraph(source, target)}
            disabled={loading}
            className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
          >
            {loading ? "Computing..." : "Recompute Attack Path"}
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="lg:col-span-2 rounded-xl border border-cyber-border bg-cyber-card p-4">
          <h3 className="mb-3 text-sm font-semibold uppercase tracking-wider text-sky-400">
            Interactive Enterprise Topology (Red = Shortest Dijkstra Attack Path)
          </h3>
          <svg viewBox="0 0 740 370" className="w-full rounded-lg bg-[#080e20]">
            {edges.map((e, i) => {
              const c1 = NODE_COORDS[e.source];
              const c2 = NODE_COORDS[e.target];
              if (!c1 || !c2) return null;
              const onPath = isEdgeOnPath(e.source, e.target);
              return (
                <g key={i}>
                  <line
                    x1={c1.x}
                    y1={c1.y}
                    x2={c2.x}
                    y2={c2.y}
                    stroke={onPath ? "#ef4444" : "#334155"}
                    strokeWidth={onPath ? 4 : 2}
                    strokeDasharray={onPath ? "6 3" : undefined}
                  />
                  <text
                    x={(c1.x + c2.x) / 2}
                    y={(c1.y + c2.y) / 2 - 6}
                    fill={onPath ? "#fca5a5" : "#64748b"}
                    fontSize="10"
                    textAnchor="middle"
                  >
                    cost {e.traversal_cost}
                  </text>
                </g>
              );
            })}
            {nodes.map((n) => {
              const pos = NODE_COORDS[n.id] || { x: 100, y: 100 };
              const fill =
                n.gnn_propagation_risk >= 75
                  ? "#b91c1c"
                  : n.gnn_propagation_risk >= 45
                  ? "#c2410c"
                  : "#0369a1";
              const inPath = pathInfo?.shortest_attack_path.includes(n.id);
              return (
                <g key={n.id} transform={`translate(${pos.x}, ${pos.y})`}>
                  <circle
                    r={28}
                    fill={fill}
                    stroke={inPath ? "#f87171" : "#38bdf8"}
                    strokeWidth={inPath ? 3.5 : 2}
                  />
                  <text y={-3} textAnchor="middle" fill="#ffffff" fontSize="11" fontWeight="bold">
                    {n.gnn_propagation_risk}%
                  </text>
                  <text y={11} textAnchor="middle" fill="#e2e8f0" fontSize="8">
                    GNN Risk
                  </text>
                  <text y={44} textAnchor="middle" fill="#cbd5e1" fontSize="10" fontWeight="600">
                    {n.label}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        <div className="space-y-4 rounded-xl border border-cyber-border bg-cyber-card p-5">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-sky-400">Dijkstra Path Metrics</h3>
          {pathInfo && (
            <>
              <div className="rounded-lg bg-cyber-panel p-3">
                <div className="text-xs text-slate-400">Optimal Attacker Path</div>
                <div className="mt-1 text-sm font-bold text-rose-400">
                  {pathInfo.shortest_attack_path.join(" -> ")}
                </div>
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-lg bg-cyber-panel p-3">
                  <div className="text-xs text-slate-400">Traversal Cost</div>
                  <div className="text-lg font-bold text-sky-400">{pathInfo.total_traversal_cost}</div>
                </div>
                <div className="rounded-lg bg-cyber-panel p-3">
                  <div className="text-xs text-slate-400">Breach Probability</div>
                  <div className="text-lg font-bold text-amber-400">
                    {(pathInfo.compromise_probability * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
              <div>
                <div className="mb-2 text-xs font-semibold uppercase text-slate-400">BFS Blast Radius Hops</div>
                <div className="space-y-1.5 max-h-48 overflow-y-auto">
                  {pathInfo.bfs_blast_radius.map((b) => (
                    <div
                      key={b.node}
                      className="flex items-center justify-between rounded bg-cyber-panel px-3 py-1.5 text-xs"
                    >
                      <span className="text-slate-200">{b.node}</span>
                      <span className="rounded bg-sky-900/60 px-2 py-0.5 text-sky-300">Hop {b.hop}</span>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

