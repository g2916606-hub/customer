import { useState, useCallback, useMemo } from "react";

// ── K-Means clustering ────────────────────────────────────────────────────────
function kMeans(data, k = 4, maxIter = 100) {
  if (data.length < k) return data.map((_, i) => i % k);

  // Normalise features
  const keys = ["age", "annualIncome", "spendingScore", "purchaseFrequency"];
  const mins = {}, maxs = {};
  keys.forEach(key => {
    const vals = data.map(d => d[key]);
    mins[key] = Math.min(...vals);
    maxs[key] = Math.max(...vals);
  });
  const norm = d =>
    keys.map(key =>
      maxs[key] === mins[key] ? 0 : (d[key] - mins[key]) / (maxs[key] - mins[key])
    );

  const normed = data.map(norm);

  // Random initial centroids
  let centroids = [...normed]
    .sort(() => Math.random() - 0.5)
    .slice(0, k)
    .map(c => [...c]);

  let assignments = new Array(data.length).fill(0);

  for (let iter = 0; iter < maxIter; iter++) {
    const newAssign = normed.map(pt => {
      let bestDist = Infinity, bestC = 0;
      centroids.forEach((c, ci) => {
        const dist = Math.sqrt(c.reduce((s, v, i) => s + (v - pt[i]) ** 2, 0));
        if (dist < bestDist) { bestDist = dist; bestC = ci; }
      });
      return bestC;
    });

    if (newAssign.every((v, i) => v === assignments[i])) break;
    assignments = newAssign;

    // Recalculate centroids
    centroids = Array.from({ length: k }, (_, ci) => {
      const pts = normed.filter((_, i) => assignments[i] === ci);
      if (pts.length === 0) return centroids[ci];
      return keys.map((_, ki) => pts.reduce((s, p) => s + p[ki], 0) / pts.length);
    });
  }

  // Map cluster indices to segment labels based on spending score + income
  const clusterStats = Array.from({ length: k }, (_, ci) => {
    const pts = data.filter((_, i) => assignments[i] === ci);
    const avgScore = pts.reduce((s, d) => s + d.spendingScore, 0) / (pts.length || 1);
    const avgIncome = pts.reduce((s, d) => s + d.annualIncome, 0) / (pts.length || 1);
    return { ci, score: avgScore + avgIncome * 0.5 };
  });
  clusterStats.sort((a, b) => a.score - b.score);
  const labels = ["Budget", "Regular", "Premium", "VIP"];
  const mapping = {};
  clusterStats.forEach(({ ci }, rank) => { mapping[ci] = labels[rank % labels.length]; });

  return assignments.map(ci => mapping[ci]);
}

// ── CSV parser ────────────────────────────────────────────────────────────────
function parseCSV(text) {
  const lines = text.trim().split("\n").filter(Boolean);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map(h => h.trim().toLowerCase().replace(/\s+/g, ""));
  const alias = {
    customerid: "id", id: "id", customer_id: "id",
    age: "age",
    annualincome: "annualIncome", income: "annualIncome", annual_income: "annualIncome",
    spendingscore: "spendingScore", spending_score: "spendingScore", spending: "spendingScore",
    purchasefrequency: "purchaseFrequency", frequency: "purchaseFrequency", purchase_frequency: "purchaseFrequency",
    name: "name", customername: "name",
    gender: "gender",
  };
  const mapped = headers.map(h => alias[h] || h);

  return lines.slice(1).map((line, i) => {
    const vals = line.split(",").map(v => v.trim());
    const row = { id: i + 1 };
    mapped.forEach((key, j) => { row[key] = vals[j] ?? ""; });
    ["age", "annualIncome", "spendingScore", "purchaseFrequency"].forEach(k => {
      row[k] = parseFloat(row[k]) || 0;
    });
    return row;
  });
}

// ── Sample data generator ─────────────────────────────────────────────────────
function generateSampleData() {
  const names = ["Alice","Bob","Charlie","Diana","Eve","Frank","Grace","Hank","Isla","Jake","Karen","Leo","Mia","Nate","Olivia","Paul","Quinn","Rose","Sam","Tina","Uma","Victor","Wendy","Xander","Yara","Zoe"];
  return Array.from({ length: 40 }, (_, i) => ({
    id: i + 1,
    name: names[i % names.length] + " " + String.fromCharCode(65 + (i % 26)),
    gender: i % 2 === 0 ? "Male" : "Female",
    age: 20 + Math.floor(Math.random() * 50),
    annualIncome: 20000 + Math.floor(Math.random() * 130000),
    spendingScore: 1 + Math.floor(Math.random() * 100),
    purchaseFrequency: 1 + Math.floor(Math.random() * 50),
    segment: null,
  }));
}

// ── Segment config ────────────────────────────────────────────────────────────
const SEGMENTS = {
  Budget:  { color: "#64b5f6", bg: "rgba(100,181,246,0.15)", icon: "💼", desc: "Cost-conscious shoppers" },
  Regular: { color: "#81c784", bg: "rgba(129,199,132,0.15)", icon: "🛒", desc: "Steady, reliable buyers" },
  Premium: { color: "#ffb74d", bg: "rgba(255,183,77,0.15)",  icon: "⭐", desc: "High-value spenders" },
  VIP:     { color: "#f06292", bg: "rgba(240,98,146,0.15)",  icon: "👑", desc: "Elite top-tier customers" },
};

// ── Components ────────────────────────────────────────────────────────────────

function Badge({ segment }) {
  const s = SEGMENTS[segment];
  if (!s) return null;
  return (
    <span style={{
      background: s.bg, color: s.color,
      border: `1px solid ${s.color}44`,
      padding: "3px 10px", borderRadius: 20,
      fontSize: 12, fontWeight: 700, letterSpacing: "0.5px",
      display: "inline-flex", alignItems: "center", gap: 4,
    }}>
      {s.icon} {segment}
    </span>
  );
}

function StatCard({ label, value, icon, color }) {
  return (
    <div style={{
      background: "rgba(255,255,255,0.04)", border: "1px solid rgba(255,255,255,0.08)",
      borderRadius: 16, padding: "20px 24px",
      display: "flex", flexDirection: "column", gap: 8,
    }}>
      <div style={{ fontSize: 22 }}>{icon}</div>
      <div style={{ fontSize: 28, fontWeight: 800, color, fontFamily: "'DM Mono', monospace" }}>{value}</div>
      <div style={{ fontSize: 13, color: "#888", letterSpacing: "0.5px" }}>{label}</div>
    </div>
  );
}

// ── Main App ──────────────────────────────────────────────────────────────────
export default function CustomerSegmentation() {
  const [customers, setCustomers] = useState([]);
  const [segmented, setSegmented] = useState(false);
  const [loading, setLoading] = useState(false);
  const [tab, setTab] = useState("table"); // table | segments | charts
  const [search, setSearch] = useState("");
  const [filterSeg, setFilterSeg] = useState("All");
  const [dragging, setDragging] = useState(false);
  const [sortCol, setSortCol] = useState(null);
  const [sortDir, setSortDir] = useState(1);
  const [page, setPage] = useState(1);
  const PAGE_SIZE = 10;

  const handleFile = useCallback(file => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = e => {
      const parsed = parseCSV(e.target.result);
      setCustomers(parsed.map(r => ({ ...r, segment: null })));
      setSegmented(false);
      setPage(1);
    };
    reader.readAsText(file);
  }, []);

  const onDrop = useCallback(e => {
    e.preventDefault(); setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  }, [handleFile]);

  const loadSample = () => {
    setCustomers(generateSampleData());
    setSegmented(false); setPage(1);
  };

  const runClustering = () => {
    setLoading(true);
    setTimeout(() => {
      const segments = kMeans(customers);
      setCustomers(prev => prev.map((c, i) => ({ ...c, segment: segments[i] })));
      setSegmented(true); setLoading(false); setTab("table");
    }, 600);
  };

  const filtered = useMemo(() => {
    let d = customers;
    if (search) {
      const q = search.toLowerCase();
      d = d.filter(c =>
        String(c.id).includes(q) ||
        (c.name || "").toLowerCase().includes(q) ||
        (c.gender || "").toLowerCase().includes(q)
      );
    }
    if (filterSeg !== "All") d = d.filter(c => c.segment === filterSeg);
    if (sortCol) {
      d = [...d].sort((a, b) => {
        const va = a[sortCol] ?? "", vb = b[sortCol] ?? "";
        return typeof va === "number"
          ? (va - vb) * sortDir
          : String(va).localeCompare(String(vb)) * sortDir;
      });
    }
    return d;
  }, [customers, search, filterSeg, sortCol, sortDir, segmented]);

  const totalPages = Math.ceil(filtered.length / PAGE_SIZE);
  const pageData = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);

  const segCounts = useMemo(() => {
    const counts = { Budget: 0, Regular: 0, Premium: 0, VIP: 0 };
    customers.forEach(c => { if (c.segment) counts[c.segment]++; });
    return counts;
  }, [customers]);

  const avgIncome = customers.length
    ? Math.round(customers.reduce((s, c) => s + c.annualIncome, 0) / customers.length)
    : 0;

  const handleSort = col => {
    if (sortCol === col) setSortDir(d => -d);
    else { setSortCol(col); setSortDir(1); }
  };

  const cols = [
    { key: "id", label: "ID" },
    { key: "name", label: "Name" },
    { key: "gender", label: "Gender" },
    { key: "age", label: "Age" },
    { key: "annualIncome", label: "Income ($)" },
    { key: "spendingScore", label: "Spend Score" },
    { key: "purchaseFrequency", label: "Freq." },
    ...(segmented ? [{ key: "segment", label: "Segment" }] : []),
  ];

  // Mini bar for score
  const ScoreBar = ({ val, max = 100, color }) => (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div style={{ flex: 1, height: 6, background: "rgba(255,255,255,0.08)", borderRadius: 4, overflow: "hidden" }}>
        <div style={{ width: `${(val / max) * 100}%`, height: "100%", background: color, borderRadius: 4 }} />
      </div>
      <span style={{ fontSize: 13, minWidth: 28, textAlign: "right" }}>{val}</span>
    </div>
  );

  return (
    <div style={{
      minHeight: "100vh",
      background: "#0a0c12",
      color: "#e8eaf0",
      fontFamily: "'Sora', 'Inter', sans-serif",
      position: "relative",
      overflow: "hidden",
    }}>
      {/* Background mesh */}
      <div style={{
        position: "fixed", inset: 0, zIndex: 0, pointerEvents: "none",
        background: "radial-gradient(ellipse 70% 50% at 20% 10%, rgba(99,102,241,0.12) 0%, transparent 60%), radial-gradient(ellipse 50% 60% at 80% 80%, rgba(236,72,153,0.08) 0%, transparent 60%)",
      }} />

      <div style={{ position: "relative", zIndex: 1, maxWidth: 1200, margin: "0 auto", padding: "32px 20px" }}>

        {/* ── Header ── */}
        <div style={{ marginBottom: 36 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 14, marginBottom: 8 }}>
            <div style={{
              width: 44, height: 44, borderRadius: 12,
              background: "linear-gradient(135deg, #6366f1, #ec4899)",
              display: "flex", alignItems: "center", justifyContent: "center",
              fontSize: 22, flexShrink: 0,
            }}>🎯</div>
            <div>
              <h1 style={{
                margin: 0, fontSize: "clamp(22px, 4vw, 32px)", fontWeight: 900,
                background: "linear-gradient(90deg, #e8eaf0 30%, #a5b4fc 70%, #f472b6)",
                WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent",
                letterSpacing: "-0.5px",
              }}>Customer Segmentation</h1>
              <p style={{ margin: 0, fontSize: 13, color: "#6b7280", marginTop: 2 }}>
                Upload data · Apply K-Means · Discover Segments
              </p>
            </div>
          </div>
        </div>

        {/* ── Upload Zone ── */}
        {customers.length === 0 && (
          <div
            onDragOver={e => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            style={{
              border: `2px dashed ${dragging ? "#6366f1" : "rgba(255,255,255,0.12)"}`,
              borderRadius: 24, padding: "60px 40px",
              textAlign: "center", cursor: "pointer",
              background: dragging ? "rgba(99,102,241,0.06)" : "rgba(255,255,255,0.02)",
              transition: "all 0.2s",
              marginBottom: 24,
            }}
          >
            <div style={{ fontSize: 48, marginBottom: 16 }}>📂</div>
            <p style={{ fontSize: 18, fontWeight: 700, margin: "0 0 8px" }}>Drop your CSV here</p>
            <p style={{ fontSize: 14, color: "#6b7280", margin: "0 0 24px" }}>
              Columns: id, name, gender, age, annualIncome, spendingScore, purchaseFrequency
            </p>
            <div style={{ display: "flex", gap: 12, justifyContent: "center", flexWrap: "wrap" }}>
              <label style={{
                background: "linear-gradient(135deg, #6366f1, #8b5cf6)",
                color: "#fff", padding: "10px 24px", borderRadius: 10,
                cursor: "pointer", fontWeight: 700, fontSize: 14,
              }}>
                Browse File
                <input type="file" accept=".csv" style={{ display: "none" }}
                  onChange={e => handleFile(e.target.files[0])} />
              </label>
              <button onClick={loadSample} style={{
                background: "rgba(255,255,255,0.06)", border: "1px solid rgba(255,255,255,0.12)",
                color: "#e8eaf0", padding: "10px 24px", borderRadius: 10,
                cursor: "pointer", fontWeight: 700, fontSize: 14,
              }}>
                Load Sample Data
              </button>
            </div>
          </div>
        )}

        {/* ── Data loaded ── */}
        {customers.length > 0 && (
          <>
            {/* Stats row */}
            <div style={{
              display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))",
              gap: 14, marginBottom: 24,
            }}>
              <StatCard label="Total Customers" value={customers.length} icon="👥" color="#a5b4fc" />
              <StatCard label="Avg. Income" value={`$${avgIncome.toLocaleString()}`} icon="💰" color="#6ee7b7" />
              {segmented && <>
                <StatCard label="VIP Customers" value={segCounts.VIP} icon="👑" color="#f9a8d4" />
                <StatCard label="Premium" value={segCounts.Premium} icon="⭐" color="#fcd34d" />
                <StatCard label="Regular" value={segCounts.Regular} icon="🛒" color="#86efac" />
                <StatCard label="Budget" value={segCounts.Budget} icon="💼" color="#93c5fd" />
              </>}
            </div>

            {/* Action bar */}
            <div style={{
              display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 24, alignItems: "center",
            }}>
              <button onClick={runClustering} disabled={loading} style={{
                background: loading ? "rgba(99,102,241,0.4)" : "linear-gradient(135deg, #6366f1, #8b5cf6)",
                color: "#fff", border: "none", padding: "10px 22px", borderRadius: 10,
                cursor: loading ? "wait" : "pointer", fontWeight: 800, fontSize: 14,
                display: "flex", alignItems: "center", gap: 8,
              }}>
                {loading ? "⟳ Clustering..." : "⚡ Run K-Means"}
              </button>
              <label style={{
                background: "rgba(255,255,255,0.05)", border: "1px solid rgba(255,255,255,0.1)",
                color: "#e8eaf0", padding: "10px 18px", borderRadius: 10,
                cursor: "pointer", fontWeight: 600, fontSize: 13,
              }}>
                📂 Upload New CSV
                <input type="file" accept=".csv" style={{ display: "none" }}
                  onChange={e => { handleFile(e.target.files[0]); }} />
              </label>
              <button onClick={loadSample} style={{
                background: "rgba(255,255,255,0.04)", border: "1px solid rgba(255,255,255,0.08)",
                color: "#9ca3af", padding: "10px 18px", borderRadius: 10,
                cursor: "pointer", fontWeight: 600, fontSize: 13,
              }}>
                🔄 Reset Sample
              </button>
            </div>

            {/* Tabs */}
            <div style={{ display: "flex", gap: 4, marginBottom: 20, background: "rgba(255,255,255,0.03)", padding: 4, borderRadius: 12, width: "fit-content" }}>
              {[["table", "📋 Table View"], ["segments", "🎯 Segments"], ...(segmented ? [["charts", "📊 Analytics"]] : [])].map(([key, label]) => (
                <button key={key} onClick={() => setTab(key)} style={{
                  background: tab === key ? "rgba(99,102,241,0.3)" : "transparent",
                  border: tab === key ? "1px solid rgba(99,102,241,0.5)" : "1px solid transparent",
                  color: tab === key ? "#a5b4fc" : "#6b7280",
                  padding: "8px 18px", borderRadius: 9, cursor: "pointer",
                  fontWeight: 700, fontSize: 13, transition: "all 0.15s",
                }}>
                  {label}
                </button>
              ))}
            </div>

            {/* ── Table View ── */}
            {tab === "table" && (
              <div>
                {/* Filters */}
                <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 14 }}>
                  <input
                    placeholder="🔍 Search by name, ID..."
                    value={search}
                    onChange={e => { setSearch(e.target.value); setPage(1); }}
                    style={{
                      background: "rgba(255,255,255,0.05)", border: "1px solid rgba(255,255,255,0.1)",
                      color: "#e8eaf0", padding: "8px 14px", borderRadius: 9, fontSize: 13,
                      outline: "none", minWidth: 200,
                    }}
                  />
                  {segmented && (
                    <select value={filterSeg} onChange={e => { setFilterSeg(e.target.value); setPage(1); }} style={{
                      background: "rgba(255,255,255,0.05)", border: "1px solid rgba(255,255,255,0.1)",
                      color: "#e8eaf0", padding: "8px 14px", borderRadius: 9, fontSize: 13, outline: "none",
                    }}>
                      <option value="All">All Segments</option>
                      {Object.keys(SEGMENTS).map(s => <option key={s} value={s}>{s}</option>)}
                    </select>
                  )}
                  <span style={{ color: "#555", fontSize: 13, alignSelf: "center", marginLeft: "auto" }}>
                    {filtered.length} records
                  </span>
                </div>

                {/* Table */}
                <div style={{ overflowX: "auto", borderRadius: 16, border: "1px solid rgba(255,255,255,0.08)" }}>
                  <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
                    <thead>
                      <tr style={{ background: "rgba(255,255,255,0.04)", borderBottom: "1px solid rgba(255,255,255,0.08)" }}>
                        {cols.map(c => (
                          <th key={c.key} onClick={() => handleSort(c.key)} style={{
                            padding: "12px 16px", textAlign: "left", fontWeight: 700,
                            color: sortCol === c.key ? "#a5b4fc" : "#9ca3af",
                            cursor: "pointer", userSelect: "none", whiteSpace: "nowrap",
                            letterSpacing: "0.4px", fontSize: 12, textTransform: "uppercase",
                          }}>
                            {c.label} {sortCol === c.key ? (sortDir === 1 ? "↑" : "↓") : ""}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {pageData.map((row, i) => (
                        <tr key={row.id} style={{
                          borderBottom: "1px solid rgba(255,255,255,0.05)",
                          background: i % 2 === 0 ? "transparent" : "rgba(255,255,255,0.015)",
                          transition: "background 0.1s",
                        }}
                          onMouseEnter={e => e.currentTarget.style.background = "rgba(99,102,241,0.07)"}
                          onMouseLeave={e => e.currentTarget.style.background = i % 2 === 0 ? "transparent" : "rgba(255,255,255,0.015)"}
                        >
                          <td style=