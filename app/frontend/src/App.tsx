import { NavLink, Route, Routes } from "react-router-dom";

import GraphExplorer from "./pages/GraphExplorer";
import InvestigationCentre from "./pages/InvestigationCentre";
import ModelMonitoring from "./pages/ModelMonitoring";
import Overview from "./pages/Overview";
import ScoreTransaction from "./pages/ScoreTransaction";

const NAV_ITEMS = [
  { to: "/", label: "Overview", end: true },
  { to: "/score", label: "Score transaction", end: false },
  { to: "/graph", label: "Graph explorer", end: false },
  { to: "/investigation", label: "Investigation", end: false },
  { to: "/models", label: "Model monitoring", end: false },
] as const;

export default function App() {
  return (
    <div className="flex min-h-screen">
      <aside className="flex w-60 shrink-0 flex-col border-r border-slate-800 bg-slate-900/40">
        <div className="border-b border-slate-800 px-5 py-6">
          <h1 className="text-lg font-bold tracking-tight text-slate-100">
            GraphShield <span className="text-sky-400">AI</span>
          </h1>
          <p className="mt-1 text-xs text-slate-500">Graph-based fraud detection</p>
        </div>
        <nav className="flex flex-1 flex-col gap-1 p-3">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) =>
                `rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-sky-500/15 text-sky-300"
                    : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
                }`
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
        <footer className="border-t border-slate-800 px-5 py-4 text-[11px] leading-relaxed text-slate-600">
          Portfolio PoC — synthetic data only. Scores come from the served model; evidence is
          grounded in graph facts.
        </footer>
      </aside>

      <main className="flex-1 overflow-y-auto px-8 py-8">
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/score" element={<ScoreTransaction />} />
          <Route path="/graph" element={<GraphExplorer />} />
          <Route path="/investigation" element={<InvestigationCentre />} />
          <Route path="/models" element={<ModelMonitoring />} />
        </Routes>
      </main>
    </div>
  );
}