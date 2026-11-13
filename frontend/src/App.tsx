import { useEffect, useState } from "react";
import HowItWorks from "./pages/HowItWorks";
import TryPatient from "./pages/TryPatient";
import Results from "./pages/Results";
import Explain from "./pages/Explain";
import Robustness from "./pages/Robustness";
import Limitations from "./pages/Limitations";
import { Icon } from "./lib";

const PAGES = [
  { id: "how", label: "How it works", C: HowItWorks },
  { id: "try", label: "Try a patient", C: TryPatient },
  { id: "results", label: "Results", C: Results },
  { id: "explain", label: "Explainability", C: Explain },
  { id: "robust", label: "Robustness", C: Robustness },
  { id: "limits", label: "Limitations", C: Limitations },
];

export default function App() {
  const [page, setPage] = useState(() => {
    const h = location.hash.slice(1);
    return PAGES.some((p) => p.id === h) ? h : "how";
  });
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    fetch("/results/results.json")
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then(setRes)
      .catch(() => setErr("No results yet. Run  python run_pipeline.py  in the backend folder first."));
  }, []);
  useEffect(() => { location.hash = page; window.scrollTo(0, 0); }, [page]);

  const Page = (PAGES.find((p) => p.id === page) ?? PAGES[0]).C;
  return (
    <div className="neo">
      <header className="top">
        <div className="shell">
          <div className="brand">
            <div className="logo"><Icon n="lungs" s={22} /></div>
            <div>
              <b>PneumoFusion AI</b>
              <small>Explainable AI for Pneumonia Type Identification</small>
            </div>
          </div>
          <nav className="tabs">
            {PAGES.map((p) => (
              <button key={p.id} className={p.id === page ? "on" : ""} onClick={() => setPage(p.id)}>{p.label}</button>
            ))}
          </nav>
        </div>
      </header>
      <main className="shell">
        {err && <div className="callout warn">{err}</div>}
        {!res && !err && <p className="muted">Loading results…</p>}
        {res && <Page res={res} go={setPage} />}
        <footer>
          PneumoFusion AI · Explainable Multimodal AI for Early Identification of Pneumonia Type · research prototype, not for clinical use.
          <br />Data: COVID-19 Image Data Collection (Cohen et al., 2020).
        </footer>
      </main>
    </div>
  );
}
