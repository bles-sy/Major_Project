import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, Legend, MODEL_COLORS, TT, f3, pval } from "../lib";

const METRICS = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "Balanced accuracy", "ROC-AUC", "PR-AUC", "Brier"];
const TABLES = ["main_results", "significance_tests", "per_fold_metrics", "train_vs_validation", "missing_modality",
  "image_degradation", "class_imbalance", "fair_subset_with_notes", "data_cleaning_flow"];

export default function Results({ res }: { res: any }) {
  const [view, setView] = useState<"fold" | "pooled">("fold");
  const names: string[] = res.models.map((m: any) => m.name);
  const best = res.best_fusion;
  const [shown, setShown] = useState<string[]>(names);

  return (
    <>
      <div className="page-intro">
        <h2>Results</h2>
        <p>
          Every number comes from <b>patient-grouped 5-fold cross-validation</b>: each patient is tested by a model that never
          saw them. <i>Recall</i> = COVID-19 cases caught. <i>Specificity</i> = other pneumonias correctly called "other".
          ROC-AUC: 0.5 = coin flip, 1.0 = perfect.
        </p>
      </div>

      <div className="callout good"><b>Conclusion.</b> {res.conclusion}</div>

      <Card title="All models compared" className="section"
        sub={view === "fold" ? "Mean ± standard deviation over the 5 folds" : "All held-out predictions pooled, with 95% patient-bootstrap confidence intervals"}>
        <div className="seg" style={{ marginBottom: 12 }}>
          <button className={view === "fold" ? "on" : ""} onClick={() => setView("fold")}>Per-fold mean ± sd</button>
          <button className={view === "pooled" ? "on" : ""} onClick={() => setView("pooled")}>Pooled with 95% CI</button>
        </div>
        <div className="tbl-wrap">
          <table>
            <thead><tr><th>Model</th>{METRICS.map((m) => <th key={m}>{m}{m === "Brier" ? " ↓" : ""}</th>)}</tr></thead>
            <tbody>
              {names.map((n) => (
                <tr key={n} className={n === best ? "best" : ""}>
                  <td><span className="dot" style={{ background: MODEL_COLORS[n] }} />{n}</td>
                  {METRICS.map((m) => {
                    if (view === "fold") { const v = res.per_fold[n][m]; return <td key={m}>{f3(v.mean)} <small>± {f3(v.std)}</small></td>; }
                    const v = res.pooled[n][m]; return <td key={m}>{f3(v.value)} <small>[{f3(v.lo)}–{f3(v.hi)}]</small></td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <small>Highlighted row = best fusion model. Threshold 0.5. Brier score: lower is better.</small>
      </Card>

      <div className="section grid g2">
        <Card title="ROC curves" sub="Higher and further left = better. Click a name to show or hide it.">
          <div className="legend">
            {names.map((n) => (
              <span key={n} style={{ cursor: "pointer", opacity: shown.includes(n) ? 1 : 0.35 }}
                onClick={() => setShown(shown.includes(n) ? shown.filter((x) => x !== n) : [...shown, n])}>
                <span className="dot" style={{ background: MODEL_COLORS[n] }} />{n} ({f3(res.pooled[n]["ROC-AUC"].value)})
              </span>
            ))}
          </div>
          <ResponsiveContainer width="100%" height={320}>
            <LineChart margin={{ top: 8, right: 12, bottom: 20, left: 0 }}>
              <CartesianGrid />
              <XAxis type="number" dataKey="fpr" domain={[0, 1]} tickCount={6} label={{ value: "False positive rate", position: "insideBottom", offset: -10 }} />
              <YAxis type="number" domain={[0, 1]} tickCount={6} label={{ value: "True positive rate", angle: -90, position: "insideLeft", offset: 12 }} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} strokeDasharray="4 4" stroke="var(--muted)" />
              <Tooltip content={<TT fmt={f3} labelFmt={(l: number) => `False positive rate ${f3(l)}`} />} />
              {names.filter((n) => shown.includes(n)).map((n) => (
                <Line key={n} data={res.roc[n]} dataKey="tpr" name={n} stroke={MODEL_COLORS[n]} strokeWidth={2} dot={false} type="linear" isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </Card>

        <Card title="Calibration" sub="Does '80% COVID' really mean 80%? Points on the dashed line = honest probabilities.">
          <Legend names={names} />
          <ResponsiveContainer width="100%" height={320}>
            <LineChart margin={{ top: 8, right: 12, bottom: 20, left: 0 }}>
              <CartesianGrid />
              <XAxis type="number" dataKey="predicted" domain={[0, 1]} tickCount={6} label={{ value: "Predicted probability", position: "insideBottom", offset: -10 }} />
              <YAxis type="number" domain={[0, 1]} tickCount={6} label={{ value: "Observed fraction", angle: -90, position: "insideLeft", offset: 12 }} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} strokeDasharray="4 4" stroke="var(--muted)" />
              <Tooltip content={<TT fmt={f3} labelFmt={(l: number) => `Predicted ${f3(l)}`} />} />
              {names.map((n) => (
                <Line key={n} data={res.calibration[n].points} dataKey="observed" name={n} stroke={MODEL_COLORS[n]} strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <div className="section">
        <h2>Confusion matrices</h2>
        <p className="muted">Rows = true diagnosis, columns = model's answer. Diagonal = correct.</p>
        <div className="grid g4">
          {names.map((n) => <Confusion key={n} name={n} c={res.confusion[n]} />)}
        </div>
      </div>

      <Card title="Is the best fusion model significantly better?" className="section"
        sub={`${best} compared with each single-source model on the same patients. p < 0.05 = statistically significant.`}>
        <div className="tbl-wrap">
          <table>
            <thead><tr><th>Compared with</th><th>AUC fusion</th><th>AUC baseline</th><th>Difference [95% CI]</th><th>DeLong p</th><th>Patient-bootstrap p</th><th>Verdict</th></tr></thead>
            <tbody>
              {res.comparisons.map((c: any) => (
                <tr key={c.compared_with}>
                  <td>{c.compared_with}</td><td>{f3(c.auc_fusion)}</td><td>{f3(c.auc_baseline)}</td>
                  <td>{c.auc_difference >= 0 ? "+" : ""}{f3(c.auc_difference)} [{f3(c.diff_ci_lo)}, {f3(c.diff_ci_hi)}]</td>
                  <td>{pval(c.delong_p)}</td><td>{pval(c.patient_bootstrap_p)}</td>
                  <td>{c.delong_p < 0.05 ? (c.auc_difference > 0 ? <span className="pill covid">Fusion better</span> : <span className="pill other">Baseline better</span>) : <span className="pill">No significant difference</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <small>DeLong assumes independent images. The patient-bootstrap p-value accounts for several X-rays from the same patient, so it is the more cautious one.</small>
      </Card>

      <Card title="Training vs. held-out AUC" className="section" sub="A small gap means the model learned general patterns instead of memorising the training patients.">
        <ResponsiveContainer width="100%" height={280}>
          <BarChart data={res.train_val_gap} margin={{ top: 8, right: 12, bottom: 8, left: 0 }} barGap={2}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="model" interval={0} tick={{ fontSize: 11 }} />
            <YAxis domain={[0.4, 1]} tickCount={7} />
            <Tooltip content={<TT fmt={f3} />} cursor={{ fill: "var(--surface-2)" }} />
            <Bar isAnimationActive={false} dataKey="train_auc" name="Training folds" fill="#8f99a8" radius={[4, 4, 0, 0]} />
            <Bar isAnimationActive={false} dataKey="val_auc" name="Held-out folds" radius={[4, 4, 0, 0]}>
              {res.train_val_gap.map((r: any) => <Cell key={r.model} fill={MODEL_COLORS[r.model]} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <small>Grey = training folds, coloured = held-out folds.</small>
      </Card>

      <Card title="Downloads for the report" className="section">
        <p className="muted">Tables (CSV)</p>
        <div className="toggles">{TABLES.map((t) => <a key={t} className="pill" href={`/results/tables/${t}.csv`} download>{t}.csv</a>)}</div>
        <p className="muted">Figures (PNG)</p>
        <div className="toggles">
          {res.report_figures.concat([res.explain.shap_image]).map((f: string) => <a key={f} className="pill" href={`/results/${f}`} target="_blank">{f.split("/").pop()}</a>)}
        </div>
      </Card>
    </>
  );
}

function Confusion({ name, c }: { name: string; c: any }) {
  const max = Math.max(c.tn, c.fp, c.fn, c.tp);
  const cell = (v: number, ok: boolean) => (
    <div className="c" style={{ background: `color-mix(in srgb, ${ok ? MODEL_COLORS[name] : "var(--muted)"} ${15 + 55 * (v / max)}%, transparent)` }}>{v}</div>
  );
  return (
    <div className="card">
      <h3 style={{ fontSize: ".92rem" }}><span className="dot" style={{ background: MODEL_COLORS[name] }} />{name}</h3>
      <div className="cm">
        <span /><span className="h">said Other</span><span className="h">said COVID</span>
        <span className="r">Other</span>{cell(c.tn, true)}{cell(c.fp, false)}
        <span className="r">COVID</span>{cell(c.fn, false)}{cell(c.tp, true)}
      </div>
    </div>
  );
}
