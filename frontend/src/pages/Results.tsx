import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ErrorBar, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { MODEL_COLORS, OnThisPage, Section, Seg, TT, Takeaways, f3, pct, pval } from "../lib";

const METRICS = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "Balanced accuracy", "ROC-AUC", "PR-AUC", "Brier"];
const TABLES = ["main_results", "significance_tests", "per_fold_metrics", "train_vs_validation", "missing_modality",
  "image_degradation", "class_imbalance", "fair_subset_with_notes", "data_cleaning_flow"];
const SINGLES = ["Image only", "Text only", "Tabular only"];
const PLAIN: Record<string, string> = { "Image only": "the X-ray alone", "Text only": "the doctor's notes alone", "Tabular only": "the clinical numbers alone" };
const GLOSSARY: [string, string][] = [
  ["ROC-AUC", "How well the model ranks COVID-19 cases above other pneumonia. 0.5 = coin flip, 1.0 = perfect. Our headline number."],
  ["Recall", "Share of COVID-19 cases the model catches."],
  ["Specificity", "Share of other pneumonias correctly called \"other\". This is the rarer, harder class."],
  ["Balanced accuracy", "Average of recall and specificity, so the larger COVID-19 group cannot dominate."],
  ["PR-AUC", "Like ROC-AUC, but focused on how trustworthy a \"COVID-19\" answer is."],
  ["Brier", "Average squared error of the probabilities. Lower is better."],
];

// A difference only counts as "significant" when both tests agree (the patient bootstrap is the cautious one).
const significant = (c: any) => c.delong_p < 0.05 && c.patient_bootstrap_p < 0.05;

export default function Results({ res }: { res: any }) {
  const names: string[] = res.models.map((m: any) => m.name);
  const best: string = res.best_fusion;
  const [view, setView] = useState<"pooled" | "fold">("pooled");
  const [plot, setPlot] = useState<"roc" | "cal" | "cm">("roc");
  const [shown, setShown] = useState<string[]>([best, ...SINGLES].filter((n) => names.includes(n)));

  const auc = (n: string) => res.pooled[n]["ROC-AUC"];
  const ranked = [...names].sort((a, b) => auc(b).value - auc(a).value)
    .map((n) => ({ name: n, label: `${n}  ·  ${f3(auc(n).value)}`, auc: auc(n).value, err: [auc(n).value - auc(n).lo, auc(n).hi - auc(n).value] }));
  const bestSingle = SINGLES.filter((n) => names.includes(n)).reduce((a, b) => (auc(b).value > auc(a).value ? b : a));
  const cmp = (n: string) => res.comparisons.find((c: any) => c.compared_with === n);
  const vsImage = cmp("Image only");
  const vsBestSingle = cmp(bestSingle);
  const cm = res.confusion[best];
  const covidMiss = cm.fn / (cm.fn + cm.tp);
  const otherMiss = cm.fp / (cm.fp + cm.tn);
  const gaps = res.train_val_gap;
  const valLo = Math.min(...gaps.map((r: any) => r.val_auc)), valHi = Math.max(...gaps.map((r: any) => r.val_auc));

  const toggle = (n: string) => setShown(shown.includes(n) ? shown.filter((x) => x !== n) : [...shown, n]);
  const clickLegend = (
    <div className="legend">
      {names.map((n) => (
        <span key={n} style={{ cursor: "pointer", opacity: shown.includes(n) ? 1 : 0.35 }} onClick={() => toggle(n)}>
          <span className="dot" style={{ background: MODEL_COLORS[n] }} />{n}
        </span>
      ))}
    </div>
  );

  const takeaways = [
    { v: f3(auc(best).value), t: `${best} is the best model`, tone: "good" as const,
      d: <>ROC-AUC, where 0.5 = guessing and 1.0 = perfect. 95% CI {f3(auc(best).lo)}–{f3(auc(best).hi)}.</> },
    vsImage && {
      v: `+${f3(vsImage.auc_difference)}`, t: "Better than using the X-ray alone", tone: significant(vsImage) ? "good" as const : "warn" as const,
      d: significant(vsImage) ? "Statistically significant: combining sources clearly helps here." : "Not statistically significant.",
    },
    vsBestSingle && bestSingle !== "Image only" && {
      v: `${vsBestSingle.auc_difference >= 0 ? "+" : ""}${f3(vsBestSingle.auc_difference)}`, t: `Compared with ${PLAIN[bestSingle]}`,
      tone: significant(vsBestSingle) ? "good" as const : "warn" as const,
      d: significant(vsBestSingle) ? "Statistically significant." : "A small gain that is not statistically significant on this dataset size.",
    },
  ].filter(Boolean) as any[];

  return (
    <>
      <div className="page-intro">
        <h2>Results</h2>
        <p className="lead">
          How well does the AI tell COVID-19 pneumonia from other pneumonia? Every number here comes from patients the model
          never saw during training (patient-grouped 5-fold cross-validation).
        </p>
      </div>

      <Takeaways items={takeaways} />
      <OnThisPage items={[
        { id: "rank", label: "Best model" }, { id: "fusion", label: "Does combining help?" },
        { id: "errors", label: "Mistakes & curves" }, { id: "memorise", label: "Memorising?" }, ...(import.meta.env.VITE_ARTIFACT ? [] : [{ id: "downloads", label: "Downloads" }]),
      ]} />

      <Section id="rank" n={1} q="Which model is best?"
        answer={<><b>{best}</b> ranks first. The strongest single source is <b>{PLAIN[bestSingle]}</b>; the clinical numbers on their own are the weakest.</>}
        detailsLabel="Show all 9 metrics for every model"
        details={<>
          <div className="chart-top">
            <Seg value={view} set={setView} options={[["pooled", "Pooled, with 95% CI"], ["fold", "Per-fold mean ± sd"]]} />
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
          <small>Decision threshold 0.5. Highlighted row = best fusion model.</small>
          <div className="grid g2">
            {GLOSSARY.map(([k, v]) => <p key={k}><b>{k}:</b> {v}</p>)}
          </div>
        </>}>
        <ResponsiveContainer width="100%" height={ranked.length * 40 + 30}>
          <BarChart data={ranked} layout="vertical" margin={{ top: 0, right: 16, bottom: 0, left: 8 }}>
            <CartesianGrid horizontal={false} />
            <XAxis type="number" domain={[0.5, 1]} tickCount={6} />
            <YAxis type="category" dataKey="label" width={185} />
            <ReferenceLine x={0.5} stroke="var(--muted)" />
            <Tooltip content={<TT fmt={f3} />} cursor={{ fill: "var(--surface-2)" }} />
            <Bar isAnimationActive={false} dataKey="auc" name="ROC-AUC" radius={[0, 6, 6, 0]} barSize={22}>
              {ranked.map((r) => <Cell key={r.name} fill={MODEL_COLORS[r.name]} />)}
              <ErrorBar dataKey="err" direction="x" width={6} strokeWidth={1.5} stroke="var(--ink-2)" />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <small>ROC-AUC on held-out patients. Thin lines = 95% confidence interval: where they overlap, the models are not clearly different.</small>
      </Section>

      <Section id="fusion" n={2} q="Does combining the X-ray, notes and numbers really help?"
        tone={vsBestSingle && !significant(vsBestSingle) ? "warn" : "good"}
        answer={<>Yes compared with the X-ray or the clinical numbers alone.{" "}
          {vsBestSingle && !significant(vsBestSingle)
            ? <>Compared with {PLAIN[bestSingle]}, the gain is small and not proven on a dataset this size.</>
            : <>It also beats {PLAIN[bestSingle]}.</>}</>}
        detailsLabel="Show the statistical tests"
        details={<>
          <div className="tbl-wrap">
            <table>
              <thead><tr><th>Compared with</th><th>AUC fusion</th><th>AUC baseline</th><th>Difference [95% CI]</th><th>DeLong p</th><th>Patient-bootstrap p</th></tr></thead>
              <tbody>
                {res.comparisons.map((c: any) => (
                  <tr key={c.compared_with}>
                    <td>{c.compared_with}</td><td>{f3(c.auc_fusion)}</td><td>{f3(c.auc_baseline)}</td>
                    <td>{c.auc_difference >= 0 ? "+" : ""}{f3(c.auc_difference)} [{f3(c.diff_ci_lo)}, {f3(c.diff_ci_hi)}]</td>
                    <td>{pval(c.delong_p)}</td><td>{pval(c.patient_bootstrap_p)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <small>
            We call a difference significant only when both tests give p &lt; 0.05. DeLong assumes independent images; the patient
            bootstrap accounts for several X-rays from the same patient, so it is the more cautious of the two.
          </small>
        </>}>
        <div className="vs">
          {res.comparisons.map((c: any) => (
            <div className="row" key={c.compared_with}>
              <span>{best} vs. <b>{PLAIN[c.compared_with] ?? c.compared_with}</b></span>
              <span className="d">{c.auc_difference >= 0 ? "+" : ""}{f3(c.auc_difference)} <small className="muted">ROC-AUC</small></span>
              {significant(c)
                ? <span className="pill covid">{c.auc_difference > 0 ? "Clearly better" : "Clearly worse"}</span>
                : <span className="pill other">Not a proven difference</span>}
            </div>
          ))}
        </div>
      </Section>

      <Section id="errors" n={3} q="What kind of mistakes does it make?"
        tone="neutral"
        answer={otherMiss > covidMiss
          ? <>{best} misses {pct(covidMiss)} of COVID-19 cases, but calls {pct(otherMiss)} of other pneumonias "COVID-19". The rarer class is the harder one.</>
          : <>{best} misses {pct(covidMiss)} of COVID-19 cases and mislabels {pct(otherMiss)} of other pneumonias.</>}>
        <div className="chart-top">
          <Seg value={plot} set={setPlot} options={[["roc", "ROC curves"], ["cal", "Calibration"], ["cm", "Confusion matrices"]]} />
        </div>
        {plot === "roc" && <>
          <p className="muted">Higher and further left = better. Click a model name to show or hide it.</p>
          {clickLegend}
          <ResponsiveContainer width="100%" height={340}>
            <LineChart margin={{ top: 8, right: 12, bottom: 20, left: 0 }}>
              <CartesianGrid />
              <XAxis type="number" dataKey="fpr" domain={[0, 1]} tickCount={6} label={{ value: "Other pneumonias wrongly called COVID-19", position: "insideBottom", offset: -10 }} />
              <YAxis type="number" domain={[0, 1]} tickCount={6} label={{ value: "COVID-19 caught", angle: -90, position: "insideLeft", offset: 12 }} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} strokeDasharray="4 4" stroke="var(--muted)" />
              <Tooltip content={<TT fmt={f3} labelFmt={(l: number) => `False positive rate ${f3(l)}`} />} />
              {names.filter((n) => shown.includes(n)).map((n) => (
                <Line key={n} data={res.roc[n]} dataKey="tpr" name={n} stroke={MODEL_COLORS[n]} strokeWidth={n === best ? 3 : 2} dot={false} type="linear" isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </>}
        {plot === "cal" && <>
          <p className="muted">Does "80% COVID-19" really mean 80%? Points on the dashed line = honest probabilities. Click a name to show or hide it.</p>
          {clickLegend}
          <ResponsiveContainer width="100%" height={340}>
            <LineChart margin={{ top: 8, right: 12, bottom: 20, left: 0 }}>
              <CartesianGrid />
              <XAxis type="number" dataKey="predicted" domain={[0, 1]} tickCount={6} label={{ value: "Predicted probability", position: "insideBottom", offset: -10 }} />
              <YAxis type="number" domain={[0, 1]} tickCount={6} label={{ value: "Observed fraction", angle: -90, position: "insideLeft", offset: 12 }} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} strokeDasharray="4 4" stroke="var(--muted)" />
              <Tooltip content={<TT fmt={f3} labelFmt={(l: number) => `Predicted ${f3(l)}`} />} />
              {names.filter((n) => shown.includes(n)).map((n) => (
                <Line key={n} data={res.calibration[n].points} dataKey="observed" name={n} stroke={MODEL_COLORS[n]} strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </>}
        {plot === "cm" && <>
          <p className="muted">Rows = true diagnosis, columns = model's answer. The diagonal (coloured) is correct.</p>
          <div className="grid g4">
            {[best, ...names.filter((n) => n !== best)].map((n) => <Confusion key={n} name={n} c={res.confusion[n]} />)}
          </div>
        </>}
      </Section>

      <Section id="memorise" n={4} q="Did the models just memorise the training patients?"
        tone="neutral"
        answer={<>On training patients most models score close to 1.0, so they do fit the training data very closely. That is why every
          number on this site is measured on held-out patients only, where scores are {f3(valLo)}–{f3(valHi)}.</>}
        detailsLabel="Show training vs. held-out chart"
        details={<>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={gaps} margin={{ top: 8, right: 12, bottom: 8, left: 0 }} barGap={2}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="model" interval={0} tick={{ fontSize: 11 }} />
              <YAxis domain={[0.4, 1]} tickCount={7} />
              <Tooltip content={<TT fmt={f3} />} cursor={{ fill: "var(--surface-2)" }} />
              <Bar isAnimationActive={false} dataKey="train_auc" name="Training folds" fill="#8f99a8" radius={[4, 4, 0, 0]} />
              <Bar isAnimationActive={false} dataKey="val_auc" name="Held-out folds" radius={[4, 4, 0, 0]}>
                {gaps.map((r: any) => <Cell key={r.model} fill={MODEL_COLORS[r.model]} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <small>Grey = training folds, coloured = held-out folds. The size of the gap shows how much each model overfits.</small>
        </>} />

      {!import.meta.env.VITE_ARTIFACT && <Section id="downloads" q="Downloads for the report" tone="neutral"
        answer="All tables (CSV) and figures (PNG) behind this page."
        detailsLabel="Show download links"
        details={<>
          <p className="muted">Tables (CSV)</p>
          <div className="toggles">{TABLES.map((t) => <a key={t} className="pill" href={`results/tables/${t}.csv`} download>{t}.csv</a>)}</div>
          <p className="muted">Figures (PNG)</p>
          <div className="toggles">
            {res.report_figures.concat([res.explain.shap_image]).map((f: string) => <a key={f} className="pill" href={`results/${f}`} target="_blank">{f.split("/").pop()}</a>)}
          </div>
          <p className="muted">Full conclusion text</p>
          <p>{res.conclusion}</p>
        </>} />}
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
