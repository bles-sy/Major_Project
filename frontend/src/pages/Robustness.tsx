import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, Legend, MODEL_COLORS, TT, f3 } from "../lib";

const FUSION_AND_IMAGE = ["Image only", "Early fusion", "Intermediate fusion", "Late fusion", "Attention fusion"];

export default function Robustness({ res }: { res: any }) {
  const [kind, setKind] = useState<"noise" | "blur">("noise");
  const scen: string[] = Array.from(new Set(res.missing_modality.map((r: any) => r.scenario)));
  const missData = scen.map((s) => {
    const row: any = { scenario: s };
    res.missing_modality.filter((r: any) => r.scenario === s).forEach((r: any) => { row[r.model] = r["ROC-AUC"]; });
    return row;
  });
  const levels: number[] = Array.from(new Set<number>(res.degradation.filter((r: any) => r.kind === kind || r.kind === "clean").map((r: any) => r.level))).sort((a, b) => a - b);
  const degData = levels.map((l) => {
    const row: any = { level: l };
    res.degradation.filter((r: any) => r.level === l && (r.kind === kind || r.kind === "clean")).forEach((r: any) => { row[r.model] = r["ROC-AUC"]; });
    return row;
  });
  const perm = res.permutation;
  const permMean = perm.shuffled_aucs.reduce((a: number, b: number) => a + b, 0) / perm.shuffled_aucs.length;

  return (
    <>
      <div className="page-intro">
        <h2>Robustness & honesty checks</h2>
        <p>Real hospitals have missing notes, missing lab tests and poor-quality X-rays. We break the inputs on purpose and watch what happens.</p>
      </div>

      <Card title="1. What if some information is missing?" sub="Information removed at test time only. ROC-AUC per model (higher = better, 0.5 = guessing).">
        <Legend names={FUSION_AND_IMAGE} />
        <ResponsiveContainer width="100%" height={320}>
          <BarChart data={missData} margin={{ top: 8, right: 12, bottom: 8, left: 0 }} barGap={2} barCategoryGap="18%">
            <CartesianGrid vertical={false} />
            <XAxis dataKey="scenario" interval={0} tick={{ fontSize: 11 }} />
            <YAxis domain={[0.4, 1]} tickCount={7} />
            <ReferenceLine y={0.5} stroke="var(--muted)" strokeDasharray="4 4" />
            <Tooltip content={<TT fmt={f3} />} cursor={{ fill: "var(--surface-2)" }} />
            {FUSION_AND_IMAGE.map((m) => <Bar isAnimationActive={false} key={m} dataKey={m} name={m} fill={MODEL_COLORS[m]} radius={[4, 4, 0, 0]} />)}
          </BarChart>
        </ResponsiveContainer>
        <small>Late and attention fusion are built to skip a missing source. Attention fusion was also trained with sources randomly hidden ("modality dropout").</small>
      </Card>

      <Card title="2. What if the X-ray quality is poor?" className="section" sub="The lung crop is degraded before it reaches the AI.">
        <div className="seg" style={{ marginBottom: 8 }}>
          <button className={kind === "noise" ? "on" : ""} onClick={() => setKind("noise")}>Noise</button>
          <button className={kind === "blur" ? "on" : ""} onClick={() => setKind("blur")}>Blur</button>
        </div>
        <Legend names={FUSION_AND_IMAGE} />
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={degData} margin={{ top: 8, right: 12, bottom: 20, left: 0 }}>
            <CartesianGrid />
            <XAxis dataKey="level" type="number" domain={["dataMin", "dataMax"]} ticks={levels}
              label={{ value: kind === "noise" ? "Noise level (std, 0 = clean)" : "Blur strength (sigma in pixels, 0 = clean)", position: "insideBottom", offset: -10 }} />
            <YAxis domain={[0.4, 1]} tickCount={7} />
            <Tooltip content={<TT fmt={f3} labelFmt={(l: number) => (l === 0 ? "Clean image" : `Level ${l}`)} />} />
            {FUSION_AND_IMAGE.map((m) => <Line key={m} dataKey={m} name={m} stroke={MODEL_COLORS[m]} strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />)}
          </LineChart>
        </ResponsiveContainer>
        <small>When the X-ray gets worse, fusion models can lean on the notes and numbers, so they should drop less than the image-only model.</small>
      </Card>

      {res.fair_subset && (
        <Card title="3. Fair test: only patients who have doctor's notes" className="section"
          sub={`Every "other pneumonia" case has notes, but some COVID-19 cases do not, so "are there notes?" alone hints at the answer. Here we score only the ${res.fair_subset.n_images} images that have notes (${res.fair_subset.n_covid} COVID-19, ${res.fair_subset.n_other} other), where that shortcut cannot help.`}>
          <div className="tbl-wrap"><table>
            <thead><tr><th>Model</th><th>ROC-AUC [95% CI]</th><th>Balanced accuracy</th><th>F1</th></tr></thead>
            <tbody>{res.fair_subset.rows.map((r: any) => (
              <tr key={r.model} className={r.model === res.fair_subset.best_fusion ? "best" : ""}>
                <td><span className="dot" style={{ background: MODEL_COLORS[r.model] }} />{r.model}</td>
                <td>{f3(r["ROC-AUC"])} <small>[{f3(r.lo)}–{f3(r.hi)}]</small></td><td>{f3(r["Balanced accuracy"])}</td><td>{f3(r.F1)}</td>
              </tr>
            ))}</tbody>
          </table></div>
          <small>
            {res.fair_subset.best_fusion} vs. image only on this subset: DeLong p = {res.fair_subset.vs_image.p < 0.001 ? "< 0.001" : f3(res.fair_subset.vs_image.p)},
            patient-bootstrap p = {f3(res.fair_subset.vs_image.patient_bootstrap_p)}.
          </small>
        </Card>
      )}

      <div className="section grid g2">
        <Card title="4. Cheating check: shuffled labels" sub="We scramble the answers and retrain. If the pipeline leaked the answer, the score would stay high.">
          <div className="grid g2">
            <div className="stat"><div className="v">{f3(perm.real_auc)}</div><div className="l">real labels ({perm.model})</div></div>
            <div className="stat"><div className="v">{f3(permMean)}</div><div className="l">shuffled labels (mean of {perm.shuffled_aucs.length} runs)</div></div>
          </div>
          <p style={{ marginTop: 10 }}>
            {Math.abs(permMean - 0.5) < 0.08
              ? <>Shuffled-label performance is close to <b>0.5 (chance)</b>, so the pipeline is not leaking the answer.</>
              : <>Shuffled-label performance is not close to 0.5. Investigate before trusting the results.</>}
          </p>
          <small>Individual runs: {perm.shuffled_aucs.map((v: number) => f3(v)).join(", ")}</small>
        </Card>

        <Card title="5. Class imbalance" sub={`There are far more COVID-19 X-rays than other pneumonia. Class weights stop the model from just saying "COVID" every time.`}>
          <div className="tbl-wrap"><table>
            <thead><tr><th>Setting</th><th>Recall</th><th>Specificity</th><th>Bal. acc.</th><th>ROC-AUC</th></tr></thead>
            <tbody>{res.imbalance.map((r: any) => (
              <tr key={r.setting}><td className="wrap">{r.setting}</td><td>{f3(r.Recall)}</td><td>{f3(r.Specificity)}</td><td>{f3(r["Balanced accuracy"])}</td><td>{f3(r["ROC-AUC"])}</td></tr>
            ))}</tbody>
          </table></div>
          <small>Specificity = how often "other pneumonia" is correctly recognised, which is the minority class.</small>
        </Card>
      </div>
    </>
  );
}
