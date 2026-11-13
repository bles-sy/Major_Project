import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Legend, MODEL_COLORS, OnThisPage, Section, Seg, TT, Takeaways, f3, pval } from "../lib";

const FUSION_AND_IMAGE = ["Image only", "Early fusion", "Intermediate fusion", "Late fusion", "Attention fusion"];

export default function Robustness({ res }: { res: any }) {
  const best: string = res.best_fusion;
  const KEY = ["Image only", best];
  const [kind, setKind] = useState<"noise" | "blur">("noise");
  const [missAll, setMissAll] = useState<"key" | "all">("key");
  const [degAll, setDegAll] = useState<"key" | "all">("key");
  const missModels = missAll === "all" ? FUSION_AND_IMAGE : KEY;
  const degModels = degAll === "all" ? FUSION_AND_IMAGE : KEY;

  // missing information
  const scen: string[] = Array.from(new Set(res.missing_modality.map((r: any) => r.scenario)));
  const mm = (s: string, m: string) => res.missing_modality.find((r: any) => r.scenario === s && r.model === m)?.["ROC-AUC"];
  const missData = scen.map((s) => {
    const row: any = { scenario: s };
    res.missing_modality.filter((r: any) => r.scenario === s).forEach((r: any) => { row[r.model] = r["ROC-AUC"]; });
    return row;
  });
  const bestFull = mm(scen[0], best);
  const bestWorst = scen.slice(1).map((s) => ({ s, v: mm(s, best) })).filter((x) => x.v != null).sort((a, b) => a.v - b.v)[0];

  // image quality
  const deg = res.degradation;
  const dv = (k: string, l: number, m: string) => deg.find((r: any) => r.kind === k && r.level === l && r.model === m)?.["ROC-AUC"];
  const levels: number[] = Array.from(new Set<number>(deg.filter((r: any) => r.kind === kind || r.kind === "clean").map((r: any) => r.level))).sort((a, b) => a - b);
  const degData = levels.map((l) => {
    const row: any = { level: l };
    deg.filter((r: any) => r.level === l && (r.kind === kind || r.kind === "clean")).forEach((r: any) => { row[r.model] = r["ROC-AUC"]; });
    return row;
  });
  const noiseLvl = Math.min(...deg.filter((r: any) => r.kind === "noise").map((r: any) => r.level));
  const imgNoisy = dv("noise", noiseLvl, "Image only"), bestNoisy = dv("noise", noiseLvl, best);

  // checks
  const perm = res.permutation;
  const permMean = perm.shuffled_aucs.reduce((a: number, b: number) => a + b, 0) / perm.shuffled_aucs.length;
  const noLeak = Math.abs(permMean - 0.5) < 0.08;
  const fair = res.fair_subset;
  const fairRow = (m: string) => fair?.rows.find((r: any) => r.model === m);
  const withW = res.imbalance.find((r: any) => /with class/i.test(r.setting) && !/without/i.test(r.setting));
  const withoutW = res.imbalance.find((r: any) => /without/i.test(r.setting));

  const keyToggle = (v: "key" | "all", set: (x: "key" | "all") => void) => (
    <Seg value={v} set={set} options={[["key", `X-ray only vs. ${best}`], ["all", "All fusion models"]]} />
  );

  return (
    <>
      <div className="page-intro">
        <h2>Robustness & honesty checks</h2>
        <p className="lead">Real hospitals have missing notes, missing lab tests and poor X-rays. We break the inputs on purpose and check that the results are not a trick of the data.</p>
      </div>

      <Takeaways items={[
        bestNoisy != null && { v: f3(bestNoisy), t: `${best} on a noisy X-ray`, tone: "good",
          d: <>The X-ray-only model drops to {f3(imgNoisy)}, which is guessing (0.5).</> },
        bestWorst && { v: f3(bestWorst.v), t: `${best} in the worst missing-data case`, tone: bestWorst.v > 0.75 ? "good" : "warn",
          d: <>"{bestWorst.s}", down from {f3(bestFull)} with everything available.</> },
        { v: f3(permMean), t: "Score when the labels are shuffled", tone: noLeak ? "good" : "warn",
          d: noLeak ? "About chance (0.5), so the pipeline is not leaking the answer." : "Not close to chance. Investigate before trusting the results." },
      ].filter(Boolean) as any[]} />
      <OnThisPage items={[
        { id: "missing", label: "Missing information" }, { id: "quality", label: "Poor X-rays" },
        ...(fair ? [{ id: "fair", label: "Fair test" }] : []), { id: "cheat", label: "Cheating check" }, { id: "imbalance", label: "Class imbalance" },
      ]} />

      <Section id="missing" n={1} q="What if some information is missing?"
        tone={bestWorst && bestWorst.v > 0.75 ? "good" : "warn"}
        answer={bestWorst && <>{best} keeps working: even in the worst case ("{bestWorst.s}") it scores {f3(bestWorst.v)}, against {f3(bestFull)} with everything.</>}
        details={<>
          <p>
            Information is removed at test time only. Late and attention fusion are built to skip a missing source; attention fusion
            was also trained with sources randomly hidden ("modality dropout"). Score = ROC-AUC (0.5 = guessing, dashed line).
          </p>
          <div className="tbl-wrap"><table>
            <thead><tr><th>Scenario</th>{FUSION_AND_IMAGE.map((m) => <th key={m}>{m}</th>)}</tr></thead>
            <tbody>{missData.map((r) => (
              <tr key={r.scenario}><td>{r.scenario}</td>{FUSION_AND_IMAGE.map((m) => <td key={m}>{f3(r[m])}</td>)}</tr>
            ))}</tbody>
          </table></div>
        </>}>
        <div className="chart-top"><Legend names={missModels} />{keyToggle(missAll, setMissAll)}</div>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={missData} margin={{ top: 8, right: 12, bottom: 8, left: 0 }} barGap={2} barCategoryGap="22%">
            <CartesianGrid vertical={false} />
            <XAxis dataKey="scenario" interval={0} tick={{ fontSize: 11 }} />
            <YAxis domain={[0.4, 1]} tickCount={7} />
            <ReferenceLine y={0.5} stroke="var(--muted)" strokeDasharray="4 4" />
            <Tooltip content={<TT fmt={f3} />} cursor={{ fill: "var(--surface-2)" }} />
            {missModels.map((m) => <Bar isAnimationActive={false} key={m} dataKey={m} name={m} fill={MODEL_COLORS[m]} radius={[4, 4, 0, 0]} />)}
          </BarChart>
        </ResponsiveContainer>
      </Section>

      <Section id="quality" n={2} q="What if the X-ray quality is poor?"
        answer={bestNoisy != null && <>Even light noise makes the X-ray-only model guess ({f3(imgNoisy)}). {best} leans on the notes and numbers and holds at {f3(bestNoisy)}. Blur hurts much less.</>}
        details={<p>
          The lung crop is degraded before it reaches the AI. Noise = random pixel noise (standard deviation on a 0–1 scale); blur = Gaussian
          blur (sigma in pixels). Level 0 is the clean image. That the X-ray model collapses with mild noise is listed as a limitation.
        </p>}>
        <div className="chart-top">
          <Seg value={kind} set={setKind} options={[["noise", "Noise"], ["blur", "Blur"]]} />
          {keyToggle(degAll, setDegAll)}
        </div>
        <Legend names={degModels} />
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={degData} margin={{ top: 8, right: 12, bottom: 20, left: 0 }}>
            <CartesianGrid />
            <XAxis dataKey="level" type="number" domain={["dataMin", "dataMax"]} ticks={levels}
              label={{ value: kind === "noise" ? "Noise level (0 = clean)" : "Blur strength (0 = clean)", position: "insideBottom", offset: -10 }} />
            <YAxis domain={[0.4, 1]} tickCount={7} />
            <ReferenceLine y={0.5} stroke="var(--muted)" strokeDasharray="4 4" />
            <Tooltip content={<TT fmt={f3} labelFmt={(l: number) => (l === 0 ? "Clean image" : `Level ${l}`)} />} />
            {degModels.map((m) => <Line key={m} dataKey={m} name={m} stroke={MODEL_COLORS[m]} strokeWidth={m === best ? 3 : 2} dot={{ r: 4 }} isAnimationActive={false} />)}
          </LineChart>
        </ResponsiveContainer>
      </Section>

      {fair && (
        <Section id="fair" n={3} q="Is it just using &quot;are there notes?&quot; as a shortcut?"
          answer={<>No. On the {fair.n_images} images that all have notes, where that shortcut cannot help, {best} still clearly beats the X-ray alone.</>}
          details={<>
            <p>
              Every "other pneumonia" case has notes, but some COVID-19 cases do not, so "are there notes?" alone hints at the answer.
              Here only images with notes are scored ({fair.n_covid} COVID-19, {fair.n_other} other).
            </p>
            <div className="tbl-wrap"><table>
              <thead><tr><th>Model</th><th>ROC-AUC [95% CI]</th><th>Balanced accuracy</th><th>F1</th></tr></thead>
              <tbody>{fair.rows.map((r: any) => (
                <tr key={r.model} className={r.model === fair.best_fusion ? "best" : ""}>
                  <td><span className="dot" style={{ background: MODEL_COLORS[r.model] }} />{r.model}</td>
                  <td>{f3(r["ROC-AUC"])} <small>[{f3(r.lo)}–{f3(r.hi)}]</small></td><td>{f3(r["Balanced accuracy"])}</td><td>{f3(r.F1)}</td>
                </tr>
              ))}</tbody>
            </table></div>
            <small>{fair.best_fusion} vs. image only: DeLong p = {pval(fair.vs_image.p)}, patient-bootstrap p = {f3(fair.vs_image.patient_bootstrap_p)}.</small>
          </>}>
          <div className="duo">
            <div><div className="v hi">{f3(fairRow(fair.best_fusion)?.["ROC-AUC"])}</div><div className="l">{fair.best_fusion}</div></div>
            <div><div className="v">{f3(fairRow("Image only")?.["ROC-AUC"])}</div><div className="l">X-ray only</div></div>
            {fairRow("Text only") && <div><div className="v">{f3(fairRow("Text only")["ROC-AUC"])}</div><div className="l">Notes only</div></div>}
          </div>
        </Section>
      )}

      <Section id="cheat" n={fair ? 4 : 3} q="Could the pipeline be secretly leaking the answer?"
        tone={noLeak ? "good" : "warn"}
        answer={noLeak ? <>No. With the labels scrambled, the model scores about chance, as it should.</> : <>Possibly: shuffled-label scores are not near chance.</>}
        details={<>
          <p>We randomly shuffle the diagnoses, retrain {perm.model} from scratch and score it again, {perm.shuffled_aucs.length} times. If the
            pipeline leaked the answer through the features, the score would stay high.</p>
          <small>Individual runs: {perm.shuffled_aucs.map((v: number) => f3(v)).join(", ")}</small>
        </>}>
        <div className="duo">
          <div><div className="v hi">{f3(perm.real_auc)}</div><div className="l">real labels ({perm.model})</div></div>
          <div><div className="v">{f3(permMean)}</div><div className="l">shuffled labels (average of {perm.shuffled_aucs.length} runs)</div></div>
          <div><div className="v">0.500</div><div className="l">pure chance</div></div>
        </div>
      </Section>

      {withW && withoutW && (
        <Section id="imbalance" n={fair ? 5 : 4} q="Does it just say &quot;COVID-19&quot; because most cases are COVID-19?"
          answer={<>Class weights stop that: they raise specificity (other pneumonia recognised) from {f3(withoutW.Specificity)} to{" "}
            {f3(withW.Specificity)}, for a small drop in recall ({f3(withoutW.Recall)} → {f3(withW.Recall)}).</>}
          details={<p>
            There are far more COVID-19 X-rays than other pneumonia. Without correction a model can score well just by favouring the
            majority. Class weights make each "other pneumonia" case count more during training. Shown for {withW.setting.replace(/\s+with(out)?\b.*$/i, "")}.
          </p>}>
          <div className="tbl-wrap"><table>
            <thead><tr><th>Setting</th><th>Recall</th><th>Specificity</th><th>Bal. acc.</th><th>ROC-AUC</th></tr></thead>
            <tbody>{res.imbalance.map((r: any) => (
              <tr key={r.setting} className={r === withW ? "best" : ""}><td className="wrap">{r.setting}</td><td>{f3(r.Recall)}</td><td>{f3(r.Specificity)}</td><td>{f3(r["Balanced accuracy"])}</td><td>{f3(r["ROC-AUC"])}</td></tr>
            ))}</tbody>
          </table></div>
        </Section>
      )}
    </>
  );
}
