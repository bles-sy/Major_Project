import { Card, Stat, f3 } from "../lib";

const LABELS: Record<string, string> = {
  age: "Age", sex_male: "Sex", temperature: "Temperature", pO2_saturation: "Oxygen saturation",
  leukocyte_count: "White blood cells", neutrophil_count: "Neutrophils", lymphocyte_count: "Lymphocytes",
};

export default function HowItWorks({ res, go }: { res: any; go: (p: string) => void }) {
  const d = res.dataset;
  const covid = d.classes[0], other = d.classes[1];
  const best = res.best_fusion;
  const bestAuc = res.pooled[best]["ROC-AUC"];
  return (
    <>
      <div className="page-intro">
        <h2>The idea in one sentence</h2>
        <p>
          Doctors never decide from a single test. They look at the X-ray, read the notes and check the numbers.
          This project teaches an AI to do the same and tell <b>COVID-19 pneumonia</b> apart from <b>other pneumonia</b>{" "}
          (bacterial, other viral, fungal…). It then checks whether combining the sources beats using any one alone.
        </p>
      </div>

      <div className="grid g4">
        <Stat v={d.flow[d.flow.length - 1].images} l="chest X-rays used" />
        <Stat v={d.flow[d.flow.length - 1].patients} l="different patients" />
        <Stat v={`${covid.images} / ${other.images}`} l="COVID-19 / other pneumonia images" />
        <Stat v={f3(bestAuc.value)} l={`ROC-AUC of the best model (${best})`} />
      </div>

      <div className="section">
        <h2>How the system works</h2>
        <div className="card">
          <div className="flow">
            <div className="col">
              <div className="box"><b>Chest X-ray</b>front view (PA / AP)</div>
              <div className="box"><b>Doctor's notes</b>give-away words hidden</div>
              <div className="box"><b>Clinical numbers</b>age, sex, temperature, oxygen, blood counts</div>
            </div>
            <div className="arrow">→</div>
            <div className="col">
              <div className="box"><b>Lung crop</b>segmentation model cuts out the lungs</div>
              <div className="box"><b>Clean + mask</b>remove "COVID", germ names, dates…</div>
              <div className="box"><b>Fill gaps</b>missing values + "was missing" flags</div>
            </div>
            <div className="arrow">→</div>
            <div className="col">
              <div className="box"><b>DenseNet-121</b>pretrained on 200k+ X-rays</div>
              <div className="box"><b>Bio_ClinicalBERT</b>pretrained on clinical notes</div>
              <div className="box"><b>XGBoost</b>for the clinical numbers</div>
            </div>
            <div className="arrow">→</div>
            <div className="col">
              <div className="box hl"><b>Fusion</b>early · intermediate · late · attention</div>
              <div className="box hl"><b>Prediction + explanation</b>probability, heatmap, trust per source</div>
            </div>
          </div>
        </div>
      </div>

      <div className="section grid g2">
        <Card title="What we do, step by step">
          <ol className="steps">
            <li><span><b>Get real data.</b> Free public dataset of chest X-rays with notes and lab values.</span></li>
            <li><span><b>Stop cheating.</b> Hide words that reveal the answer and never use outcome columns. Every patient is either in training or in testing, never both.</span></li>
            <li><span><b>Focus on the lungs.</b> Crop each X-ray to the lungs so the AI cannot learn hospital logos or borders.</span></li>
            <li><span><b>Turn data into numbers</b> with pretrained "expert" models (saved once, the cache).</span></li>
            <li><span><b>Train 7 models.</b> X-ray only, notes only, numbers only, plus 4 ways of combining them.</span></li>
            <li><span><b>Test fairly.</b> 5-fold cross-validation by patient, with 95% confidence intervals and a statistical test.</span></li>
            <li><span><b>Explain.</b> Heatmaps on the X-ray, the most important numbers and words, and how much each source was trusted.</span></li>
            <li><span><b>Stress-test.</b> Remove notes or numbers, blur or add noise to the X-ray, and shuffle the labels as a cheating check.</span></li>
          </ol>
        </Card>
        <Card title="The four ways of combining (fusion)">
          <table>
            <tbody>
              {res.models.map((m: any) => (
                <tr key={m.key}>
                  <td><b>{m.name}</b><br /><span className="muted" style={{ whiteSpace: "normal" }}>{m.how}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>

      <div className="section callout good">
        <b>Leakage audit:</b> {res.leakage_audit.notes_with_giveaway_words_before} notes contained give-away words
        (COVID, SARS, PCR, germ names, 2020…). After masking: <b>{res.leakage_audit.notes_with_giveaway_words_after}</b>.
      </div>

      <details className="more card section">
        <summary>About the data: cleaning steps, pneumonia types and how often each piece of information exists</summary>
        <div className="more-body">
      <div className="grid g2">
        <Card title="Data cleaning" sub="How many images and patients survive each step">
          <div className="tbl-wrap">
            <table>
              <thead><tr><th>Step</th><th>Images</th><th>Patients</th></tr></thead>
              <tbody>{d.flow.map((r: any) => <tr key={r.step}><td>{r.step}</td><td>{r.images}</td><td>{r.patients}</td></tr>)}</tbody>
            </table>
          </div>
          <h3 style={{ marginTop: 16 }}>Types of pneumonia</h3>
          <div className="tbl-wrap">
            <table>
              <thead><tr><th>Type</th><th>Images</th></tr></thead>
              <tbody>{d.subtypes.map((r: any) => <tr key={r.subtype}><td>{r.subtype}</td><td>{r.images}</td></tr>)}</tbody>
            </table>
          </div>
        </Card>
        <Card title="How often each piece of information exists" sub="Missing data is common in real hospitals, so the system has to cope with it.">
          <div className="tbl-wrap">
            <table>
              <thead><tr><th>Information</th><th>COVID-19</th><th>Other</th></tr></thead>
              <tbody>{d.availability.map((r: any) => <tr key={r.feature}><td>{LABELS[r.feature] ?? r.feature}</td><td>{r.covid_pct}%</td><td>{r.other_pct}%</td></tr>)}</tbody>
            </table>
          </div>
        </Card>
      </div>
        </div>
      </details>

      <div className="section callout">
        <b>Next:</b> try the model on a patient it has never seen.{" "}
        <button className="ghost" onClick={() => go("try")}>Open "Try a patient" →</button>
      </div>
    </>
  );
}
