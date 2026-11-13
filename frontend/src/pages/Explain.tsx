import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, Meter, Stat, TT, f3, pct } from "../lib";

const FEAT: Record<string, string> = {
  age: "Age", sex_male: "Sex (male)", temperature: "Temperature", pO2_saturation: "O₂ saturation",
  leukocyte_count: "White cells", neutrophil_count: "Neutrophils", lymphocyte_count: "Lymphocytes",
};

export default function Explain({ res }: { res: any }) {
  const g = res.explain.gradcam;
  const shap = res.explain.shap.map((r: any) => ({ ...r, label: FEAT[r.feature] ?? r.feature }));
  const w = res.explain.words;
  const att = res.attention;
  return (
    <>
      <div className="page-intro">
        <h2>Explainability: why did the AI decide that?</h2>
        <p>A model that only gives an answer is hard to trust. Here we check where it looks, which numbers and words matter, and which source it relies on.</p>
      </div>

      <div className="grid g3">
        <Stat v={`${g.heatmap_inside_lungs_pct}%`} l="of the X-ray heatmap falls inside the lungs" />
        <Stat v={`${g.lung_area_pct}%`} l="of the cropped picture is lung (what random looking would give)" />
        <Stat v={`${g.lung_crop_success_pct}%`} l="of X-rays where lung segmentation worked" />
      </div>

      <div className={`callout ${g.heatmap_inside_lungs_pct - g.lung_area_pct > 10 ? "good" : "warn"}`} style={{ marginTop: 16 }}>
        {g.heatmap_inside_lungs_pct - g.lung_area_pct > 10 ? (
          <><b>The image model mostly looks inside the lungs:</b> {g.heatmap_inside_lungs_pct}% of the heatmap vs. {g.lung_area_pct}% expected by chance.</>
        ) : (
          <><b>Honest finding:</b> the heatmap falls inside the lungs {g.heatmap_inside_lungs_pct}% of the time, about what random looking
            would give ({g.lung_area_pct}%). The X-ray model is not clearly focusing on the lungs, which may explain why it is the weakest
            source and is sensitive to noise. This is why combining it with notes and clinical numbers matters, and why we list it as a limitation.</>
        )}
      </div>

      <Card title="Grad-CAM heatmaps on held-out X-rays" className="section"
        sub="Bright = regions that pushed the image model's decision. Each X-ray was explained by a model that never saw it.">
        <div className="gallery">
          {g.gallery.map((x: any) => (
            <figure key={x.heatmap}>
              <img src={`/results/${x.heatmap}`} alt={`Grad-CAM, true ${x.true}`} />
              <figcaption>
                True: <span className={`pill ${x.true === "COVID-19" ? "covid" : "other"}`}>{x.true}</span><br />
                Image model P(COVID) {pct(x.p_covid_image_model)} · {x.license}
              </figcaption>
            </figure>
          ))}
        </div>
      </Card>

      <div className="section grid g2">
        <Card title="Which clinical numbers mattered (SHAP)" sub="Average impact on the tabular model's decision. Bigger = more important.">
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={shap} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 24 }}>
              <CartesianGrid horizontal={false} />
              <XAxis type="number" />
              <YAxis type="category" dataKey="label" width={110} />
              <Tooltip content={<TT fmt={f3} />} cursor={{ fill: "var(--surface-2)" }} />
              <Bar isAnimationActive={false} dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#009E73" radius={[0, 4, 4, 0]} barSize={16} />
            </BarChart>
          </ResponsiveContainer>
          <div className="tbl-wrap"><table>
            <thead><tr><th>Feature</th><th>Higher value means</th><th>Known in</th></tr></thead>
            <tbody>{shap.map((r: any) => <tr key={r.feature}><td>{r.label}</td><td>{r.higher_value_means}</td><td>{r.known_in_pct}%</td></tr>)}</tbody>
          </table></div>
          <p className="muted" style={{ marginTop: 8 }}>
            Caution: lab values are often missing, and whether a value was recorded can differ between groups. Read SHAP together with the "Known in" column.
          </p>
          <a href={`/results/${res.explain.shap_image}`} target="_blank">Open the full SHAP summary plot →</a>
        </Card>

        <Card title="How much each source was trusted (attention fusion)" sub="Average attention weight per modality, on held-out patients">
          {Object.entries(att.by_class).map(([cls, v]: any) => (
            <div key={cls} style={{ marginBottom: 12 }}>
              <b>{cls}</b>
              <Meter label="X-ray" value={v.img} color="#0072B2" />
              <Meter label="Doctor's notes" value={v.txt} color="#E69F00" />
              <Meter label="Clinical numbers" value={v.tab} color="#009E73" />
            </div>
          ))}
          {att.all_three_available?.img != null && (
            <div>
              <b>Patients with all three sources available</b>
              <Meter label="X-ray" value={att.all_three_available.img} color="#0072B2" />
              <Meter label="Doctor's notes" value={att.all_three_available.txt} color="#E69F00" />
              <Meter label="Clinical numbers" value={att.all_three_available.tab} color="#009E73" />
            </div>
          )}
        </Card>
      </div>

      <Card title="Words in the doctor's notes that pushed the decision" className="section"
        sub="From a transparent bag-of-words model trained on the masked notes. Give-away words (COVID, germ names, dates…) were already hidden.">
        <div className="words">
          {[["covid", "Towards COVID-19", "var(--covid)"], ["other", "Towards other pneumonia", "var(--other)"]].map(([k, t, c]) => (
            <div key={k}>
              <h3>{t}</h3>
              {w[k].map((x: any) => {
                const max = w[k][0].weight || 1;
                return (
                  <div className="meter" key={x.word} style={{ gridTemplateColumns: "150px 1fr 48px" }}>
                    <span>{x.word}</span>
                    <div className="bar"><span style={{ width: `${(x.weight / max) * 100}%`, background: c }} /></div>
                    <span className="n">{x.weight.toFixed(2)}</span>
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </Card>
    </>
  );
}
