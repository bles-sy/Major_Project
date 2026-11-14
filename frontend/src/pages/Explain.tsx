import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { OnThisPage, Section, TT, Takeaways, f3, pct } from "../lib";

const FEAT: Record<string, string> = {
  age: "Age", sex_male: "Sex (male)", temperature: "Temperature", pO2_saturation: "O₂ saturation",
  leukocyte_count: "White cells", neutrophil_count: "Neutrophils", lymphocyte_count: "Lymphocytes",
};
const SOURCES = [
  { k: "img", label: "X-ray", color: "#4aa8e0" },
  { k: "txt", label: "Doctor's notes", color: "#f2b45a" },
  { k: "tab", label: "Clinical numbers", color: "#f07c7c" },
];
const GALLERY_SHOWN = 6;
const WORDS_SHOWN = 8;

function Stack({ label, v }: { label: string; v: any }) {
  return (
    <div className="stack-row">
      <span>{label}</span>
      <div className="stack">
        {SOURCES.map((s) => (
          <span key={s.k} title={`${s.label}: ${pct(v[s.k])}`} style={{ width: `${v[s.k] * 100}%`, background: s.color }}>
            {v[s.k] >= 0.12 ? `${s.label} ${Math.round(v[s.k] * 100)}%` : ""}
          </span>
        ))}
      </div>
    </div>
  );
}

function Figure({ x }: { x: any }) {
  return (
    <figure>
      <img src={`results/${x.heatmap}`} alt={`Grad-CAM, true ${x.true}`} loading="lazy" />
      <figcaption>
        True: <span className={`pill ${x.true === "COVID-19" ? "covid" : "other"}`}>{x.true}</span><br />
        Image model P(COVID) {pct(x.p_covid_image_model)} · {x.license}
      </figcaption>
    </figure>
  );
}

export default function Explain({ res }: { res: any }) {
  const g = res.explain.gradcam;
  const lungFocused = g.heatmap_inside_lungs_pct - g.lung_area_pct > 10;
  const shap = res.explain.shap.map((r: any) => ({ ...r, label: FEAT[r.feature] ?? r.feature }));
  const rare = shap.filter((r: any) => r.known_in_pct < 50).map((r: any) => r.label.toLowerCase());
  const w = res.explain.words;
  const att = res.attention;
  const overall = att.all_three_available?.img != null ? att.all_three_available : Object.values(att.by_class)[0];
  const order = [...SOURCES].sort((a, b) => overall[b.k] - overall[a.k]);
  const top = order[0], low = order[order.length - 1];
  const lc = (s: string) => (s.startsWith("X-ray") ? s : s.toLowerCase());
  const quote = (xs: any[]) => xs.slice(0, 3).map((x) => `"${x.word}"`).join(", ");

  return (
    <>
      <div className="page-intro">
        <h2>Explainability: why did the AI decide that?</h2>
        <p className="lead">An answer alone is hard to trust. Here we check which source the AI relies on, where it looks on the X-ray, and which numbers and words push its decision.</p>
      </div>

      <Takeaways items={[
        { v: pct(overall[top.k]), t: `Weight given to the ${lc(top.label)}`, tone: "good",
          d: <>The source the AI relies on most. The {lc(low.label)} get only {pct(overall[low.k])}.</> },
        { v: shap[0].label, t: "Most important clinical number",
          d: <>Higher {shap[0].label.toLowerCase()} → {shap[0].higher_value_means}.</> },
        { v: `${g.heatmap_inside_lungs_pct}%`, t: "of the X-ray heatmap falls inside the lungs", tone: lungFocused ? "good" : "warn",
          d: lungFocused ? <>vs. {g.lung_area_pct}% by chance: the model looks at the lungs.</>
            : <>vs. {g.lung_area_pct}% by chance: the X-ray model is <b>not</b> clearly looking at the lungs.</> },
      ]} />
      <OnThisPage items={[
        { id: "trust", label: "Which source?" }, { id: "look", label: "Where it looks" },
        { id: "numbers", label: "Clinical numbers" }, { id: "words", label: "Words in notes" },
      ]} />

      <Section id="trust" n={1} q="Which source does the AI rely on?"
        answer={<>Mostly the <b>{lc(top.label)}</b> and the <b>{lc(order[1].label)}</b>. The {lc(low.label)} barely
          count ({pct(overall[low.k])} of the weight).</>}
        details={<>
          <p>
            The <b>attention fusion</b> model learns, for each patient, how much to trust each source. The bars show the average of
            those weights on held-out patients. It was trained with sources randomly hidden ("modality dropout"), so it learns to
            cope when one is missing.
          </p>
          <p className="muted">Hover over a bar segment to see its exact value.</p>
        </>}>
        {Object.entries(att.by_class).map(([cls, v]: any) => <Stack key={cls} label={`True ${cls}`} v={v} />)}
        {att.all_three_available?.img != null && <Stack label="Patients with all three sources" v={att.all_three_available} />}
        <div className="legend" style={{ marginTop: 10 }}>
          {SOURCES.map((s) => <span key={s.k}><span className="dot" style={{ background: s.color }} />{s.label}</span>)}
        </div>
      </Section>

      <Section id="look" n={2} q="Where does the AI look on the X-ray?"
        tone={lungFocused ? "good" : "warn"}
        answer={lungFocused
          ? <>Mostly inside the lungs, which is what we want.</>
          : <>Not clearly at the lungs. The heatmap lands inside the lungs about as often as random looking would. This may be why the
            X-ray is the weakest source, and why combining it with notes and numbers matters.</>}
        detailsLabel={`Show all ${g.gallery.length} heatmaps and how this was measured`}
        details={<>
          <p>
            Heatmaps are made with <b>Grad-CAM</b>: bright areas are the parts of the X-ray that pushed the image model's decision. Each
            X-ray was explained by a model that never saw it. "Inside the lungs" is measured with the lung mask; lung segmentation
            worked on {g.lung_crop_success_pct}% of the {g.n_images} X-rays.
          </p>
          <div className="gallery">{g.gallery.slice(GALLERY_SHOWN).map((x: any) => <Figure key={x.heatmap} x={x} />)}</div>
        </>}>
        <div className="duo" style={{ marginBottom: 16 }}>
          <div><div className={`v ${lungFocused ? "hi" : ""}`}>{g.heatmap_inside_lungs_pct}%</div><div className="l">of the heatmap is inside the lungs</div></div>
          <div><div className="v">{g.lung_area_pct}%</div><div className="l">expected by chance (share of the picture that is lung)</div></div>
        </div>
        <div className="gallery">{g.gallery.slice(0, GALLERY_SHOWN).map((x: any) => <Figure key={x.heatmap} x={x} />)}</div>
      </Section>

      <Section id="numbers" n={3} q="Which clinical numbers matter?"
        answer={<><b>{shap[0].label}</b> matters most, then <b>{shap[1]?.label.toLowerCase()}</b>.
          {rare.length > 0 && <> Lab values such as {rare.slice(0, 2).join(" and ")} are recorded for few patients, so read them with care.</>}</>}
        detailsLabel="Show what each number means and how often it is recorded"
        details={<>
          <div className="tbl-wrap"><table>
            <thead><tr><th>Feature</th><th>Higher value means</th><th>Recorded for</th></tr></thead>
            <tbody>{shap.map((r: any) => <tr key={r.feature}><td>{r.label}</td><td>{r.higher_value_means}</td><td>{r.known_in_pct}% of patients</td></tr>)}</tbody>
          </table></div>
          <p className="muted">
            Bars are mean |SHAP| values: the average size of each number's push on the clinical-numbers model. Whether a lab value was
            recorded at all can differ between groups, so a rarely recorded value can look important for the wrong reason.
          </p>
          {!import.meta.env.VITE_ARTIFACT && <a href={`results/${res.explain.shap_image}`} target="_blank">Open the full SHAP summary plot →</a>}
        </>}>
        <ResponsiveContainer width="100%" height={shap.length * 34 + 30}>
          <BarChart data={shap} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 8 }}>
            <CartesianGrid horizontal={false} />
            <XAxis type="number" />
            <YAxis type="category" dataKey="label" width={110} />
            <Tooltip content={<TT fmt={f3} />} cursor={{ fill: "var(--surface-2)" }} />
            <Bar isAnimationActive={false} dataKey="mean_abs_shap" name="Importance (mean |SHAP|)" fill="#f07c7c" radius={[0, 4, 4, 0]} barSize={16} />
          </BarChart>
        </ResponsiveContainer>
      </Section>

      <Section id="words" n={4} q="Which words in the doctor's notes push the decision?"
        answer={<>Words like {quote(w.covid)} point towards COVID-19; {quote(w.other)} point towards other pneumonia.</>}
        details={<p>
          From a simple, transparent bag-of-words model trained on the masked notes. Give-away words (COVID, germ names, dates…) were
          hidden before training, so they cannot appear here. Bar length = word weight, relative to the strongest word in each list.
        </p>}>
        <div className="words">
          {[["covid", "Towards COVID-19", "var(--covid)"], ["other", "Towards other pneumonia", "var(--other)"]].map(([k, t, c]) => (
            <div key={k}>
              <h3>{t}</h3>
              {w[k].slice(0, WORDS_SHOWN).map((x: any) => (
                <div className="meter" key={x.word} style={{ gridTemplateColumns: "130px 1fr 48px" }}>
                  <span>{x.word}</span>
                  <div className="bar"><span style={{ width: `${(x.weight / (w[k][0].weight || 1)) * 100}%`, background: c }} /></div>
                  <span className="n">{x.weight.toFixed(2)}</span>
                </div>
              ))}
            </div>
          ))}
        </div>
      </Section>
    </>
  );
}
