import { Card } from "../lib";

export default function Limitations({ res }: { res: any }) {
  const d = res.dataset;
  const last = d.flow[d.flow.length - 1];
  return (
    <>
      <div className="page-intro">
        <h2>Limitations & future work</h2>
        <p>Being honest about weaknesses is part of good research. Reviewers look for this.</p>
      </div>
      <div className="grid g2">
        <Card title="Limitations">
          <ul>
            <li><b>Small dataset:</b> {last.images} X-rays from {last.patients} patients. Results carry wide confidence intervals, which we report.</li>
            <li><b>Class imbalance:</b> {d.classes[0].images} COVID-19 vs. {d.classes[1].images} other pneumonia images. We use class weights and report balanced accuracy and specificity.</li>
            <li><b>Sparse lab values:</b> temperature, oxygen and blood counts are missing for most patients, and how often they are recorded differs between groups. That can act as a hidden shortcut.</li>
            <li><b>Mixed image sources:</b> images come from papers and websites (different hospitals, formats and quality). Lung cropping and Grad-CAM reduce this, but cannot fully remove "source" shortcuts.</li>
            <li><b>Notes are written after the fact:</b> case-report notes may contain wording typical of 2020 COVID reports even after masking. The bag-of-words panel shows which words the model uses.</li>
            <li><b>Several images per patient:</b> handled by patient-grouped splits and patient-level bootstrap. DeLong p-values assume independent images, so they are slightly optimistic.</li>
            <li><b>"Is the information present?" can be a shortcut:</b> every non-COVID case has notes, but about 20% of COVID-19 cases do not, and lab values were recorded almost only for COVID-19 cases. We removed explicit "present" flags from the fusion inputs and report a fair subset (patients with notes) on the Robustness page.</li>
            <li><b>The X-ray model is the weakest link:</b> its Grad-CAM heatmaps are not clearly lung-focused, and its accuracy collapses with even mild image noise. Fusion with notes softens this, but a fine-tuned image model is needed.</li>
            <li><b>Pretrained encoders are frozen,</b> not fine-tuned. That is safer for a small dataset but may leave some accuracy on the table.</li>
            <li><b>No external test set:</b> all results are cross-validated on one collection.</li>
          </ul>
        </Card>
        <Card title="Future work">
          <ul>
            <li><b>MIMIC-IV + MIMIC-CXR + MIMIC-IV-ED</b> (credentialed PhysioNet access): pneumonia vs. no pneumonia using ICD codes, emergency-room vital signs, full lab panels and chief complaints. The code has a swappable data loader (<code>pipeline/data.py</code>), so only the loader needs replacing.</li>
            <li><b>External validation</b> on another hospital's X-rays (e.g. the COVID-19 Radiography Database) to test generalisation.</li>
            <li><b>Fine-tuning</b> the X-ray and text encoders end to end with a larger dataset.</li>
            <li><b>Early severity prediction:</b> predict ICU admission or oxygen need from the first X-ray.</li>
            <li><b>Prospective evaluation</b> with clinicians and timestamps, so only information available at admission is used.</li>
          </ul>
          <div className="callout warn" style={{ marginTop: 12 }}>
            <b>Not for clinical use.</b> This is an academic research prototype, not a medical device.
          </div>
        </Card>
      </div>
      <Card title="Reproducibility" className="section">
        <ul>
          <li>Generated {res.meta.generated} · seed {res.meta.seed} · {res.meta.n_folds}-fold patient-grouped CV · {res.meta.n_bootstrap} bootstrap resamples.</li>
          <li>Image encoder: {res.meta.image_encoder}. Text encoder: {res.meta.text_encoder}. All hyperparameters fixed in <code>backend/config.py</code>, never tuned on test folds.</li>
          <li>Dataset: <a href={res.meta.dataset_url} target="_blank">{res.meta.dataset}</a>. Cohen J.P. et al., "COVID-19 Image Data Collection: Prospective Predictions Are the Future", arXiv:2006.11988.</li>
          <li>Rerun everything: <code>python run_pipeline.py</code> (features are cached after the first run).</li>
        </ul>
      </Card>
    </>
  );
}
