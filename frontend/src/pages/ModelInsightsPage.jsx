import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Activity, ArrowUpRight, Award, CircleHelp, Database, Gauge, Layers3, Target } from 'lucide-react';
import MetricCard from '../components/MetricCard.jsx';
import SectionHeading from '../components/SectionHeading.jsx';
import { useSession } from '../context/SessionContext.jsx';

const percent = (value) => `${(Number(value) * 100).toFixed(4)}%`;

export default function ModelInsightsPage() {
  const { modelInfo } = useSession();
  const metrics = modelInfo?.test_metrics;
  const matrix = metrics?.confusion_matrix;
  const metricData = metrics ? [
    { name: 'Accuracy', value: metrics.accuracy * 100 },
    { name: 'Precision', value: metrics.precision * 100 },
    { name: 'Recall', value: metrics.recall * 100 },
    { name: 'F1-score', value: metrics.f1 * 100 },
    { name: 'ROC-AUC', value: metrics.roc_auc * 100 },
  ] : [];
  const support = metrics?.class_supports;
  const dataset = modelInfo?.dataset;
  return <div className="page-wrap">
    <SectionHeading eyebrow="MODEL PERFORMANCE / SAVED TEST RUN" title="Model insights" description="Held-out image-level results saved by the completed experiment. These values are displayed from the run artifact, not recalculated in the browser." action={<span className="exploratory-tag"><span/> EXPLORATORY RESULTS</span>} />
    <div className="notice notice-warning"><CircleHelp size={17}/><p><b>Interpret with care.</b> The model targets unverified dataset folder labels. Possible dataset/source confounds remain, and patient-level independence has not been established.</p></div>
    {!metrics ? <div className="card loading-card"><span className="spin-ring"/> Loading saved experiment metrics…</div> : <>
      <div className="metric-grid insights-metrics">
        <MetricCard label="Test accuracy" value={percent(metrics.accuracy)} detail={`${(support['0'] + support['1']).toLocaleString()} held-out images`} icon={Award} />
        <MetricCard label="Precision · Normal" value={percent(metrics.precision)} detail="Positive class = Normal (1)" icon={Target} delay={.04}/>
        <MetricCard label="Recall · Normal" value={percent(metrics.recall)} detail="Positive class = Normal (1)" icon={Activity} delay={.08}/>
        <MetricCard label="F1-score · Normal" value={percent(metrics.f1)} detail="At saved 0.50 threshold" icon={Gauge} delay={.12}/>
        <MetricCard label="ROC-AUC" value={percent(metrics.roc_auc)} detail="Saved test result" icon={ArrowUpRight} delay={.16}/>
      </div>
      <div className="insights-grid">
        <section className="chart-card card"><div className="card-heading"><span><Activity size={16}/> SAVED TEST METRICS</span><small>Higher is not proof of clinical performance</small></div><div className="chart-area"><ResponsiveContainer width="100%" height="100%"><BarChart data={metricData} margin={{ top: 12, right: 14, left: -15, bottom: 4 }}><CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--line)"/><XAxis dataKey="name" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={false} tickLine={false}/><YAxis domain={[0, 100]} tick={{ fill: 'var(--text-muted)', fontSize: 11 }} tickFormatter={(v) => `${v}%`} axisLine={false} tickLine={false}/><Tooltip formatter={(value) => [`${Number(value).toFixed(4)}%`, 'Saved metric']} contentStyle={{ borderRadius: 12, borderColor: 'var(--line)', background: 'var(--surface)' }}/><Bar dataKey="value" radius={[6, 6, 0, 0]}>{metricData.map((entry, i) => <Cell key={entry.name} fill={i === 4 ? '#7a8ba8' : '#2e9b9b'}/>)}</Bar></BarChart></ResponsiveContainer></div></section>
        <section className="matrix-card card"><div className="card-heading"><span><Layers3 size={16}/> CONFUSION MATRIX</span><small>Actual rows · predicted columns</small></div><div className="matrix-axis-label">PREDICTED CATEGORY</div><div className="matrix-table"><div className="matrix-corner"/><div className="matrix-col-label">Myopia</div><div className="matrix-col-label">Normal</div><div className="matrix-row-label">Myopia</div><div className="matrix-cell matrix-true">{matrix[0][0].toLocaleString()}<small>True negative</small></div><div className="matrix-cell matrix-error">{matrix[0][1].toLocaleString()}<small>False positive</small></div><div className="matrix-row-label">Normal</div><div className="matrix-cell matrix-error">{matrix[1][0].toLocaleString()}<small>False negative</small></div><div className="matrix-cell matrix-true">{matrix[1][1].toLocaleString()}<small>True positive</small></div></div><div className="matrix-foot">Class order: Myopia (0), Normal (1) · supports {support['0'].toLocaleString()} / {support['1'].toLocaleString()}</div></section>
      </div>
      <div className="model-detail-grid">
        <section className="card model-detail-card"><div className="detail-title"><span className="detail-icon"><Layers3 size={18}/></span><div><div className="eyebrow">TRANSFER LEARNING</div><h3>EfficientNetB0</h3></div></div><p>ImageNet-pretrained convolutional backbone with a task-specific binary classifier head: 128-unit ReLU dense layer, dropout 0.5 and 0.3, and a single sigmoid output.</p><div className="detail-pills"><span>ImageNet1K V1</span><span>224 × 224 RGB</span><span>Binary sigmoid</span></div></section>
        <section className="card model-detail-card"><div className="detail-title"><span className="detail-icon"><Database size={18}/></span><div><div className="eyebrow">DATASET SNAPSHOT</div><h3>{dataset?.image_count?.toLocaleString()} images</h3></div></div><div className="class-counts"><span>Myopia folder <b>{dataset?.class_counts?.Myopia?.toLocaleString()}</b></span><span>Normal folder <b>{dataset?.class_counts?.Normal?.toLocaleString()}</b></span></div><p>{dataset?.exact_duplicate_groups?.toLocaleString()} exact-hash duplicate groups were handled within partitions. These counts describe files, not patients.</p></section>
      </div>
      <section className="stage-card card"><div className="section-title-row"><div><div className="eyebrow">TRAINING APPROACH</div><h2>Two-stage transfer learning</h2></div><span className="saved-stage">Best checkpoint · {modelInfo.training.best_validation_stage.replace('_', ' ')} stage · epoch {modelInfo.training.best_validation_epoch}</span></div><div className="stage-grid"><article><div className="stage-number">01</div><div><h3>Train classifier head</h3><p>Backbone frozen · Adam · learning rate 0.001 · up to 20 epochs.</p></div><span className="stage-arrow">→</span></article><article><div className="stage-number stage-number-teal">02</div><div><h3>Fine-tune final blocks</h3><p>Configured final feature blocks unfrozen · learning rate 0.00001 · up to 10 epochs.</p></div><span className="stage-badge">VALIDATION SELECTED</span></article></div><p className="early-stop-note">Early stopping and best-checkpoint selection used validation loss only. The held-out test set was evaluated after model selection.</p></section>
      <div className="source-footnote">Source: completed run test_metrics.json · saved checkpoint selected at validation loss {Number(modelInfo.training.best_validation_value).toFixed(6)}. Exploratory results only.</div>
    </>}
  </div>;
}
