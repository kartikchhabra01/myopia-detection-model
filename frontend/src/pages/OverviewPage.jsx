import { ArrowRight, Activity, FileImage, Fingerprint, FlaskConical, Image, Layers3, Sparkles } from 'lucide-react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { useSession } from '../context/SessionContext.jsx';
import MetricCard from '../components/MetricCard.jsx';
import SectionHeading from '../components/SectionHeading.jsx';

const shortcuts = [
  { to: '/analysis', icon: FileImage, title: 'Analyze an image', text: 'Run one image through the saved research model.' },
  { to: '/insights', icon: Activity, title: 'Explore model results', text: 'Review the saved held-out evaluation metrics.' },
  { to: '/research', icon: FlaskConical, title: 'Read the methodology', text: 'See the study scope, process and limitations.' },
];

export default function OverviewPage() {
  const { modelInfo, health, serviceError, analysisCount, history, historyEnabled } = useSession();
  const datasetCount = modelInfo?.dataset?.image_count?.toLocaleString() || '—';
  return <div className="page-wrap">
    <SectionHeading eyebrow="RESEARCH CONSOLE / OVERVIEW" title="Retinal image research, made approachable." description="An interactive demonstration of the completed EfficientNetB0 image-classification experiment." />
    {serviceError && <div className="notice notice-error"><span>{serviceError}</span><small>Start the API using the README instructions, then refresh.</small></div>}
    <motion.section className="hero-panel" initial={{ opacity: 0, scale: .99 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: .3 }}>
      <div className="hero-copy"><div className="hero-kicker"><Sparkles size={15} /> MODEL DEMONSTRATION</div><h2>Explore an image-level<br /><span>classification workflow.</span></h2><p>Upload a single JPG, JPEG or PNG to see the saved model's output. Every prediction is experimental and based on unverified folder-derived labels.</p><Link className="button button-primary" to="/analysis">Start new analysis <ArrowRight size={17} /></Link></div>
      <div className="hero-visual" aria-hidden="true"><div className="orbit orbit-one"/><div className="orbit orbit-two"/><div className="retina-glow"><div className="retina-disc"/><div className="retina-vessel vessel-a"/><div className="retina-vessel vessel-b"/><div className="retina-vessel vessel-c"/><div className="retina-vessel vessel-d"/><div className="retina-center"/></div><div className="visual-tag tag-top"><span className="tag-dot"/> EfficientNetB0</div><div className="visual-tag tag-bottom"><Layers3 size={15}/> 224 × 224 RGB</div></div>
    </motion.section>
    <div className="metric-grid overview-metrics">
      <MetricCard label="Analyses this session" value={analysisCount} detail="Counter resets when this app session ends" icon={Image} />
      <MetricCard label="Model architecture" value="EfficientNetB0" detail="ImageNet transfer learning" icon={Layers3} delay={.05} />
      <MetricCard label="Model status" value={health?.model_loaded ? 'Ready' : 'Checking'} detail={health?.device ? `Accelerator: ${health.device.toUpperCase()}` : 'Local API connection'} icon={Activity} delay={.1} />
      <MetricCard label="Audited image collection" value={datasetCount} detail="Source count; folder labels unverified" icon={Fingerprint} delay={.15} />
    </div>
    <section className="content-section"><div className="section-title-row"><div><div className="eyebrow">QUICK ACCESS</div><h2>Choose your next step</h2></div><Link className="text-link" to="/research">Project overview <ArrowRight size={15}/></Link></div>
      <div className="shortcut-grid">{shortcuts.map(({ to, icon: Icon, title, text }, i) => <Link to={to} key={to} className="shortcut-card card" style={{ animationDelay: `${i * 70}ms` }}><span className="shortcut-icon"><Icon size={19}/></span><span><b>{title}</b><small>{text}</small></span><ArrowRight className="shortcut-arrow" size={17}/></Link>)}</div>
    </section>
    <section className="content-section recent-section"><div className="section-title-row"><div><div className="eyebrow">SESSION ACTIVITY</div><h2>Recent analyses</h2></div><Link className="text-link" to="/settings">Privacy controls <ArrowRight size={15}/></Link></div>
      {!historyEnabled || history.length === 0 ? <div className="empty-card card"><div className="empty-icon"><Image size={20}/></div><div><b>{historyEnabled ? 'Your session is ready' : 'Session history is paused'}</b><p>{historyEnabled ? 'Completed analyses can appear here until you close or clear this session.' : 'New results will not be added to the recent-analyses list.'}</p></div><Link to="/analysis" className="text-link">Start analysis <ArrowRight size={15}/></Link></div> : <div className="recent-list card">{history.slice(0, 4).map((item, i) => <div className="recent-row" key={`${item.timestamp}-${i}`}><span className="recent-thumb"><FileImage size={16}/></span><span className="recent-name"><b>Retinal image</b><small>{new Date(item.timestamp).toLocaleString()}</small></span><span className={`result-chip ${item.predicted_class === 'Myopia' ? 'chip-blue' : 'chip-teal'}`}>{item.predicted_class}</span><span className="recent-confidence">{(item.confidence * 100).toFixed(2)}%</span></div>)}</div>}
    </section>
    <div className="disclaimer-strip"><span className="disclaimer-icon"><FlaskConical size={17}/></span><div><b>Research demonstration only</b><p>Predictions reflect dataset-folder categories that have not been clinically validated. They are not medical advice.</p></div></div>
  </div>;
}
