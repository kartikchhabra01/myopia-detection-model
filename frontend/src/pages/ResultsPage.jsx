import { ArrowLeft, Check, Download, Eye, FlaskConical, Printer, ShieldAlert } from 'lucide-react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import SectionHeading from '../components/SectionHeading.jsx';
import { useSession } from '../context/SessionContext.jsx';

export default function ResultsPage() {
  const { currentResult } = useSession();
  if (!currentResult) return <div className="page-wrap"><SectionHeading eyebrow="PREDICTION / RESULTS" title="Your result" description="No image has been analyzed during this session yet."/><div className="empty-card card"><div className="empty-icon"><Eye size={20}/></div><div><b>Nothing to show yet</b><p>Start an analysis to see the model's actual response.</p></div><Link className="button button-primary" to="/analysis">Analyze an image</Link></div></div>;
  const myopia = currentResult.predicted_class === 'Myopia';
  const report = () => window.print();
  return <div className="page-wrap result-page">
    <SectionHeading eyebrow="PREDICTION / RESULTS" title="Analysis result" description="An inference from the saved experiment checkpoint. Confidence is the model's output score, not clinical certainty." action={<Link className="button button-secondary" to="/analysis"><ArrowLeft size={15}/> New analysis</Link>} />
    <motion.div className="result-banner card" initial={{ opacity: 0, y: 9 }} animate={{ opacity: 1, y: 0 }}>
      <div className={`result-symbol ${myopia ? 'myopia-symbol' : 'normal-symbol'}`}>{myopia ? <Eye size={27}/> : <Check size={29}/>}</div>
      <div className="result-banner-copy"><span className="eyebrow">MODEL PREDICTION</span><h2>{currentResult.predicted_class}</h2><p>{myopia ? 'Predicted folder category: Myopia' : 'Predicted folder category: Normal'}</p></div>
      <div className="confidence-block"><span>MODEL CONFIDENCE</span><b>{(currentResult.confidence * 100).toFixed(2)}<small>%</small></b><div className="confidence-track"><i style={{ width: `${Math.max(0, Math.min(100, currentResult.confidence * 100))}%` }}/></div></div>
      <button type="button" className="button button-secondary print-button" onClick={report}><Printer size={16}/> Print / save report</button>
    </motion.div>
    <div className="result-detail-grid">
      <section className="result-image-card card"><div className="card-heading"><span><Eye size={16}/> INPUT IMAGE</span><small>{currentResult.filename}</small></div><div className="result-image-wrap"><img src={currentResult.imageUrl} alt="Analyzed fundus image"/></div><div className="result-image-caption"><Check size={14}/> Processed with evaluation preprocessing</div></section>
      <section className="result-facts card"><div className="eyebrow">ANALYSIS DETAILS</div><h3>Inference summary</h3><div className="fact-row"><span>Prediction class</span><b>{currentResult.predicted_class}</b></div><div className="fact-row"><span>Confidence score</span><b>{(currentResult.confidence * 100).toFixed(4)}%</b></div><div className="fact-row"><span>Probability · Normal</span><b>{Number(currentResult.probability_normal).toFixed(6)}</b></div><div className="fact-row"><span>Architecture</span><b>{currentResult.model}</b></div><div className="fact-row"><span>Compute device</span><b>{String(currentResult.device).toUpperCase()}</b></div><div className="fact-row"><span>Analysis time</span><b>{new Date(currentResult.timestamp).toLocaleString()}</b></div><div className="fact-row"><span>Image file</span><b className="truncate-value">{currentResult.filename}</b></div><div className="result-note"><FlaskConical size={16}/><p>The output maps to an unverified source folder convention; it is not a diagnosis.</p></div></section>
    </div>
    <div className="medical-disclaimer"><div><ShieldAlert size={21}/></div><section><b>This is an experimental AI research demonstration. It is not a medical diagnosis and must not be used to make healthcare decisions.</b><p>The model was evaluated using provisional folder-derived labels. Performance metrics have not been clinically validated and patient-level independence is unknown.</p></section></div>
    <div className="print-footer"><span>MYOVISION AI — Experimental research demonstration</span><span>Not a medical diagnosis</span></div>
  </div>;
}
