import { motion } from 'framer-motion';

export default function MetricCard({ label, value, detail, icon: Icon, delay = 0 }) {
  return <motion.article className="metric-card card" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay, duration: 0.28 }}>
    <div className="metric-card-top"><span>{label}</span>{Icon && <span className="metric-icon"><Icon size={17} /></span>}</div>
    <strong>{value}</strong>
    {detail && <small>{detail}</small>}
  </motion.article>;
}
