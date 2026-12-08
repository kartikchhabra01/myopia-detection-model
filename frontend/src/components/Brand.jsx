import { Eye } from 'lucide-react';

export default function Brand({ compact = false }) {
  return <div className={`brand-lockup ${compact ? 'brand-lockup-compact' : ''}`}>
    <span className="brand-mark"><Eye size={21} strokeWidth={2.1} /></span>
    {!compact && <span className="brand-name">MYOVISION<span>AI</span></span>}
  </div>;
}
