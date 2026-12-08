import { motion } from 'framer-motion';
import { useLocation } from 'react-router-dom';

export default function PageMotion({ children }) {
  const location = useLocation();
  return <motion.main
    key={location.pathname}
    className="page-content"
    initial={{ opacity: 0, y: 9 }}
    animate={{ opacity: 1, y: 0 }}
    transition={{ duration: 0.24, ease: 'easeOut' }}
  >{children}</motion.main>;
}
