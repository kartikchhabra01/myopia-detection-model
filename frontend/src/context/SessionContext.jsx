import { createContext, useContext, useEffect, useMemo, useState } from 'react';
import { getHealth, getModelInfo } from '../services/api.js';

const SessionContext = createContext(null);

export function SessionProvider({ children }) {
  const [modelInfo, setModelInfo] = useState(null);
  const [health, setHealth] = useState(null);
  const [serviceError, setServiceError] = useState('');
  const [currentResult, setCurrentResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [analysisCount, setAnalysisCount] = useState(0);
  const [historyEnabled, setHistoryEnabled] = useState(true);
  const [darkMode, setDarkMode] = useState(false);

  useEffect(() => {
    let active = true;
    Promise.all([getHealth(), getModelInfo()])
      .then(([healthData, info]) => {
        if (!active) return;
        setHealth(healthData);
        setModelInfo(info);
        setServiceError('');
      })
      .catch((error) => {
        if (active) setServiceError(error?.response?.data?.detail || 'API unavailable. Start the backend to enable analysis.');
      });
    return () => { active = false; };
  }, []);

  const recordPrediction = (record) => {
    setAnalysisCount((count) => count + 1);
    if (currentResult?.imageUrl && currentResult.imageUrl !== record.imageUrl) {
      URL.revokeObjectURL(currentResult.imageUrl);
    }
    setCurrentResult(record);
    if (historyEnabled) {
      const summary = {
        predicted_class: record.predicted_class,
        confidence: record.confidence,
        timestamp: record.timestamp,
      };
      setHistory((items) => [summary, ...items].slice(0, 8));
    }
  };
  const clearHistory = () => setHistory([]);
  const value = useMemo(() => ({
    modelInfo, health, serviceError, currentResult, history, analysisCount,
    historyEnabled, setHistoryEnabled, darkMode, setDarkMode,
    recordPrediction, clearHistory,
  }), [modelInfo, health, serviceError, currentResult, history, analysisCount, historyEnabled, darkMode]);

  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

export function useSession() {
  const value = useContext(SessionContext);
  if (!value) throw new Error('useSession must be used inside SessionProvider');
  return value;
}
