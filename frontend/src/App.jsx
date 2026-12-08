import { lazy, Suspense } from 'react';
import { Navigate, Route, Routes } from 'react-router-dom';
import AppLayout from './layouts/AppLayout.jsx';
import PageMotion from './components/PageMotion.jsx';
import { SessionProvider } from './context/SessionContext.jsx';

const OverviewPage = lazy(() => import('./pages/OverviewPage.jsx'));
const AnalysisPage = lazy(() => import('./pages/AnalysisPage.jsx'));
const ResultsPage = lazy(() => import('./pages/ResultsPage.jsx'));
const ModelInsightsPage = lazy(() => import('./pages/ModelInsightsPage.jsx'));
const ResearchPage = lazy(() => import('./pages/ResearchPage.jsx'));
const SettingsPage = lazy(() => import('./pages/SettingsPage.jsx'));

export default function App() {
  return <SessionProvider><Suspense fallback={<div className="page-wrap loading-card"><span className="spin-ring"/>Loading workspace…</div>}><Routes><Route element={<AppLayout/>}>
    <Route index element={<PageMotion><OverviewPage/></PageMotion>}/>
    <Route path="analysis" element={<PageMotion><AnalysisPage/></PageMotion>}/>
    <Route path="results" element={<PageMotion><ResultsPage/></PageMotion>}/>
    <Route path="insights" element={<PageMotion><ModelInsightsPage/></PageMotion>}/>
    <Route path="research" element={<PageMotion><ResearchPage/></PageMotion>}/>
    <Route path="settings" element={<PageMotion><SettingsPage/></PageMotion>}/>
    <Route path="*" element={<Navigate to="/" replace/>}/>
  </Route></Routes></Suspense></SessionProvider>;
}
