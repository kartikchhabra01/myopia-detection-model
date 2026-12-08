import { NavLink, Outlet, useLocation } from 'react-router-dom';
import { Activity, BarChart3, BookOpenText, ChevronRight, FileImage, FlaskConical, LayoutDashboard, Settings, ShieldCheck } from 'lucide-react';
import { useSession } from '../context/SessionContext.jsx';
import Brand from '../components/Brand.jsx';

const links = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/analysis', label: 'Image Analysis', icon: FileImage },
  { to: '/results', label: 'Results', icon: BarChart3 },
  { to: '/insights', label: 'Model Insights', icon: Activity },
  { to: '/research', label: 'Research', icon: BookOpenText },
  { to: '/settings', label: 'Settings', icon: Settings },
];

function routeTitle(pathname) {
  return links.find((link) => link.to === pathname)?.label || 'Research workspace';
}

export default function AppLayout() {
  const location = useLocation();
  const { health, serviceError, darkMode } = useSession();
  const ready = health?.model_loaded;

  return <div className={`app-shell ${darkMode ? 'theme-dark' : ''}`}>
    <aside className="sidebar">
      <NavLink to="/" className="brand-link" aria-label="MYOVISION AI overview"><Brand /></NavLink>
      <div className="workspace-switcher"><span className="workspace-icon"><FlaskConical size={15} /></span><span><b>Research workspace</b><small>Local demonstration</small></span><ChevronRight size={15} className="muted-icon" /></div>
      <div className="nav-caption">WORKSPACE</div>
      <nav className="side-navigation" aria-label="Main navigation">
        {links.map(({ to, label, icon: Icon, end }) => <NavLink key={to} to={to} end={end} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
          <Icon size={18} strokeWidth={1.8} /><span>{label}</span>{label === 'Results' && <span className="nav-count">{location.pathname === '/results' ? '•' : ''}</span>}
        </NavLink>)}
      </nav>
      <div className="sidebar-bottom">
        <div className={`model-status ${ready ? 'is-ready' : 'is-pending'}`}>
          <span className="status-dot" />
          <div><b>{ready ? 'Model ready' : 'Model status'}</b><small>{ready ? `Running on ${health.device?.toUpperCase()}` : (serviceError || health?.status || 'Connecting to API')}</small></div>
        </div>
        <div className="side-note"><ShieldCheck size={15} /><span>Research use only</span></div>
      </div>
    </aside>
    <div className="main-column">
      <header className="topbar">
        <div className="breadcrumb"><span>MYOVISION AI</span><ChevronRight size={14} /><b>{routeTitle(location.pathname)}</b></div>
        <div className="topbar-right"><span className="local-pill"><span className="status-dot" /> Local session</span><div className="avatar" aria-label="Research demo profile placeholder">RD</div></div>
      </header>
      <Outlet />
      <footer className="app-footer"><span>MYOVISION AI</span><span>Experimental research demonstration · Not for clinical use</span><span className="footer-help" title="See the Research page for study scope and limitations">ⓘ</span></footer>
    </div>
  </div>;
}
