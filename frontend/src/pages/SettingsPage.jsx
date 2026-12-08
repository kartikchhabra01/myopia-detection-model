import { Database, Moon, ShieldCheck, Trash2, UserRound, Sun } from 'lucide-react';
import SectionHeading from '../components/SectionHeading.jsx';
import { useSession } from '../context/SessionContext.jsx';

function SettingRow({ icon: Icon, title, description, control }) {
  return <div className="setting-row"><span className="setting-icon"><Icon size={18}/></span><span className="setting-description"><b>{title}</b><small>{description}</small></span>{control}</div>;
}

export default function SettingsPage() {
  const { historyEnabled, setHistoryEnabled, clearHistory, history, darkMode, setDarkMode } = useSession();
  return <div className="page-wrap">
    <SectionHeading eyebrow="PREFERENCES / LOCAL APP" title="Settings" description="Manage this browser session and the appearance of the research demonstration." />
    <section className="settings-card card"><div className="settings-section-heading"><div className="eyebrow">APPEARANCE</div><h2>Display preferences</h2></div><SettingRow icon={darkMode ? Moon : Sun} title="Dark appearance" description="Switch the interface between light and dark themes." control={<button type="button" role="switch" aria-label={`Dark appearance ${darkMode ? 'on' : 'off'}`} aria-checked={darkMode} className={`toggle-switch ${darkMode ? 'checked' : ''}`} onClick={() => setDarkMode(!darkMode)}><span/></button>} /></section>
    <section className="settings-card card"><div className="settings-section-heading"><div className="eyebrow">SESSION PRIVACY</div><h2>Temporary activity</h2></div><SettingRow icon={Database} title="Keep recent analyses in this session" description="Stores result summaries in memory until this page session ends. Uploaded image files are never included." control={<button type="button" role="switch" aria-label={`Session history ${historyEnabled ? 'on' : 'off'}`} aria-checked={historyEnabled} className={`toggle-switch ${historyEnabled ? 'checked' : ''}`} onClick={() => { setHistoryEnabled(!historyEnabled); if (historyEnabled) clearHistory(); }}><span/></button>} /><SettingRow icon={Trash2} title="Clear session history" description={`${history.length} recent ${history.length === 1 ? 'result' : 'results'} currently kept in memory.`} control={<button className="button button-danger-quiet" type="button" disabled={!history.length} onClick={clearHistory}><Trash2 size={15}/> Clear history</button>} /></section>
    <section className="settings-card card"><div className="settings-section-heading"><div className="eyebrow">APPLICATION</div><h2>About this demonstration</h2></div><SettingRow icon={UserRound} title="Profile" description="Local university research demonstration. No account or authentication is configured." control={<span className="settings-value">Research demo</span>} /><SettingRow icon={ShieldCheck} title="Privacy approach" description="Images are sent only to the configured local API and are not permanently stored by this app." control={<span className="privacy-status"><span/> Local API</span>} /><SettingRow icon={ShieldCheck} title="Medical disclaimer" description="Outputs are experimental, based on unverified folder categories, and not for healthcare decisions." control={<span className="settings-value">Always shown</span>} /></section>
    <div className="settings-footnote">Patient-level independence has not been established; patient identifiers are unavailable.</div>
  </div>;
}
