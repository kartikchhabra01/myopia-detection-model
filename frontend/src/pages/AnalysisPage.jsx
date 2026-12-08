import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { ArrowRight, CheckCircle2, FileImage, ImagePlus, LoaderCircle, LockKeyhole, RefreshCw, ShieldCheck, UploadCloud, X } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import SectionHeading from '../components/SectionHeading.jsx';
import { useSession } from '../context/SessionContext.jsx';
import { apiMessage, requestPrediction } from '../services/api.js';
import { MAX_IMAGE_BYTES, validateImageDimensions, validateImageFile } from '../utils/validateImage.js';

const MAX_PIXELS = 25_000_000;

export default function AnalysisPage() {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [dimensions, setDimensions] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const navigate = useNavigate();
  const { recordPrediction, health } = useSession();
  const transferredPreview = useRef(false);

  useEffect(() => () => {
    if (preview && !transferredPreview.current) URL.revokeObjectURL(preview);
  }, [preview]);

  const clearFile = () => {
    if (preview) URL.revokeObjectURL(preview);
    setFile(null); setPreview(''); setDimensions(null); setError('');
    if (inputRef.current) inputRef.current.value = '';
  };

  const acceptFile = (candidate) => {
    setError('');
    const validation = validateImageFile(candidate);
    if (validation) { setError(validation); return; }
    const url = URL.createObjectURL(candidate);
    const probe = new Image();
    probe.onload = () => {
      const dimensionError = validateImageDimensions(probe.naturalWidth, probe.naturalHeight, MAX_PIXELS);
      if (dimensionError) {
        URL.revokeObjectURL(url);
        setError(dimensionError);
        return;
      }
      if (preview) URL.revokeObjectURL(preview);
      setFile(candidate); setPreview(url);
      setDimensions({ width: probe.naturalWidth, height: probe.naturalHeight });
    };
    probe.onerror = () => { URL.revokeObjectURL(url); setError('The selected file could not be opened as an image.'); };
    probe.src = url;
  };

  const analyze = async () => {
    if (!file) return;
    setError(''); setLoading(true);
    try {
      const result = await requestPrediction(file);
      transferredPreview.current = true;
      recordPrediction({ ...result, filename: file.name, imageUrl: preview });
      navigate('/results');
    } catch (requestError) {
      setError(apiMessage(requestError));
    } finally {
      setLoading(false);
    }
  };

  return <div className="page-wrap">
    <SectionHeading eyebrow="IMAGE ANALYSIS / NEW REQUEST" title="Analyze a retinal image" description="Select one image to run the saved model. Your image is sent to the local API for temporary, in-memory processing and is not added to the dataset." />
    <div className="analysis-grid">
      <section className="analysis-main card">
        <div className="upload-header"><div className="upload-title-icon"><UploadCloud size={20}/></div><div><h2>Upload image</h2><p>JPG, JPEG or PNG · up to 10 MB</p></div><span className="secure-label"><LockKeyhole size={13}/> Local processing</span></div>
        {!file ? <div className={`drop-zone ${dragging ? 'is-dragging' : ''}`} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(event) => { event.preventDefault(); setDragging(false); acceptFile(event.dataTransfer.files?.[0]); }}>
          <input ref={inputRef} type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" className="visually-hidden" aria-label="Choose a retinal image" onChange={(event) => acceptFile(event.target.files?.[0])}/>
          <motion.div className="upload-illustration" animate={{ y: dragging ? -5 : [0, -3, 0] }} transition={{ duration: dragging ? .16 : 3.2, repeat: dragging ? 0 : Infinity, ease: 'easeInOut' }}><ImagePlus size={26}/></motion.div>
          <h3>{dragging ? 'Drop your image to begin' : 'Drag and drop your image here'}</h3><p>or browse from your device</p>
          <button type="button" className="button button-secondary" onClick={() => inputRef.current?.click()}>Browse images <ArrowRight size={15}/></button>
          <div className="upload-format-row"><span>JPG</span><span>JPEG</span><span>PNG</span><i/>Maximum {MAX_IMAGE_BYTES / 1024 / 1024} MB</div>
        </div> : <div className="preview-panel">
          <div className="preview-image-frame"><img src={preview} alt="Selected retinal image preview"/></div>
          <div className="preview-meta"><span className="preview-file-icon"><FileImage size={18}/></span><span className="preview-file-info"><b>{file.name}</b><small>{dimensions?.width} × {dimensions?.height}px · {(file.size / 1024).toFixed(1)} KB</small></span><button className="icon-button" type="button" onClick={clearFile} aria-label="Remove selected image"><X size={17}/></button></div>
          <button type="button" className="text-link replace-link" onClick={() => inputRef.current?.click()}><RefreshCw size={14}/> Replace image<input ref={inputRef} type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" className="visually-hidden" aria-label="Replace selected image" onChange={(event) => acceptFile(event.target.files?.[0])}/></button>
        </div>}
        <AnimatePresence>{error && <motion.div className="notice notice-error inline-error" role="alert" initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}><X size={16}/>{error}</motion.div>}</AnimatePresence>
        <div className="analysis-submit-row"><div className="submit-note"><ShieldCheck size={15}/><span>One image · no permanent upload storage</span></div><button type="button" className="button button-primary" disabled={!file || loading || !health?.model_loaded} onClick={analyze}>{loading ? <><LoaderCircle size={17} className="spin"/> Analyzing…</> : <>Analyze image <ArrowRight size={16}/></>}</button></div>
        {!health?.model_loaded && <p className="api-hint">The model API is not ready yet. Start the backend and refresh this page.</p>}
      </section>
      <aside className="analysis-aside">
        <div className="aside-card card"><div className="eyebrow">WHAT HAPPENS NEXT</div><h3>A simple, transparent flow</h3><ol className="step-list"><li><span>01</span><div><b>Image check</b><small>File type, size and image readability</small></div></li><li><span>02</span><div><b>Standardized input</b><small>RGB · 224×224 · ImageNet normalization</small></div></li><li><span>03</span><div><b>Model inference</b><small>One forward pass through the saved checkpoint</small></div></li></ol></div>
        <div className="privacy-card"><div className="privacy-icon"><LockKeyhole size={17}/></div><div><b>Privacy by design</b><p>Image bytes are used for the request only. The app does not save the uploaded file or put it in session history.</p></div></div>
        <div className="caution-card"><b><span className="caution-dot"/> Experimental output</b><p>Folder-derived categories are provisional and not clinically verified. This demonstration is not for health decisions.</p></div>
      </aside>
    </div>
  </div>;
}
