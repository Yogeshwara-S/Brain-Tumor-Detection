import React, { useState, useEffect, useCallback } from 'react';
import axios from 'axios';
import { motion, AnimatePresence } from 'framer-motion';
import {
  UploadCloud, CheckCircle, AlertCircle, RefreshCw,
  BrainCircuit, Layers, Scan, Sun, Moon,
  ZoomIn, Download, Clock, History, X, Wifi,
  FileDown, Trash2,
} from 'lucide-react';
import './App.css';

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:5000';

// ─── Confidence Bar ──────────────────────────────────────────────────────────
const ConfidenceBar = ({ value }) => {
  const color =
    value > 70 ? 'var(--accent-red)'
    : value > 40 ? 'var(--accent-amber)'
    : 'var(--accent-green)';
  return (
    <div className="w-full mt-2">
      <div className="neu-pressed-sm rounded-full h-3 overflow-hidden">
        <motion.div
          className="h-full rounded-full"
          style={{ backgroundColor: color }}
          initial={{ width: 0 }}
          animate={{ width: `${value}%` }}
          transition={{ duration: 1.1, ease: 'easeOut' }}
        />
      </div>
    </div>
  );
};

// ─── Zoom Modal ───────────────────────────────────────────────────────────────
const ZoomModal = ({ src, title, onClose }) => (
  <motion.div
    className="fixed inset-0 z-50 flex items-center justify-center p-4"
    style={{ backgroundColor: 'rgba(0,0,0,0.75)', backdropFilter: 'blur(8px)' }}
    initial={{ opacity: 0 }}
    animate={{ opacity: 1 }}
    exit={{ opacity: 0 }}
    onClick={onClose}
  >
    <motion.div
      className="relative max-w-3xl w-full"
      initial={{ scale: 0.85, opacity: 0 }}
      animate={{ scale: 1, opacity: 1 }}
      exit={{ scale: 0.85, opacity: 0 }}
      transition={{ type: 'spring', damping: 22 }}
      onClick={e => e.stopPropagation()}
    >
      <button
        onClick={onClose}
        className="absolute -top-4 -right-4 w-10 h-10 rounded-full bg-white shadow-lg z-10 flex items-center justify-center text-slate-700 hover:bg-slate-100 transition-colors"
      >
        <X size={18} />
      </button>
      <img src={src} alt={title} className="w-full rounded-2xl shadow-2xl" />
      <p className="text-white text-center mt-3 text-sm font-semibold tracking-wide">{title}</p>
    </motion.div>
  </motion.div>
);

// ─── Image Card ───────────────────────────────────────────────────────────────
const ImageCard = ({ b64, title, subtitle, icon, onZoom, onDownload }) => (
  <div className="neu-flat rounded-3xl p-5 flex flex-col items-center">
    <div
      className="w-full aspect-square rounded-2xl neu-pressed p-3 mb-4 relative group cursor-zoom-in overflow-hidden"
      onClick={() => onZoom(`data:image/png;base64,${b64}`, title)}
    >
      <img
        src={`data:image/png;base64,${b64}`}
        alt={title}
        className="w-full h-full object-cover rounded-xl transition-transform duration-300 group-hover:scale-105"
      />
      <div className="absolute inset-0 bg-black/0 group-hover:bg-black/25 transition-all duration-300 rounded-xl flex items-center justify-center">
        <ZoomIn size={28} className="text-white opacity-0 group-hover:opacity-100 transition-opacity" />
      </div>
    </div>
    <div className="flex items-center gap-2 mb-0.5">
      {icon}
      <h4 className="font-bold text-sm" style={{ color: 'var(--text-strong)' }}>{title}</h4>
    </div>
    <p className="text-xs font-medium text-center mb-3" style={{ color: 'var(--text-muted)' }}>{subtitle}</p>
    <button
      onClick={() => onDownload(b64, `${title.replace(/\s+/g, '_')}.png`)}
      className="neu-button px-4 py-1.5 rounded-xl flex items-center gap-1.5 text-xs font-semibold"
      style={{ color: 'var(--text-muted)' }}
    >
      <Download size={13} /> Download
    </button>
  </div>
);

// ─── History Drawer ───────────────────────────────────────────────────────────
const HistoryDrawer = ({ history, onClose, onClear }) => (
  <motion.div
    className="fixed right-0 top-0 h-full w-72 z-50 p-6 overflow-y-auto shadow-2xl"
    style={{ backgroundColor: 'var(--bg)', borderLeft: '1px solid var(--border)' }}
    initial={{ x: '100%' }}
    animate={{ x: 0 }}
    exit={{ x: '100%' }}
    transition={{ type: 'spring', damping: 22 }}
  >
    <div className="flex items-center justify-between mb-6">
      <h3 className="font-bold text-lg" style={{ color: 'var(--text-strong)' }}>Scan History</h3>
      <button onClick={onClose} className="neu-button w-8 h-8 rounded-lg flex items-center justify-center" style={{ color: 'var(--text-muted)' }}>
        <X size={16} />
      </button>
    </div>

    <div className="space-y-3">
      {history.map(item => (
        <div key={item.id} className="neu-flat-sm rounded-2xl p-3 flex gap-3 items-center">
          <img src={item.thumbnail} alt="" className="w-12 h-12 rounded-xl object-cover flex-shrink-0" />
          <div className="flex-1 min-w-0">
            <p className="text-sm font-semibold truncate" style={{ color: 'var(--text-strong)' }}>{item.filename}</p>
            <p className={`text-xs font-bold ${item.diagnosis === 'Tumor Detected' ? 'text-red-500' : 'text-emerald-500'}`}>
              {item.diagnosis}
            </p>
            <p className="text-xs mt-0.5" style={{ color: 'var(--text-muted)' }}>
              {new Date(item.timestamp).toLocaleString()}
            </p>
          </div>
        </div>
      ))}
    </div>

    <button
      onClick={onClear}
      className="neu-button mt-6 w-full py-2 rounded-xl text-sm font-semibold flex items-center justify-center gap-2"
      style={{ color: 'var(--accent-red)' }}
    >
      <Trash2 size={14} /> Clear History
    </button>
  </motion.div>
);

// ─── Stat Card ────────────────────────────────────────────────────────────────
const StatCard = ({ label, value, children }) => (
  <div className="flex flex-col min-w-[150px]">
    <p className="text-xs font-bold uppercase tracking-widest mb-1" style={{ color: 'var(--text-muted)' }}>
      {label}
    </p>
    {value && <p className="text-2xl font-bold" style={{ color: 'var(--text-strong)' }}>{value}</p>}
    {children}
  </div>
);

// ─── Main App ─────────────────────────────────────────────────────────────────
export default function App() {
  const [file, setFile]       = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult]   = useState(null);
  const [error, setError]     = useState(null);

  const [darkMode, setDarkMode]         = useState(() => localStorage.getItem('darkMode') === 'true');
  const [zoomData, setZoomData]         = useState(null);     // { src, title }
  const [showHistory, setShowHistory]   = useState(false);
  const [backendStatus, setBackendStatus] = useState('checking'); // 'online'|'offline'|'checking'
  const [history, setHistory] = useState(() => {
    try { return JSON.parse(localStorage.getItem('scan_history') || '[]'); }
    catch { return []; }
  });

  // Apply/remove dark class on body
  useEffect(() => {
    document.body.classList.toggle('dark', darkMode);
    localStorage.setItem('darkMode', darkMode);
  }, [darkMode]);

  // Backend health check
  useEffect(() => {
    const check = async () => {
      try {
        const res = await axios.get(`${API_URL}/health`, { timeout: 4000 });
        setBackendStatus(res.data.status === 'healthy' ? 'online' : 'degraded');
      } catch {
        setBackendStatus('offline');
      }
    };
    check();
    const interval = setInterval(check, 30000);
    return () => clearInterval(interval);
  }, []);

  const setupFile = useCallback((selectedFile) => {
    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResult(null);
    setError(null);
  }, []);

  const handleDragOver = (e) => e.preventDefault();
  const handleDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files?.[0]) setupFile(e.dataTransfer.files[0]);
  };
  const handleFileChange = (e) => {
    if (e.target.files?.[0]) setupFile(e.target.files[0]);
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('image', file);

    try {
      const response = await axios.post(`${API_URL}/predict`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      const data = response.data;
      setResult(data);

      // Save to localStorage history (last 5)
      const item = {
        id: Date.now(),
        filename: file.name,
        diagnosis: data.diagnosis,
        confidence: data.confidence,
        thumbnail: `data:image/png;base64,${data.original_image}`,
        timestamp: new Date().toISOString(),
      };
      const newHistory = [item, ...history].slice(0, 5);
      setHistory(newHistory);
      localStorage.setItem('scan_history', JSON.stringify(newHistory));
    } catch (err) {
      const detail = err.response?.data?.detail;
      setError(detail || 'Analysis failed. Ensure the backend is running at localhost:5000.');
    } finally {
      setLoading(false);
    }
  };

  const resetForm = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
  };

  const downloadImage = (b64, fname) => {
    const a = document.createElement('a');
    a.href = `data:image/png;base64,${b64}`;
    a.download = fname;
    a.click();
  };

  const downloadReport = () => {
    if (!result) return;
    const lines = [
      '=== Tumor Detection Report ===',
      `Date: ${new Date().toLocaleString()}`,
      `File: ${file?.name}`,
      `Diagnosis: ${result.diagnosis}`,
      `Stage: ${result.tumor_stage}`,
      `Confidence: ${result.confidence}`,
      `Affected Area: ${result.tumor_percentage}`,
      '',
      '--- Execution Logs ---',
      ...(result.logs || []),
    ].join('\n');
    const blob = new Blob([lines], { type: 'text/plain' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `tumor_report_${Date.now()}.txt`;
    a.click();
  };

  const clearHistory = () => {
    setHistory([]);
    localStorage.removeItem('scan_history');
    setShowHistory(false);
  };

  const confidenceNum = result ? parseFloat(result.confidence) : 0;
  const isTumor = result?.diagnosis === 'Tumor Detected';

  const statusMeta = {
    online:   { dot: 'bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.6)]', label: 'System Online' },
    degraded: { dot: 'bg-amber-500 animate-pulse', label: 'Model Not Loaded' },
    offline:  { dot: 'bg-red-500', label: 'Backend Offline' },
    checking: { dot: 'bg-yellow-400 animate-pulse', label: 'Checking...' },
  };
  const status = statusMeta[backendStatus] || statusMeta.checking;

  return (
    <div className="min-h-screen pb-16" style={{ backgroundColor: 'var(--bg)', color: 'var(--text)' }}>

      {/* ── Modals ─────────────────────────────────────────────────────── */}
      <AnimatePresence>
        {zoomData && <ZoomModal src={zoomData.src} title={zoomData.title} onClose={() => setZoomData(null)} />}
      </AnimatePresence>

      <AnimatePresence>
        {showHistory && (
          <HistoryDrawer history={history} onClose={() => setShowHistory(false)} onClear={clearHistory} />
        )}
      </AnimatePresence>

      {/* ── Header ─────────────────────────────────────────────────────── */}
      <header
        className="px-6 py-4 flex items-center justify-between sticky top-0 z-40"
        style={{ backgroundColor: 'var(--bg-t)', backdropFilter: 'blur(14px)', borderBottom: '1px solid var(--border)' }}
      >
        <div className="flex items-center gap-4">
          <div className="w-11 h-11 rounded-xl neu-flat flex items-center justify-center" style={{ color: 'var(--accent)' }}>
            <BrainCircuit size={22} />
          </div>
          <div>
            <h1 className="text-lg font-extrabold tracking-tight" style={{ color: 'var(--text-strong)' }}>
              Tumor Detector
            </h1>
            <p className="text-[10px] font-bold tracking-widest uppercase" style={{ color: 'var(--text-muted)' }}>
              AI Medical Imaging · v2.1
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {/* Backend status badge */}
          <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-xl neu-pressed text-xs font-semibold" style={{ color: 'var(--text-muted)' }}>
            <div className={`w-2 h-2 rounded-full ${status.dot}`} />
            {status.label}
          </div>

          {/* History */}
          {history.length > 0 && (
            <button
              id="history-btn"
              onClick={() => setShowHistory(v => !v)}
              className="neu-button w-9 h-9 rounded-xl flex items-center justify-center"
              style={{ color: 'var(--text-muted)' }}
              title="Scan History"
            >
              <History size={16} />
            </button>
          )}

          {/* Dark Mode */}
          <button
            id="darkmode-btn"
            onClick={() => setDarkMode(v => !v)}
            className="neu-button w-9 h-9 rounded-xl flex items-center justify-center"
            style={{ color: darkMode ? 'var(--accent-amber)' : '#6366f1' }}
            title={darkMode ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          >
            {darkMode ? <Sun size={16} /> : <Moon size={16} />}
          </button>
        </div>
      </header>

      {/* ── Main Content ───────────────────────────────────────────────── */}
      <main className="max-w-5xl mx-auto px-5 mt-10 flex flex-col items-center">
        <AnimatePresence mode="wait">

          {/* ── Upload Screen ───────────────────────────────────────── */}
          {!result && !loading && (
            <motion.div
              key="upload"
              className="w-full max-w-xl"
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.97 }}
              transition={{ duration: 0.3 }}
            >
              <div className="text-center mb-8">
                <h2 className="text-4xl font-extrabold mb-3" style={{ color: 'var(--text-strong)' }}>
                  Tumor Analysis
                </h2>
                <p style={{ color: 'var(--text-muted)' }}>
                  Upload a patient MRI scan for AI-powered tumor detection
                </p>
              </div>

              {/* Drop Zone */}
              <div className="neu-flat rounded-3xl p-5 mb-6">
                <div
                  id="drop-zone"
                  className="relative rounded-2xl border-2 border-dashed p-10 flex flex-col items-center justify-center min-h-[260px] transition-colors duration-300 cursor-pointer"
                  style={{ borderColor: file ? 'var(--accent)' : 'var(--border)' }}
                  onDragOver={handleDragOver}
                  onDrop={handleDrop}
                >
                  <input
                    id="file-input"
                    type="file"
                    accept="image/jpeg,image/png,image/jpg,image/bmp,image/webp"
                    onChange={handleFileChange}
                    className="absolute inset-0 w-full h-full opacity-0 cursor-pointer z-10"
                  />
                  {!file ? (
                    <>
                      <div className="w-18 h-18 w-[72px] h-[72px] rounded-full neu-flat flex items-center justify-center mb-5" style={{ color: 'var(--accent)' }}>
                        <UploadCloud size={34} />
                      </div>
                      <h3 className="text-xl font-bold mb-2" style={{ color: 'var(--text-strong)' }}>
                        Drag & Drop Scan Here
                      </h3>
                      <p className="text-sm font-medium" style={{ color: 'var(--text-muted)' }}>
                        or click to browse — JPEG · PNG · BMP · WebP
                      </p>
                    </>
                  ) : (
                    <>
                      <div className="w-48 h-48 rounded-2xl neu-pressed p-2 mb-4">
                        <img src={preview} alt="Preview" className="w-full h-full object-cover rounded-xl" />
                      </div>
                      <h3 className="text-base font-bold mb-0.5" style={{ color: 'var(--text-strong)' }}>{file.name}</h3>
                      <p className="text-xs font-medium" style={{ color: 'var(--text-muted)' }}>
                        {(file.size / 1024).toFixed(1)} KB · Click or drag to replace
                      </p>
                    </>
                  )}
                </div>
              </div>

              {/* Error */}
              {error && (
                <motion.div
                  className="mb-5 p-4 rounded-2xl neu-pressed border-l-4 flex items-center gap-3 font-medium text-sm"
                  style={{ borderColor: 'var(--accent-red)', color: 'var(--accent-red)' }}
                  initial={{ opacity: 0 }} animate={{ opacity: 1 }}
                >
                  <AlertCircle size={18} className="flex-shrink-0" />
                  {error}
                </motion.div>
              )}

              {/* Backend offline banner */}
              {backendStatus === 'offline' && (
                <div className="mb-5 p-4 rounded-2xl neu-pressed border-l-4 flex items-center gap-3 text-sm font-medium"
                  style={{ borderColor: 'var(--accent-amber)', color: 'var(--accent-amber)' }}>
                  <Wifi size={18} className="flex-shrink-0" />
                  Backend offline — run: <code className="font-mono ml-1">cd backend &amp;&amp; python main.py</code>
                </div>
              )}

              {/* Analyze Button */}
              <div className="flex justify-center">
                <button
                  id="analyze-btn"
                  onClick={handleAnalyze}
                  disabled={!file}
                  className="neu-button px-10 py-4 rounded-2xl font-bold text-base flex items-center gap-3"
                  style={{ color: file ? 'var(--accent)' : 'var(--text-muted)' }}
                >
                  <Scan size={20} />
                  Run Neural Assessment
                </button>
              </div>
            </motion.div>
          )}

          {/* ── Loading Screen ──────────────────────────────────────── */}
          {loading && (
            <motion.div
              key="loading"
              className="flex flex-col items-center justify-center py-24"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
            >
              <div className="w-32 h-32 rounded-full neu-flat flex items-center justify-center mb-8 relative">
                <div className="absolute inset-0 rounded-full border-4 border-t-blue-500 border-r-blue-300 border-b-transparent border-l-transparent animate-spin" />
                <div className="w-24 h-24 rounded-full neu-pressed flex items-center justify-center">
                  <BrainCircuit size={30} className="animate-pulse" style={{ color: 'var(--accent)' }} />
                </div>
              </div>
              <h3 className="text-2xl font-bold mb-2" style={{ color: 'var(--text-strong)' }}>Processing Scan</h3>
              <p className="font-medium" style={{ color: 'var(--text-muted)' }}>
                Running MobileNetV2 + Grad-CAM Analysis…
              </p>
            </motion.div>
          )}

          {/* ── Results Screen ──────────────────────────────────────── */}
          {result && !loading && (
            <motion.div
              key="result"
              className="w-full"
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.35 }}
            >
              {/* Header row */}
              <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between mb-7 gap-3">
                <div>
                  <h2 className="text-3xl font-extrabold" style={{ color: 'var(--text-strong)' }}>
                    Diagnostic Results
                  </h2>
                  <p className="mt-1 font-medium" style={{ color: 'var(--text-muted)' }}>
                    Dual-algorithm verification complete
                  </p>
                </div>
                <div className="flex gap-2 flex-wrap">
                  <button
                    id="download-report-btn"
                    onClick={downloadReport}
                    className="neu-button px-4 py-2 rounded-xl font-semibold text-sm flex items-center gap-2"
                    style={{ color: 'var(--accent)' }}
                  >
                    <FileDown size={16} /> Download Report
                  </button>
                  <button
                    id="new-analysis-btn"
                    onClick={resetForm}
                    className="neu-button px-4 py-2 rounded-xl font-semibold text-sm flex items-center gap-2"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    <RefreshCw size={16} /> New Analysis
                  </button>
                </div>
              </div>

              {/* Diagnosis Banner */}
              <div
                className="w-full p-7 rounded-3xl mb-7 neu-flat border-l-8"
                style={{ borderColor: isTumor ? 'var(--accent-red)' : 'var(--accent-green)' }}
              >
                <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
                  <div>
                    <p className="text-xs font-bold uppercase tracking-widest mb-1" style={{ color: 'var(--text-muted)' }}>
                      Diagnosis
                    </p>
                    <h3
                      className="text-4xl font-extrabold"
                      style={{ color: isTumor ? 'var(--accent-red)' : 'var(--accent-green)' }}
                    >
                      {result.diagnosis}
                    </h3>
                    <p className="text-sm font-medium mt-1" style={{ color: 'var(--text-muted)' }}>
                      Stage:{' '}
                      <span className="font-bold" style={{ color: 'var(--text-strong)' }}>
                        {result.tumor_stage}
                      </span>
                    </p>
                  </div>

                  <div className="flex flex-wrap gap-8 items-start">
                    {/* Confidence gauge */}
                    <StatCard label="Model Confidence" value={result.confidence}>
                      <ConfidenceBar value={confidenceNum} />
                    </StatCard>

                    {isTumor && (
                      <>
                        <div className="w-px h-14 rounded-full hidden md:block" style={{ backgroundColor: 'var(--border)' }} />
                        <StatCard label="Affected Area" value={result.tumor_percentage} />
                      </>
                    )}
                  </div>
                </div>
              </div>

              {/* Images Grid */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-5 mb-7">
                <ImageCard
                  b64={result.original_image}
                  title="Original Scan"
                  subtitle="Raw unprocessed upload"
                  icon={null}
                  onZoom={(src, t) => setZoomData({ src, title: t })}
                  onDownload={downloadImage}
                />
                <ImageCard
                  b64={result.contour_image}
                  title="Contour Outline"
                  subtitle="Legacy thresholding method"
                  icon={<CheckCircle size={15} style={{ color: 'var(--accent-green)' }} />}
                  onZoom={(src, t) => setZoomData({ src, title: t })}
                  onDownload={downloadImage}
                />
                <ImageCard
                  b64={result.heatmap_image}
                  title="Grad-CAM Heatmap"
                  subtitle="Neural network attention map"
                  icon={<Layers size={15} style={{ color: 'var(--accent)' }} />}
                  onZoom={(src, t) => setZoomData({ src, title: t })}
                  onDownload={downloadImage}
                />
              </div>

              {/* Execution Logs */}
              <div className="neu-flat rounded-3xl p-6">
                <h4
                  className="font-bold text-base mb-4 flex items-center gap-2"
                  style={{ color: 'var(--text-strong)' }}
                >
                  <Clock size={15} style={{ color: 'var(--accent)' }} />
                  Execution Logs
                </h4>
                <div className="neu-pressed rounded-xl p-4 space-y-2">
                  {result.logs?.map((log, i) => (
                    <div key={i} className="flex items-center gap-3 text-xs font-mono font-medium" style={{ color: 'var(--text-muted)' }}>
                      <div className="w-1.5 h-1.5 rounded-full flex-shrink-0" style={{ backgroundColor: 'var(--accent)' }} />
                      {log}
                    </div>
                  ))}
                </div>
              </div>
            </motion.div>
          )}

        </AnimatePresence>
      </main>
    </div>
  );
}
