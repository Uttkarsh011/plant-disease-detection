import { ChangeEvent, DragEvent, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Leaf,
  Loader2,
  RefreshCw,
  Sparkles,
  Upload,
} from 'lucide-react';

interface ModelHealth {
  status: string;
  model_ready: boolean;
  test_accuracy?: number;
  total_samples?: number;
  feature_count?: number;
}

interface SampleItem {
  id: string;
  label: 'healthy' | 'diseased';
  title: string;
  filename: string;
  image_url: string;
}

interface PredictionResult {
  prediction: 'healthy' | 'diseased';
  is_healthy: boolean;
  confidence: number;
  probabilities: {
    healthy: number;
    diseased: number;
  };
  leaf_analysis: {
    healthy_tissue_pct: number;
    affected_tissue_pct: number;
    segmented_image: string;
  };
  filename: string;
}

interface ScanHistoryEntry {
  id: string;
  previewUrl: string;
  result: PredictionResult;
}

export default function App() {
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [health, setHealth] = useState<ModelHealth | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);

  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [currentFile, setCurrentFile] = useState<File | null>(null);
  const [currentFileName, setCurrentFileName] = useState<string>('');

  const [isDragging, setIsDragging] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [history, setHistory] = useState<ScanHistoryEntry[]>([]);

  useEffect(() => {
    fetch('/api/health')
      .then((res) => res.json())
      .then((data: ModelHealth) => setHealth(data))
      .catch(() => setHealth({ status: 'offline', model_ready: false }));

    fetch('/api/samples')
      .then((res) => res.json())
      .then((data: { samples: SampleItem[] }) => setSamples(data.samples || []))
      .catch(() => setSamples([]));
  }, []);

  const pushHistory = (imgUrl: string, pred: PredictionResult) => {
    setHistory((prev) => [
      { id: `${Date.now()}-${Math.random()}`, previewUrl: imgUrl, result: pred },
      ...prev.slice(0, 5),
    ]);
  };

  const analyzeFile = async (file: File, localUrl: string) => {
    setIsAnalyzing(true);
    setError(null);
    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await fetch('/api/predict', { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || 'Analysis failed');
      }
      setResult(data);
      pushHistory(localUrl, data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reach analysis API');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleFileSelected = (file: File) => {
    if (!file.type.startsWith('image/')) {
      setError('Please select a valid image file (JPG, PNG, or WebP).');
      return;
    }
    const url = URL.createObjectURL(file);
    setSelectedSampleId(null);
    setCurrentFile(file);
    setCurrentFileName(file.name);
    setPreviewUrl(url);
    void analyzeFile(file, url);
  };

  const handleInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      handleFileSelected(file);
    }
    e.target.value = '';
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      handleFileSelected(file);
    }
  };

  const handleSampleClick = async (sample: SampleItem) => {
    setSelectedSampleId(sample.id);
    setCurrentFile(null);
    setCurrentFileName(sample.title);
    setPreviewUrl(sample.image_url);
    setIsAnalyzing(true);
    setError(null);
    try {
      const res = await fetch('/api/predict-sample', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ label: sample.label, filename: sample.filename }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || 'Sample analysis failed');
      }
      setResult(data);
      pushHistory(sample.image_url, data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to analyze sample');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleReset = () => {
    setPreviewUrl(null);
    setCurrentFile(null);
    setCurrentFileName('');
    setSelectedSampleId(null);
    setResult(null);
    setError(null);
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-icon" aria-hidden="true">
              <Leaf size={21} />
            </div>
            <div>
              <h1>LeafScan</h1>
              <p>Simple Plant Leaf Disease Checker</p>
            </div>
          </div>

          <div className="status-pill" aria-live="polite">
            <span className={`status-dot ${health?.model_ready ? '' : 'offline'}`} />
            {health?.model_ready
              ? `Model Ready · ${health.test_accuracy ?? '--'}% accuracy`
              : 'Connecting to model…'}
          </div>
        </div>
      </header>

      <main className="main-content">
        <section className="hero-intro">
          <h2>Check leaf health in seconds</h2>
          <p>
            Upload a clear photo of an apple leaf—or click a sample below—to detect signs of disease
            such as scab, rot, or rust using color segmentation and texture analysis.
          </p>
        </section>

        <div className="workspace-grid">
          {/* Left Panel: Upload & Samples */}
          <article className="panel-card">
            <header className="panel-header">
              <h3>1. Leaf Photo</h3>
              <span className="step-badge">JPG · PNG · WebP</span>
            </header>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleInputChange}
              hidden
            />

            <div
              className={`dropzone ${isDragging ? 'dragging' : ''} ${previewUrl ? 'has-preview' : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
            >
              {previewUrl ? (
                <div className="preview-wrap">
                  <div className="preview-media">
                    <img src={previewUrl} alt={currentFileName || 'Selected leaf preview'} />
                    {isAnalyzing && (
                      <div className="scan-overlay">
                        <Loader2 size={28} className="spin" />
                        <span>Scanning leaf tissue…</span>
                      </div>
                    )}
                  </div>
                  <div className="preview-meta">
                    <span className="filename" title={currentFileName}>
                      {currentFileName}
                    </span>
                    <div className="btn-row">
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => fileInputRef.current?.click()}
                        disabled={isAnalyzing}
                      >
                        <Upload size={15} />
                        Change photo
                      </button>
                      {currentFile && (
                        <button
                          type="button"
                          className="btn-primary"
                          onClick={() => void analyzeFile(currentFile, previewUrl)}
                          disabled={isAnalyzing}
                        >
                          <RefreshCw size={15} />
                          Re-scan
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={handleReset}
                        disabled={isAnalyzing}
                      >
                        Clear
                      </button>
                    </div>
                  </div>
                </div>
              ) : (
                <>
                  <div className="dropzone-icon" aria-hidden="true">
                    <Upload size={22} />
                  </div>
                  <p className="dropzone-title">Drag & drop a leaf photo here</p>
                  <p className="dropzone-sub">Works best with a single leaf on a plain background</p>
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <Upload size={16} />
                    Choose Leaf Image
                  </button>
                </>
              )}
            </div>

            {error && (
              <div className="error-banner" role="alert">
                {error}
              </div>
            )}

            {samples.length > 0 && (
              <div className="samples-section">
                <div className="samples-label">
                  <Sparkles size={14} />
                  <span>Or try a dataset sample in one click:</span>
                </div>
                <div className="samples-grid">
                  {samples.map((sample) => (
                    <button
                      key={sample.id}
                      type="button"
                      className={`sample-btn ${selectedSampleId === sample.id ? 'active' : ''}`}
                      onClick={() => void handleSampleClick(sample)}
                      disabled={isAnalyzing}
                    >
                      <img src={sample.image_url} alt={sample.title} />
                      <span>{sample.title}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </article>

          {/* Right Panel: Diagnosis Results */}
          <article className="panel-card" aria-live="polite">
            <header className="panel-header">
              <h3>2. Health Report</h3>
              {result && (
                <span className="step-badge">
                  {result.is_healthy ? 'Normal foliage' : 'Attention needed'}
                </span>
              )}
            </header>

            {!result ? (
              <div className="empty-state">
                <div className="empty-hero">
                  <div className="empty-hero-icon" aria-hidden="true">
                    <Leaf size={22} />
                  </div>
                  <div>
                    <h4>Ready to inspect your leaf</h4>
                    <p>Results appear automatically as soon as you pick an image.</p>
                  </div>
                </div>

                <ol className="guide-steps">
                  <li>
                    <span className="guide-num">1</span>
                    <span>
                      <strong>Upload or pick a sample:</strong> Choose a leaf photo from your device
                      or click one of the 4 test leaves on the left.
                    </span>
                  </li>
                  <li>
                    <span className="guide-num">2</span>
                    <span>
                      <strong>Tissue segmentation:</strong> We isolate healthy green chlorophyll and
                      any brown/yellow lesions in HSV color space.
                    </span>
                  </li>
                  <li>
                    <span className="guide-num">3</span>
                    <span>
                      <strong>Clear diagnosis:</strong> Get an instant Healthy vs. Diseased verdict,
                      confidence score, and simple care guidance.
                    </span>
                  </li>
                </ol>
              </div>
            ) : (
              <>
                <div className={`verdict-banner ${result.is_healthy ? 'healthy' : 'diseased'}`}>
                  <div className="verdict-left">
                    <div className="verdict-icon" aria-hidden="true">
                      {result.is_healthy ? <CheckCircle2 size={24} /> : <AlertTriangle size={24} />}
                    </div>
                    <div>
                      <h4 className="verdict-title">
                        {result.is_healthy ? 'Healthy Leaf' : 'Disease Detected'}
                      </h4>
                      <p className="verdict-sub">
                        {result.is_healthy
                          ? 'Strong green pigment with normal leaf texture.'
                          : 'Patterns match common leaf diseases (Scab, Black Rot, or Rust).'}
                      </p>
                    </div>
                  </div>
                  <div className="confidence-pill">{result.confidence}% confidence</div>
                </div>

                <div className="metrics-grid">
                  <div className="metric-box">
                    <div className="metric-head">
                      <span>Healthy green tissue</span>
                      <span>{result.leaf_analysis.healthy_tissue_pct}%</span>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill green"
                        style={{ width: `${Math.min(100, result.leaf_analysis.healthy_tissue_pct)}%` }}
                      />
                    </div>
                  </div>

                  <div className="metric-box">
                    <div className="metric-head">
                      <span>Discolored / affected</span>
                      <span>{result.leaf_analysis.affected_tissue_pct}%</span>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill amber"
                        style={{ width: `${Math.min(100, result.leaf_analysis.affected_tissue_pct)}%` }}
                      />
                    </div>
                  </div>
                </div>

                <div className="segmentation-card">
                  <img
                    className="segmentation-thumb"
                    src={result.leaf_analysis.segmented_image}
                    alt="HSV segmented leaf mask"
                  />
                  <div className="segmentation-info">
                    <h4>What the model focused on</h4>
                    <p>
                      Background pixels are removed via HSV thresholding so the Random Forest
                      classifier evaluates only leaf color histograms, shape moments, and surface
                      texture.
                    </p>
                  </div>
                </div>

                <div className="care-box">
                  <h4>
                    <Leaf size={15} />
                    {result.is_healthy ? 'Care tips to keep it thriving' : 'Recommended next steps'}
                  </h4>
                  {result.is_healthy ? (
                    <ul>
                      <li>Continue regular morning watering at the root zone to keep foliage dry.</li>
                      <li>Inspect the undersides of leaves weekly for early spots or pests.</li>
                    </ul>
                  ) : (
                    <ul>
                      <li>Prune and discard heavily spotted leaves to slow fungal spread.</li>
                      <li>Avoid overhead watering and improve airflow around the plant canopy.</li>
                      <li>Consider a targeted copper or bio-fungicide if spots spread rapidly.</li>
                    </ul>
                  )}
                </div>
              </>
            )}
          </article>
        </div>

        {history.length > 0 && (
          <section className="history-section">
            <h3>Recent scans this session</h3>
            <div className="history-grid">
              {history.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className="history-card"
                  onClick={() => {
                    setPreviewUrl(item.previewUrl);
                    setCurrentFileName(item.result.filename);
                    setResult(item.result);
                  }}
                >
                  <img src={item.previewUrl} alt={item.result.filename} />
                  <div className="history-meta">
                    <span
                      className={`history-status ${item.result.is_healthy ? 'healthy' : 'diseased'}`}
                    >
                      {item.result.is_healthy ? 'Healthy' : 'Diseased'} · {item.result.confidence}%
                    </span>
                    <span className="history-name">{item.result.filename}</span>
                  </div>
                </button>
              ))}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
