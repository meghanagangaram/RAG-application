import React, { useEffect, useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Database,
  FileText,
  Layers,
  Loader2,
  Search,
  Settings2,
  Sparkles,
  Upload,
} from 'lucide-react';
import './styles.css';

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

function App() {
  const [stats, setStats] = useState({ chunks: 0, sources: [] });
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [question, setQuestion] = useState('');
  const [searchType, setSearchType] = useState('hybrid');
  const [rerank, setRerank] = useState(true);
  const [k, setK] = useState(5);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');

  const sourceLabel = useMemo(() => {
    if (!stats.sources?.length) return 'No sources indexed';
    if (stats.sources.length === 1) return stats.sources[0];
    return `${stats.sources.length} sources indexed`;
  }, [stats.sources]);

  async function refreshStats() {
    const response = await fetch(`${API_BASE}/api/stats`);
    if (response.ok) setStats(await response.json());
  }

  useEffect(() => {
    refreshStats().catch(() => setError('Start the Python API on port 8000.'));
  }, []);

  async function handleUpload(event) {
    event.preventDefault();
    if (!file) return;

    setUploading(true);
    setError('');
    setNotice('');

    const form = new FormData();
    form.append('file', file);

    try {
      const response = await fetch(`${API_BASE}/api/documents`, {
        method: 'POST',
        body: form,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Upload failed.');
      setNotice(`${data.filename} indexed with ${data.chunks_added} chunks.`);
      setStats(data.stats);
      setFile(null);
      event.target.reset();
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  }

  async function handleQuery(event) {
    event.preventDefault();
    if (!question.trim()) return;

    setBusy(true);
    setError('');
    setNotice('');

    try {
      const response = await fetch(`${API_BASE}/api/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: question.trim(),
          search_type: searchType,
          rerank,
          k,
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Query failed.');
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="app-shell">
      <section className="workspace">
        <header className="topbar">
          <div>
            <h1>RAG Workspace</h1>
            <p>Clean, chunk, embed, store, retrieve, and rank document context.</p>
          </div>
          <div className="status-pill" title="ChromaDB collection status">
            <Database size={18} />
            <span>{stats.chunks} chunks</span>
          </div>
        </header>

        <section className="metrics-grid" aria-label="Index summary">
          <div className="metric">
            <Layers size={20} />
            <div>
              <span>Indexed Chunks</span>
              <strong>{stats.chunks}</strong>
            </div>
          </div>
          <div className="metric">
            <FileText size={20} />
            <div>
              <span>Sources</span>
              <strong>{sourceLabel}</strong>
            </div>
          </div>
          <div className="metric">
            <Sparkles size={20} />
            <div>
              <span>Tracing</span>
              <strong>LangSmith Ready</strong>
            </div>
          </div>
        </section>

        {notice && <div className="notice success">{notice}</div>}
        {error && <div className="notice error">{error}</div>}

        <section className="main-grid">
          <form className="panel upload-panel" onSubmit={handleUpload}>
            <div className="panel-heading">
              <Upload size={20} />
              <h2>Index Documents</h2>
            </div>
            <input
              type="file"
              accept=".txt,.pdf"
              onChange={(event) => setFile(event.target.files?.[0] || null)}
            />
            <button className="primary-button" disabled={!file || uploading}>
              {uploading ? <Loader2 className="spin" size={18} /> : <Upload size={18} />}
              <span>{uploading ? 'Indexing' : 'Upload and Index'}</span>
            </button>
          </form>

          <form className="panel query-panel" onSubmit={handleQuery}>
            <div className="panel-heading">
              <Search size={20} />
              <h2>Ask a Question</h2>
            </div>
            <div className="query-box">
              <input
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder="Ask about your indexed documents..."
              />
              <button className="primary-button" disabled={busy || !question.trim()}>
                {busy ? <Loader2 className="spin" size={18} /> : <Search size={18} />}
                <span>Search</span>
              </button>
            </div>

            <div className="controls">
              <label>
                <Settings2 size={16} />
                <select value={searchType} onChange={(event) => setSearchType(event.target.value)}>
                  <option value="hybrid">Hybrid</option>
                  <option value="similarity">Similarity</option>
                  <option value="keyword">Keyword</option>
                  <option value="mmr">MMR</option>
                </select>
              </label>
              <label>
                Results
                <input
                  type="number"
                  min="1"
                  max="20"
                  value={k}
                  onChange={(event) => setK(Number(event.target.value))}
                />
              </label>
              <label className="switch">
                <input
                  type="checkbox"
                  checked={rerank}
                  onChange={(event) => setRerank(event.target.checked)}
                />
                <span />
                Re-rank
              </label>
            </div>
          </form>
        </section>

        <section className="results-region">
          {!result ? (
            <div className="empty-state">
              <Search size={26} />
              <p>Ask a question to retrieve ranked context chunks.</p>
            </div>
          ) : (
            <>
              <article className="answer-panel">
                <span>{result.search_type} search {result.rerank ? 'with reranking' : 'without reranking'}</span>
                <h2>{result.question}</h2>
                <p>{result.answer}</p>
              </article>

              <div className="chunk-list">
                {result.chunks.map((chunk) => (
                  <article className="chunk-card" key={`${chunk.source}-${chunk.rank}`}>
                    <div className="chunk-meta">
                      <strong>#{chunk.rank}</strong>
                      <span>Score {chunk.score.toFixed(4)}</span>
                      <span>{chunk.source}</span>
                      {chunk.chunk_index !== null && <span>Chunk {chunk.chunk_index}</span>}
                    </div>
                    <p>{chunk.content}</p>
                  </article>
                ))}
              </div>
            </>
          )}
        </section>
      </section>
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App />);
