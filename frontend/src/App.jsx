import React, { useRef, useState } from 'react';
import portfolioLogo from './portfolio-logo.png';

const SAMPLE = `PROFESSIONAL EXPERIENCE
Data Analyst
Analyzed datasets using Python and SQL to identify trends and create reports.
Built dashboards and communicated insights to business stakeholders.

SKILLS
Python, SQL, data visualization, statistical analysis, reporting

EDUCATION
Bachelor's degree in computer science`;

function Icon({ name, size = 20, className = '' }) {
  const paths = {
    spark: <><path d="M12 3.5 13.8 9l5.7 2-5.7 2L12 18.5 10.2 13l-5.7-2 5.7-2L12 3.5Z" /><path d="m19 4 .5 1.5L21 6l-1.5.5L19 8l-.5-1.5L17 6l1.5-.5L19 4ZM5 16l.5 1.5L7 18l-1.5.5L5 20l-.5-1.5L3 18l1.5-.5L5 16Z" /></>,
    upload: <><path d="M12 16V4m-4 4 4-4 4 4" /><path d="M5 15v4a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-4" /></>,
    file: <><path d="M6 3.5h8l4 4V20H6z" /><path d="M14 3.5V8h4M9 12h6M9 15h6" /></>,
    arrow: <><path d="M4 12h15m-5-5 5 5-5 5" /></>,
    shield: <><path d="M12 3 5.5 5.5v5c0 4 2.8 7.3 6.5 9 3.7-1.7 6.5-5 6.5-9v-5L12 3Z" /><path d="m9 11.5 2 2 4-4" /></>,
    check: <path d="m5 12 4.5 4.5L19 7" />,
    chevron: <path d="m9 18 6-6-6-6" />,
    close: <path d="m6 6 12 12M18 6 6 18" />,
  };
  return <svg className={className} width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>;
}

function App() {
  const [mode, setMode] = useState('pdf');
  const [file, setFile] = useState(null);
  const [text, setText] = useState('');
  const [results, setResults] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef(null);

  function chooseFile(next) {
    setResults(null);
    setError('');
    if (!next) return;
    if (!next.name.toLowerCase().endsWith('.pdf')) {
      setFile(null);
      setError('Please choose a PDF file.');
    } else if (next.size > 5 * 1024 * 1024) {
      setFile(null);
      setError('The PDF must be 5 MB or smaller.');
    } else {
      setFile(next);
    }
    if (fileInput.current) fileInput.current.value = '';
  }

  function changeMode(next) {
    setMode(next);
    setResults(null);
    setError('');
  }

  async function submit(event) {
    event.preventDefault();
    setError('');
    setResults(null);
    if (mode === 'pdf' && !file) {
      setError('Choose a PDF resume to continue.');
      return;
    }
    if (mode === 'text' && text.trim().length < 40) {
      setError('Please enter at least 40 characters of resume text.');
      return;
    }
    const body = new FormData();
    if (mode === 'pdf') body.append('file', file);
    else body.append('text', text);
    setLoading(true);
    try {
      const response = await fetch('/api/recommendations', { method: 'POST', body });
      if (!response.ok) {
        const contentType = response.headers.get('content-type') || '';
        const message = contentType.includes('application/json') ? await response.json() : null;
        throw new Error(typeof message?.detail === 'string' ? message.detail : 'The server could not process your resume. Please try again.');
      }
      const data = await response.json();
      setResults(data.results);
    } catch (requestError) {
      setError(requestError instanceof TypeError
        ? 'Could not reach the local API. Make sure the backend is running.'
        : requestError.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="/" aria-label="NOC Career Mapper home">
            <img className="brand-mark" src={portfolioLogo} alt="" />
            <span>NOC <span className="brand-light">Career Mapper</span></span>
          </a>
          <span className="prototype-label"><span /> PROTOTYPE</span>
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="hero-content">
            <div className="eyebrow"><span className="eyebrow-line" /> A DIFFERENT WAY TO EXPLORE</div>
            <h1>Your experience has<br /><em>more than one path.</em></h1>
            <p>Discover Canadian occupation groups that align with your skills and experience.</p>
            <div className="hero-note"><Icon name="spark" size={16} /> Powered by NOC 2021 occupation matching</div>
          </div>
          <div className="hero-art" aria-hidden="true">
            <span className="art-ring ring-one" /><span className="art-ring ring-two" /><span className="art-ring ring-three" />
            <span className="art-cross cross-one">+</span><span className="art-cross cross-two">+</span>
            <span className="art-dot" /><span className="art-label">YOUR NEXT<br />DIRECTION <span>↗</span></span>
          </div>
        </section>

        <div className="workspace-heading">
          <div><div className="section-kicker">LET’S FIND YOUR FIT</div><h2>Start with your resume</h2></div>
          <p>Two steps from experience to possibilities.</p>
        </div>

        <div className="workspace">
          <section className="panel input-panel" aria-labelledby="input-heading">
            <div className="panel-heading">
              <span className="step-number">01</span>
              <div><h3 id="input-heading">Add your experience</h3><p>Choose how you’d like to share it.</p></div>
            </div>

            <form onSubmit={submit}>
              <div className="mode-tabs" role="group" aria-label="Resume input method">
                <button type="button" className={mode === 'pdf' ? 'active' : ''} aria-pressed={mode === 'pdf'} onClick={() => changeMode('pdf')} disabled={loading}><Icon name="file" size={17} /> Upload PDF</button>
                <button type="button" className={mode === 'text' ? 'active' : ''} aria-pressed={mode === 'text'} onClick={() => changeMode('text')} disabled={loading}><span className="text-icon">T</span> Paste text</button>
              </div>

              {mode === 'pdf' ? (
                <div
                  className={`upload-zone ${dragging ? 'dragging' : ''} ${file ? 'has-file' : ''}`}
                  onDragOver={(event) => { event.preventDefault(); if (!loading) setDragging(true); }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(event) => { event.preventDefault(); setDragging(false); if (!loading) chooseFile(event.dataTransfer.files[0]); }}
                >
                  <input ref={fileInput} id="resume-file" className="visually-hidden" type="file" accept=".pdf,application/pdf" onChange={(event) => chooseFile(event.target.files[0])} disabled={loading} />
                  <div className="upload-icon"><Icon name={file ? 'check' : 'upload'} size={23} /></div>
                  {file ? (
                    <><strong className="file-name">{file.name}</strong><span>Ready to analyze · {(file.size / 1024).toFixed(0)} KB</span><button type="button" className="link-button" onClick={() => setFile(null)} disabled={loading}>Remove file</button></>
                  ) : (
                    <><strong>Drop your resume here</strong><span>or <label className="browse-link" htmlFor="resume-file" tabIndex={0} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); fileInput.current?.click(); } }}>browse files</label></span><small>PDF only · Up to 5 MB</small></>
                  )}
                </div>
              ) : (
                <div className="text-area-wrap">
                  <label htmlFor="resume-text">Resume text</label>
                  <textarea id="resume-text" maxLength={100000} placeholder="Paste your work experience, skills, and education here..." value={text} onChange={(event) => { setText(event.target.value); setResults(null); setError(''); }} disabled={loading} />
                  <div className="text-footer"><button type="button" className="link-button" onClick={() => { setText(SAMPLE); setResults(null); setError(''); }} disabled={loading}>Try an example</button><span>{text.length.toLocaleString()} / 100,000</span></div>
                </div>
              )}
              {error && <div className="error-message" role="alert">{error}</div>}
              <button className="primary-button" type="submit" disabled={loading}>
                {loading ? <><span className="spinner" /> Finding your matches...</> : <>Explore my matches <Icon name="arrow" size={18} /></>}
              </button>
              {loading && <p className="loading-note" role="status">The first search may take a little longer while the server prepares.</p>}
            </form>

            <div className="privacy-note"><Icon name="shield" size={19} /><p><strong>Resume privacy.</strong> Your resume is processed by the server running this app. If it is hosted elsewhere, your resume is sent to that server.</p></div>
          </section>

          <section className="panel results-panel" aria-labelledby="results-heading">
            <div className="panel-heading">
              <span className="step-number">02</span>
              <div><h3 id="results-heading">Explore your matches</h3><p>See where your experience could take you.</p></div>
              {results && <span className="result-count">{results.length} RESULTS</span>}
            </div>
            {!results ? (
              <div className="empty-state">
                <div className="empty-illustration" aria-hidden="true"><div className="empty-orbit orbit-1" /><div className="empty-orbit orbit-2" /><div className="empty-center"><Icon name="spark" size={31} /></div><span className="orbit-dot dot-1" /><span className="orbit-dot dot-2" /></div>
                <h4>Your possibilities await</h4>
                <p>Add your resume and we’ll look for NOC occupations that match your experience.</p>
                <div className="empty-tags"><span>YOUR SKILLS</span><span>YOUR EXPERIENCE</span><span>NEW DIRECTIONS</span></div>
              </div>
            ) : (
              <div className="results-content" aria-live="polite">
                <p className="results-intro">Here are your closest occupation groups, ranked by the model.</p>
                <div className="result-list">
                  {results.map((result, index) => (
                    <details className="result-card" key={result.noc_code}>
                      <summary>
                        <span className="result-index">{String(index + 1).padStart(2, '0')}</span>
                        <span className="result-title"><strong>{result.title}</strong><span>NOC {result.noc_code}</span></span>
                        <span className="result-chevron"><Icon name="chevron" size={18} /></span>
                      </summary>
                      <div className="result-details">
                        {result.illustrative_examples && <div><h5>EXAMPLE JOB TITLES</h5><p>{result.illustrative_examples}</p></div>}
                        {result.employment_requirements && <div><h5>EMPLOYMENT REQUIREMENTS</h5><p>{result.employment_requirements}</p></div>}
                      </div>
                    </details>
                  ))}
                </div>
                <p className="disclaimer">These are suggestions, not eligibility or credential assessments. Review the official NOC requirements for each occupation.</p>
              </div>
            )}
          </section>
        </div>
        <div className="bottom-note"><span>MADE FOR EXPLORATION</span><span>NOC 2021 VERSION 1.0</span></div>
      </main>
      <footer><span>NOC Career Mapper <span className="footer-dot">·</span> Prototype</span><span>Find a new direction, one skill at a time.</span></footer>
    </div>
  );
}

export default App;
