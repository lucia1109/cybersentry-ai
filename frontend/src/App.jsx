
import { useEffect, useState } from "react";
import "./styles.css";

const API_BASE =
  import.meta.env.VITE_API_BASE_URL ||
  "http://127.0.0.1:8001/api/v1";
  
export default function App() {
  const [apiStatus, setApiStatus] = useState("Checking API...");
  const [emailText, setEmailText] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((response) => {
        if (!response.ok) throw new Error("API unavailable");
        return response.json();
      })
      .then((data) => {
        setApiStatus(
          data.status === "healthy" ? "Connected" : "Unknown"
        );
      })
      .catch(() => setApiStatus("Not connected"));
  }, []);

  async function handleAnalyse() {
    if (!emailText.trim()) {
      setError("Please paste an email before starting the analysis.");
      setResult(null);
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          email_text: emailText.trim(),
        }),
      });

      if (!response.ok) {
        throw new Error(`Analysis failed (HTTP ${response.status}).`);
      }

      const data = await response.json();

      if (
        !["Phishing Email", "Safe Email"].includes(data.prediction)
      ) {
        throw new Error("The API returned an unexpected prediction.");
      }

      setResult(data);
    } catch (err) {
      setError(
        err.message === "Failed to fetch"
          ? "Unable to reach the prediction service. Check that the backend is running on port 8001."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  }

  function clearAnalysis() {
    setEmailText("");
    setResult(null);
    setError("");
  }

  const isPhishing = result?.prediction === "Phishing Email";

  return (
    <main className="shell">
      <header className="topbar">
        <div className="brand-mark">CS</div>

        <div>
          <p className="eyebrow">SECURITY INTELLIGENCE PLATFORM</p>
          <h1>
            CyberSentry <span>AI</span>
          </h1>
        </div>

        <div className="status">
          <i className={apiStatus === "Connected" ? "online" : "offline"} />
          API: {apiStatus}
        </div>
      </header>

      <section className="intro">
        <p className="eyebrow">EMAIL THREAT DETECTION</p>
        <h2>Security starts with knowing what to trust.</h2>
        <p className="muted">
          Analyse suspicious email communications using machine
          learning to identify potential phishing threats and
          support informed security decisions.
        </p>
      </section>

      <section className="analysis-section">
        <div className="section-heading">
          <div>
            <p className="eyebrow">THREAT ANALYSIS</p>
            <h3>Analyse an email</h3>
          </div>
          <span className="pill good">Linear SVM Engine</span>
        </div>

        <div className="panel analysis-panel">
          <label htmlFor="email-content">Email content</label>

          <p className="muted">
            Paste the complete email message you want CyberSentry AI
            to examine.
          </p>

          <textarea
            id="email-content"
            value={emailText}
            onChange={(event) => {
              setEmailText(event.target.value);
              setError("");
              setResult(null);
            }}
            placeholder="Paste suspicious email content here..."
            disabled={loading}
          />

          <div className="input-footer">
            <span>{emailText.length.toLocaleString()} characters</span>

            <button
              className="clear-button"
              onClick={clearAnalysis}
              disabled={loading || (!emailText && !result && !error)}
            >
              Clear
            </button>
          </div>

          <button
            className="analyse-button"
            onClick={handleAnalyse}
            disabled={loading || apiStatus !== "Connected"}
          >
            {loading ? "Analysing email..." : "Analyse Email"}
          </button>

          {apiStatus !== "Connected" && (
            <p className="helper-text">
              Waiting for the backend connection. Make sure the
              FastAPI server is running on port 8001.
            </p>
          )}

          {error && (
            <div className="message error-message" role="alert">
              <strong>Analysis could not be completed</strong>
              <p>{error}</p>
            </div>
          )}

          {result && (
            <div
              className={`result-card ${
                isPhishing ? "phishing-result" : "safe-result"
              }`}
              aria-live="polite"
            >
              <div className="result-heading">
                <div>
                  <p className="eyebrow">ANALYSIS RESULT</p>
                  <h3>
                    {isPhishing
                      ? "Potential phishing detected"
                      : "Email classified as safe"}
                  </h3>
                </div>

                <span className="result-icon">
                  {isPhishing ? "!" : "✓"}
                </span>
              </div>

              <p className="result-description">
                {isPhishing
                  ? "The machine-learning model has classified this email as phishing. Treat its contents and links with caution."
                  : "The machine-learning model has classified this email as safe. This does not guarantee that the email is completely free of threats."}
              </p>

              <div className="result-details">
                <div>
                  <span>Classification</span>
                  <strong>{result.prediction}</strong>
                </div>

                <div>
                  <span>Decision score</span>
                  <strong>{result.decision_score.toFixed(4)}</strong>
                </div>

                <div>
                  <span>Detection model</span>
                  <strong>{result.model}</strong>
                </div>
              </div>

              <p className="score-note">
                The decision score is the model's raw classification
                score, not a probability or confidence percentage.
              </p>
            </div>
          )}
        </div>
      </section>

      <section className="grid">
        <article className="panel">
          <p className="eyebrow">BACKEND SERVICE</p>
          <h3>{apiStatus}</h3>
          <p className="muted">FastAPI prediction service</p>
          <span className={`pill ${apiStatus === "Connected" ? "good" : "pending"}`}>
            {apiStatus}
          </span>
        </article>

        <article className="panel">
          <p className="eyebrow">NLP ENGINE</p>
          <h3>Operational</h3>
          <p className="muted">
            Email normalisation and spaCy tokenisation.
          </p>
          <span className="pill good">Integrated</span>
        </article>

        <article className="panel">
          <p className="eyebrow">MACHINE LEARNING</p>
          <h3>Linear SVM</h3>
          <p className="muted">
            TF-IDF based phishing email classification.
          </p>
          <span className="pill good">Integrated</span>
        </article>
      </section>

      <section className="panel next">
        <p className="eyebrow">PROJECT ROADMAP</p>
        <h3>Development progress</h3>

        <ol>
          <li className="done">Project foundation and architecture</li>
          <li className="done">Dataset preparation and NLP pipeline</li>
          <li className="done">Machine-learning model training</li>
          <li className="done">Backend and prediction API integration</li>
          <li>LLM incident analysis</li>
          <li>Authentication and privacy controls</li>
          <li>End-to-end testing and deployment</li>
        </ol>
      </section>

      <footer>
        CyberSentry AI <span>·</span> Research and development prototype
      </footer>
    </main>
  );
}
