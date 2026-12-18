import { useEffect, useState } from "react";
import { Check, CircleAlert, LoaderCircle, Sparkles, X } from "lucide-react";
import { emotionDetails, textSchema, type Prediction } from "@/lib/emotions";
import {
  analyzeWithGemini,
  correctSentence,
  type GeminiAnalysis,
  type GeminiCorrection,
} from "@/lib/gemini";

type AiAssistantProps = {
  text: string;
  mlPrediction: Prediction | null;
  mlLoading: boolean;
  onAcceptCorrection: (correctedSentence: string) => Promise<boolean>;
};

export function AiAssistant({
  text,
  mlPrediction,
  mlLoading,
  onAcceptCorrection,
}: AiAssistantProps) {
  const [correction, setCorrection] = useState<GeminiCorrection | null>(null);
  const [analysis, setAnalysis] = useState<GeminiAnalysis | null>(null);
  const [correcting, setCorrecting] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [applying, setApplying] = useState(false);
  const [correctionError, setCorrectionError] = useState("");
  const [analysisError, setAnalysisError] = useState("");
  const [notice, setNotice] = useState("");

  const currentText = text.trim();
  const validText = textSchema.safeParse(text).success;
  const activeCorrection =
    correction && correction.original_sentence === currentText ? correction : null;
  const activeAnalysis = analysis && analysis.analyzed_sentence === currentText ? analysis : null;

  useEffect(() => {
    setNotice("");
    setCorrectionError("");
    setAnalysisError("");
    setCorrection((current) =>
      current && current.original_sentence === text.trim() ? current : null,
    );
    setAnalysis((current) =>
      current && current.analyzed_sentence === text.trim() ? current : null,
    );
  }, [text]);

  async function handleCheckGrammar() {
    if (correcting) return;
    const parsed = textSchema.safeParse(text);
    if (!parsed.success) {
      setCorrectionError(parsed.error.issues[0]?.message ?? "Please write a sentence first.");
      return;
    }
    setCorrecting(true);
    setCorrectionError("");
    setNotice("");
    setCorrection(null);
    try {
      setCorrection(await correctSentence(parsed.data));
    } catch (error) {
      setCorrection(null);
      setCorrectionError(
        error instanceof Error ? error.message : "Gemini could not check grammar right now.",
      );
    } finally {
      setCorrecting(false);
    }
  }

  async function handleAnalyze() {
    if (analyzing) return;
    const parsed = textSchema.safeParse(text);
    if (!parsed.success) {
      setAnalysisError(parsed.error.issues[0]?.message ?? "Please write a sentence first.");
      return;
    }
    setAnalyzing(true);
    setAnalysisError("");
    setAnalysis(null);
    try {
      setAnalysis(await analyzeWithGemini(parsed.data));
    } catch (error) {
      setAnalysis(null);
      setAnalysisError(
        error instanceof Error
          ? error.message
          : "Gemini could not interpret this sentence right now.",
      );
    } finally {
      setAnalyzing(false);
    }
  }

  async function handleAccept() {
    if (!activeCorrection || !activeCorrection.correction_needed || applying || mlLoading) return;
    setApplying(true);
    setCorrectionError("");
    setNotice("");
    try {
      const analyzed = await onAcceptCorrection(activeCorrection.corrected_sentence);
      setCorrection(null);
      setAnalysis(null);
      setNotice(
        analyzed
          ? "Correction applied. The accepted sentence was sent to the ML model."
          : "Correction applied, but the ML model could not analyze it. Please try Analyze Emotion again.",
      );
    } catch {
      setCorrectionError("The correction could not be applied. Please try again.");
    } finally {
      setApplying(false);
    }
  }

  function handleReject() {
    if (!activeCorrection) return;
    setCorrection(null);
    setCorrectionError("");
    setNotice("Correction rejected. Your original sentence was kept.");
  }

  return (
    <section className="app-card ai-assistant-card" aria-labelledby="ai-assistant-heading">
      <div className="ai-assistant-head">
        <h2 id="ai-assistant-heading" className="card-heading">
          <Sparkles size={22} /> AI assistant
        </h2>
        <span className="assistant-badge">Optional · Google Gemini</span>
      </div>
      <p className="ai-assistant-intro">
        These optional AI-assisted tools call Gemini only when you select them. The trained ML model
        remains the primary classifier.
      </p>
      <div className="assistant-grid">
        <section className="assistant-panel" aria-labelledby="grammar-heading">
          <div>
            <h3 id="grammar-heading">Grammar correction</h3>
            <p>
              Fix spelling and grammar while preserving your emotion and intensity. Nothing changes
              until you accept.
            </p>
          </div>
          <button
            type="button"
            className="assistant-action"
            onClick={handleCheckGrammar}
            disabled={!validText || correcting}
          >
            {correcting ? <LoaderCircle size={15} className="animate-spin" /> : <Check size={15} />}
            {correcting ? "Checking grammar…" : "Check grammar"}
          </button>
          {correctionError && (
            <p className="assistant-error" role="alert">
              <CircleAlert size={15} className="shrink-0" />
              {correctionError}
            </p>
          )}
          {notice && (
            <p className="assistant-notice" role="status">
              {notice}
            </p>
          )}
          {activeCorrection && (
            <div className="assistant-result">
              <div className="sentence-compare">
                <span className="sentence-label">Original</span>
                <p className="sentence-box">{activeCorrection.original_sentence}</p>
              </div>
              {activeCorrection.correction_needed ? (
                <>
                  <div className="sentence-compare">
                    <span className="sentence-label">Suggested correction</span>
                    <p className="sentence-box">{activeCorrection.corrected_sentence}</p>
                  </div>
                  <p className="assistant-note">
                    Review this suggestion. Your original text is not changed until you accept it.
                  </p>
                  <div className="assistant-actions">
                    <button
                      type="button"
                      className="assistant-action assistant-accept"
                      onClick={handleAccept}
                      disabled={applying || mlLoading}
                    >
                      {applying ? (
                        <LoaderCircle size={15} className="animate-spin" />
                      ) : (
                        <Check size={15} />
                      )}
                      {applying ? "Applying…" : "Accept correction"}
                    </button>
                    <button
                      type="button"
                      className="assistant-action assistant-reject"
                      onClick={handleReject}
                      disabled={applying}
                    >
                      <X size={15} /> Reject
                    </button>
                  </div>
                </>
              ) : (
                <p className="assistant-note">
                  No grammar changes suggested. Your sentence stays as written.
                </p>
              )}
            </div>
          )}
        </section>

        <section className="assistant-panel" aria-labelledby="gemini-heading">
          <div>
            <h3 id="gemini-heading">Gemini&apos;s second opinion</h3>
            <p>
              A separate AI-assisted interpretation. It is shown beside the ML result and never
              replaces it.
            </p>
          </div>
          <button
            type="button"
            className="assistant-action"
            onClick={handleAnalyze}
            disabled={!validText || analyzing}
          >
            {analyzing ? (
              <LoaderCircle size={15} className="animate-spin" />
            ) : (
              <Sparkles size={15} />
            )}
            {analyzing ? "Asking Gemini…" : "Get second opinion"}
          </button>
          {analysisError && (
            <p className="assistant-error" role="alert">
              <CircleAlert size={15} className="shrink-0" />
              {analysisError}
            </p>
          )}
          {activeAnalysis && (
            <div className="assistant-result" aria-live="polite">
              <div className="gemini-verdict">
                <span
                  className="gemini-emoji"
                  role="img"
                  aria-label={emotionDetails[activeAnalysis.predicted_emotion].label}
                >
                  {emotionDetails[activeAnalysis.predicted_emotion].emoji}
                </span>
                <div>
                  <strong>{emotionDetails[activeAnalysis.predicted_emotion].label}</strong>
                  <span className="gemini-confidence">Confidence: {activeAnalysis.confidence}</span>
                </div>
              </div>
              <p className="assistant-explanation">{activeAnalysis.explanation}</p>
              {mlPrediction ? (
                mlPrediction.predicted_emotion === activeAnalysis.predicted_emotion ? (
                  <p className="assistant-agreement">
                    Both systems predict {emotionDetails[activeAnalysis.predicted_emotion].label}.
                  </p>
                ) : (
                  <div className="assistant-disagreement" role="status">
                    <strong>The ML model and Gemini disagree.</strong>
                    <p>
                      ML model: {emotionDetails[mlPrediction.predicted_emotion].label} · Gemini:{" "}
                      {emotionDetails[activeAnalysis.predicted_emotion].label}
                    </p>
                    <p>
                      Both predictions are shown separately. The ML model remains the primary
                      result; Gemini&apos;s view is an AI-assisted interpretation of the wording.
                    </p>
                  </div>
                )
              ) : (
                <p className="assistant-note">
                  Run Analyze Emotion to compare this AI-assisted view with the ML model.
                </p>
              )}
              <p className="assistant-disclaimer">
                <CircleAlert size={14} className="shrink-0" />
                <span>
                  {activeAnalysis.disclaimer} Gemini does not provide probability percentages.
                </span>
              </p>
            </div>
          )}
        </section>
      </div>
    </section>
  );
}
