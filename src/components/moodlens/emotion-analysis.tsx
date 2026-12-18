import { BarChart3, Brain, ListFilter, LoaderCircle, Sparkles } from "lucide-react";
import { emotionDetails, sortedScores, type Prediction } from "@/lib/emotions";
export function EmotionAnalysis({
  prediction,
  loading,
}: {
  prediction: Prediction | null;
  loading: boolean;
}) {
  return (
    <section
      className="app-card analysis-card"
      aria-labelledby="analysis-heading"
      aria-busy={loading}
    >
      <div className="analysis-head">
        <h2 id="analysis-heading" className="card-heading">
          <BarChart3 size={23} strokeWidth={2.5} /> Emotion analysis
        </h2>
        <span className="assistant-badge">Primary · Trained ML Model</span>
      </div>
      <div aria-live="polite" className="analysis-content">
        {loading ? (
          <div className="empty-analysis" role="status">
            <div className="empty-icon">
              <LoaderCircle size={40} className="animate-spin" />
            </div>
            <h3>Exploring your words…</h3>
            <p>The model is analyzing your text.</p>
          </div>
        ) : prediction ? (
          <>
            <div className="prediction-summary">
              <span
                className="prediction-emoji"
                role="img"
                aria-label={emotionDetails[prediction.predicted_emotion].label}
              >
                {emotionDetails[prediction.predicted_emotion].emoji}
              </span>
              <div>
                <h3>{emotionDetails[prediction.predicted_emotion].label}</h3>
                <span className="prediction-label">Top predicted emotion</span>
              </div>
            </div>
            <div className="scores-heading">
              <h3>
                <ListFilter size={18} />
                Model scores
              </h3>
              <span>Estimated scores · not certainty</span>
            </div>
            <div className="score-list">
              {sortedScores(prediction).map(({ emotion, percent }) => (
                <div className="score-row" key={emotion}>
                  <span>{emotionDetails[emotion].label}</span>
                  <div
                    className="score-track"
                    role="progressbar"
                    aria-label={`${emotionDetails[emotion].label} model score`}
                    aria-valuenow={percent}
                    aria-valuemin={0}
                    aria-valuemax={100}
                  >
                    <div
                      className={`score-fill emotion-${emotion}`}
                      style={{ width: `${percent}%` }}
                    />
                  </div>
                  <strong>{percent.toFixed(2)}%</strong>
                </div>
              ))}
            </div>
          </>
        ) : (
          <div className="empty-analysis">
            <div className="empty-art" aria-hidden="true">
              <span className="orbit orbit-one" />
              <span className="orbit orbit-two" />
              <div className="empty-icon">
                <Brain size={45} strokeWidth={1.4} />
              </div>
              <Sparkles size={20} className="empty-spark" />
            </div>
            <h3>Your emotion analysis will appear here.</h3>
            <p>
              A little insight starts with a few words.
              <br />
              Write a sentence and select Analyze Emotion.
            </p>
            <div className="empty-tags">
              <span>6 emotions</span>
              <span className="tag-dot" /> <span>One new perspective</span>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
