import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  ArrowRight,
  CircleAlert,
  Lightbulb,
  LoaderCircle,
  MessageSquareText,
  Sparkles,
  Trash2,
} from "lucide-react";
import { AiAssistant } from "@/components/moodlens/ai-assistant";
import { EmotionAnalysis } from "@/components/moodlens/emotion-analysis";
import {
  emotionDetails,
  emotions,
  predictEmotion,
  textSchema,
  type Prediction,
} from "@/lib/emotions";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "MoodLens — Understand the emotion behind your words" },
      {
        name: "description",
        content:
          "Explore six emotions in your words with MoodLens, an experimental NLP and machine learning application.",
      },
      { property: "og:title", content: "MoodLens — Emotion in every word" },
      {
        property: "og:description",
        content: "Write a sentence and explore its emotion with an educational NLP model.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});
function Index() {
  const [text, setText] = useState("");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [ready, setReady] = useState(false);
  const busy = useRef(false);
  const textarea = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    setReady(true);
  }, []);
  function changeText(value: string) {
    setText(value);
    setError("");
    setPrediction(null);
  }
  async function runPrediction(inputText: string): Promise<boolean> {
    if (busy.current) return false;
    busy.current = true;
    setLoading(true);
    setError("");
    setPrediction(null);
    try {
      setPrediction(await predictEmotion(inputText));
      return true;
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong. Please try again.");
      return false;
    } finally {
      busy.current = false;
      setLoading(false);
    }
  }
  async function analyze(event: FormEvent) {
    event.preventDefault();
    if (busy.current) return;
    const input = textSchema.safeParse(text);
    if (!input.success) {
      setError(input.error.issues[0]?.message ?? "Please write a sentence.");
      textarea.current?.focus();
      return;
    }
    await runPrediction(input.data);
  }
  async function acceptCorrection(correctedSentence: string): Promise<boolean> {
    if (busy.current) return false;
    setText(correctedSentence);
    setError("");
    setPrediction(null);
    return runPrediction(correctedSentence);
  }
  return (
    <main className="home-main">
      <div className="hero">
        <span className="hero-eyebrow">
          <span /> A little clarity, one sentence at a time
        </span>
        <h1>
          Understand the <span className="text-primary">emotion</span>
          <br className="mobile-break" /> behind your words.
        </h1>
        <p>Write a sentence and let our model explore the emotion it expresses.</p>
        <span className="hero-underline" aria-hidden="true" />
      </div>
      <div className="app-grid">
        <section className="app-card input-card" aria-labelledby="text-heading">
          <h2 id="text-heading" className="card-heading">
            <MessageSquareText size={24} fill="currentColor" className="message-icon" />
            Your text
          </h2>
          <form onSubmit={analyze}>
            <div className={`text-input-wrap ${error ? "has-error" : ""}`}>
              <label className="sr-only" htmlFor="emotion-text">
                Your text
              </label>
              <textarea
                ref={textarea}
                id="emotion-text"
                maxLength={500}
                placeholder="Write something about how you're feeling..."
                value={text}
                onChange={(event) => changeText(event.target.value)}
                disabled={loading}
                aria-invalid={!!error}
                aria-describedby={error ? "input-error text-counter" : "text-counter"}
              />
              <div className="input-tools">
                <span id="text-counter">
                  {text.length} <span>/ 500</span>
                </span>
                <button
                  type="button"
                  className="clear-button"
                  disabled={loading || !text}
                  onClick={() => {
                    changeText("");
                    textarea.current?.focus();
                  }}
                >
                  Clear <Trash2 size={15} />
                </button>
              </div>
            </div>
            <div className="examples-heading">
              <Lightbulb size={19} className="text-example-light" />
              <h3>Try an example</h3>
              <span>Not sure where to start?</span>
            </div>
            <div className="example-buttons">
              {emotions.map((emotion) => (
                <button
                  key={emotion}
                  type="button"
                  disabled={loading}
                  className={`example-button emotion-${emotion}`}
                  onClick={() => {
                    changeText(emotionDetails[emotion].example);
                    textarea.current?.focus();
                  }}
                >
                  <span aria-hidden="true">{emotionDetails[emotion].emoji}</span>
                  {emotionDetails[emotion].label}
                </button>
              ))}
            </div>
            {error && (
              <p id="input-error" className="input-error" role="alert">
                <CircleAlert size={17} className="shrink-0" />
                {error}
              </p>
            )}
            <button type="submit" className="analyze-button" disabled={!ready || loading}>
              {loading ? (
                <LoaderCircle size={19} className="animate-spin" />
              ) : (
                <Sparkles size={20} />
              )}
              <span>{loading ? "Analyzing…" : "Analyze Emotion"}</span>
              {!loading && <ArrowRight size={18} />}
            </button>
          </form>
        </section>
        <EmotionAnalysis prediction={prediction} loading={loading} />
      </div>
      <AiAssistant
        text={text}
        mlPrediction={prediction}
        mlLoading={loading}
        onAcceptCorrection={acceptCorrection}
      />
    </main>
  );
}
