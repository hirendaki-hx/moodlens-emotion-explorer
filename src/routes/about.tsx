import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowRight, Brain } from "lucide-react";
export const Route = createFileRoute("/about")({
  head: () => ({
    meta: [
      { title: "About — MoodLens" },
      {
        name: "description",
        content:
          "MoodLens is an educational machine learning portfolio project for exploring emotions in text.",
      },
      { property: "og:title", content: "About MoodLens" },
      {
        property: "og:description",
        content: "An educational exploration of language, emotion, and machine learning.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: About,
});
function About() {
  return (
    <main className="info-main">
      <div className="hero">
        <span className="hero-eyebrow">LANGUAGE MEETS MACHINE LEARNING</span>
        <h1>
          Behind the words. <span className="text-primary">Beyond the surface.</span>
        </h1>
        <p>A small exploration of the emotions that make language human.</p>
      </div>
      <section className="app-card about-card">
        <span className="step-icon">
          <Brain size={30} />
        </span>
        <h2>Meet MoodLens</h2>
        <p>
          MoodLens is an experimental, educational NLP project that explores the emotion expressed
          in a sentence. It brings a trained machine learning model into a simple, approachable
          interface.
        </p>
        <p>
          The model combines word-level and character-level TF-IDF features with a class-balanced
          SGD classifier and sigmoid calibration. It classifies text into six emotions: joy,
          sadness, anger, love, fear, and surprise.
        </p>
        <h3>A useful exploration, not an assessment</h3>
        <p>
          Emotion is personal and context matters. Predictions can be incorrect, and estimated model
          scores should never be interpreted as a diagnosis, a psychological assessment, or a
          complete understanding of how someone feels.
        </p>
        <Link className="info-cta" to="/">
          Explore your words <ArrowRight size={18} />
        </Link>
      </section>
    </main>
  );
}
