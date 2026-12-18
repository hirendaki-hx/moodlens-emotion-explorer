import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowRight, MessageSquareText, Brain, BarChart3 } from "lucide-react";
export const Route = createFileRoute("/how-it-works")({
  head: () => ({
    meta: [
      { title: "How It Works — MoodLens" },
      {
        name: "description",
        content: "Learn how MoodLens turns your text into six estimated emotion scores using NLP.",
      },
      { property: "og:title", content: "How MoodLens works" },
      {
        property: "og:description",
        content: "From your words to estimated emotion scores, in three simple steps.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: HowItWorks,
});
function HowItWorks() {
  return (
    <main className="info-main">
      <div className="hero">
        <span className="hero-eyebrow">FROM WORDS TO INSIGHT</span>
        <h1>
          A little science. <span className="text-primary">A new perspective.</span>
        </h1>
        <p>How MoodLens explores the emotion expressed in your text.</p>
      </div>
      <div className="info-steps">
        {[
          {
            Icon: MessageSquareText,
            title: "Write a sentence",
            text: "Share a thought, describe a moment, or choose an example. You can enter up to 500 characters.",
          },
          {
            Icon: Brain,
            title: "Let the model explore",
            text: "Your text is sent to the FastAPI service. The model uses word and character TF-IDF features with a calibrated SGD classifier to recognize emotional patterns.",
          },
          {
            Icon: BarChart3,
            title: "Discover the results",
            text: "See the predicted emotion and estimated scores for joy, sadness, anger, love, fear, and surprise, ordered from highest to lowest.",
          },
        ].map(({ Icon, title, text }, index) => (
          <section className="app-card info-step" key={title}>
            <span className="step-icon">
              <Icon size={25} />
            </span>
            <span className="step-number">0{index + 1}</span>
            <h2>{title}</h2>
            <p>{text}</p>
          </section>
        ))}
      </div>
      <p className="info-note">
        Language is nuanced. A sentence can express more than one emotion, and model scores are not
        certainty.
      </p>
      <Link className="info-cta" to="/">
        Try MoodLens <ArrowRight size={18} />
      </Link>
    </main>
  );
}
