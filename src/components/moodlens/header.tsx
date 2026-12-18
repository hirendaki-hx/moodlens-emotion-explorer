import { Link } from "@tanstack/react-router";
import { Brain, Sparkles } from "lucide-react";
import { ServiceStatus } from "@/components/moodlens/service-status";
export function Header() {
  return (
    <header className="site-header">
      <Link to="/" className="brand" aria-label="MoodLens home">
        <span className="brand-icon">
          <Brain size={34} strokeWidth={1.7} />
        </span>
        <span>
          Mood<span className="text-primary">Lens</span>
        </span>
      </Link>
      <nav aria-label="Main navigation" className="header-nav">
        <Link to="/how-it-works" activeProps={{ className: "text-primary" }}>
          How It Works
        </Link>
        <Link to="/about" activeProps={{ className: "text-primary" }}>
          About
        </Link>
        <span className="nav-divider" aria-hidden="true" />
        <div className="nav-meta">
          <span className="tech-badge">
            <Sparkles size={14} fill="currentColor" /> NLP + Machine Learning
          </span>
          <ServiceStatus />
        </div>
      </nav>
    </header>
  );
}
