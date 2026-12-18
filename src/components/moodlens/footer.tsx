import { Heart, Info } from "lucide-react";
export function Footer() {
  return (
    <footer className="site-footer">
      <p className="disclaimer">
        <Info size={16} fill="currentColor" className="shrink-0 text-primary" />
        <span>
          Experimental educational model. Predictions may be incorrect and are not a psychological
          assessment.
        </span>
      </p>
      <div className="footer-line">
        <span />
        <p>
          Built with NLP &amp; Machine Learning{" "}
          <Heart size={14} fill="currentColor" className="text-primary" />
        </p>
        <span />
      </div>
    </footer>
  );
}
