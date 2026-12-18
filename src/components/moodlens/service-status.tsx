import { useEffect, useRef, useState } from "react";
import {
  STATUS_POLL_INTERVAL_MS,
  apiBaseUrl,
  getServiceStatus,
  statusEndpoint,
  type ServiceStatusData,
  type StatusColor,
} from "@/lib/gemini";

type ServiceKey = "backend" | "gemini";

type BackendView = {
  color: StatusColor;
  statusLabel: string;
  reachable: string;
  modelLoaded: string;
  endpoint: string;
  lastCheck: string;
  message: string;
};

type GeminiView = {
  color: StatusColor;
  statusLabel: string;
  configured: string;
  verified: string;
  model: string;
  lastCheck: string;
  message: string;
};

function formatCheckTime(value: string | null): string {
  if (!value) return "Not yet verified";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Unknown";
  return date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function displayEndpoint(): string {
  const base = apiBaseUrl();
  if (base) return statusEndpoint(base);
  const origin = typeof window !== "undefined" ? window.location.origin : "";
  return `${origin}/status`;
}

function backendStatusLabel(color: StatusColor): string {
  if (color === "green") return "Operational";
  if (color === "yellow") return "Degraded";
  return "Unavailable";
}

function geminiStatusLabel(gemini: ServiceStatusData["gemini"]): string {
  if (gemini.status === "green") return "Operational";
  if (gemini.status === "red") return "Unavailable";
  if (!gemini.configured) return "Not configured";
  if (gemini.connection_status === "not_verified") return "Not verified";
  return "Degraded";
}

export function ServiceStatus({
  pollIntervalMs = STATUS_POLL_INTERVAL_MS,
}: {
  pollIntervalMs?: number;
}) {
  const [data, setData] = useState<ServiceStatusData | null>(null);
  const [connectionFailed, setConnectionFailed] = useState(false);
  const [lastGoodCheck, setLastGoodCheck] = useState<string | null>(null);
  const [open, setOpen] = useState<ServiceKey | null>(null);
  const [pinned, setPinned] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const closeTimer = useRef<number | null>(null);
  const buttonsRef = useRef<Record<ServiceKey, HTMLButtonElement | null>>({
    backend: null,
    gemini: null,
  });

  useEffect(() => {
    let cancelled = false;
    let inFlight = false;

    async function refresh() {
      if (inFlight) return;
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      inFlight = true;
      try {
        const next = await getServiceStatus();
        if (cancelled) return;
        setData(next);
        setConnectionFailed(false);
        setLastGoodCheck(next.checked_at);
      } catch {
        if (cancelled) return;
        setConnectionFailed(true);
      } finally {
        inFlight = false;
      }
    }

    void refresh();
    const timer = window.setInterval(() => {
      void refresh();
    }, pollIntervalMs);
    const onVisibility = () => {
      if (document.visibilityState === "visible") void refresh();
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [pollIntervalMs]);

  useEffect(() => {
    if (!open) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      const current = open;
      setOpen(null);
      setPinned(false);
      if (current) buttonsRef.current[current]?.focus();
    }
    function onOutside(event: Event) {
      if (event.target instanceof Node && containerRef.current?.contains(event.target)) return;
      setOpen(null);
      setPinned(false);
    }
    document.addEventListener("keydown", onKeyDown);
    document.addEventListener("pointerdown", onOutside);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("pointerdown", onOutside);
    };
  }, [open]);

  function clearCloseTimer() {
    if (closeTimer.current !== null) {
      window.clearTimeout(closeTimer.current);
      closeTimer.current = null;
    }
  }

  useEffect(() => {
    return () => clearCloseTimer();
  }, []);

  function handleMouseEnter(key: ServiceKey) {
    clearCloseTimer();
    if (pinned) return;
    setOpen(key);
  }

  function handleMouseLeave() {
    clearCloseTimer();
    if (pinned) return;
    closeTimer.current = window.setTimeout(() => {
      closeTimer.current = null;
      setOpen(null);
    }, 180);
  }

  function toggle(key: ServiceKey) {
    clearCloseTimer();
    if (open === key && pinned) {
      setOpen(null);
      setPinned(false);
      return;
    }
    setOpen(key);
    setPinned(true);
  }

  const endpoint = displayEndpoint();
  const checking = !data && !connectionFailed;

  let backendView: BackendView;
  let geminiView: GeminiView;

  if (connectionFailed) {
    backendView = {
      color: "red",
      statusLabel: "Unavailable",
      reachable: "No",
      modelLoaded: "Unknown",
      endpoint,
      lastCheck: lastGoodCheck ? formatCheckTime(lastGoodCheck) : "Not available yet",
      message:
        "FastAPI is not reachable. Check that the backend is running and that VITE_API_BASE_URL points to it.",
    };
    geminiView = {
      color: "yellow",
      statusLabel: "Not verified",
      configured: "Unknown",
      verified: "No",
      model: "Not verified",
      lastCheck: "Not available yet",
      message: "Gemini status cannot be verified while the backend is unreachable.",
    };
  } else if (checking) {
    backendView = {
      color: "yellow",
      statusLabel: "Checking",
      reachable: "Checking…",
      modelLoaded: "Checking…",
      endpoint,
      lastCheck: "Not checked yet",
      message: "Checking backend status…",
    };
    geminiView = {
      color: "yellow",
      statusLabel: "Checking",
      configured: "Checking…",
      verified: "Checking…",
      model: "Checking…",
      lastCheck: "Not checked yet",
      message: "Checking Gemini status…",
    };
  } else if (data) {
    backendView = {
      color: data.backend.status,
      statusLabel: backendStatusLabel(data.backend.status),
      reachable: data.backend.reachable ? "Yes" : "No",
      modelLoaded: data.backend.model_loaded ? "Yes" : "No",
      endpoint,
      lastCheck: formatCheckTime(data.backend.last_checked_at),
      message: data.backend.message,
    };
    geminiView = {
      color: data.gemini.status,
      statusLabel: geminiStatusLabel(data.gemini),
      configured: data.gemini.configured ? "Yes" : "No",
      verified: data.gemini.connection_verified ? "Yes" : "No",
      model: data.gemini.model || "Not verified",
      lastCheck: data.gemini.last_successful_check
        ? formatCheckTime(data.gemini.last_successful_check)
        : "Not yet verified",
      message: data.gemini.message,
    };
  } else {
    backendView = {
      color: "yellow",
      statusLabel: "Checking",
      reachable: "Checking…",
      modelLoaded: "Checking…",
      endpoint,
      lastCheck: "Not checked yet",
      message: "Checking backend status…",
    };
    geminiView = {
      color: "yellow",
      statusLabel: "Checking",
      configured: "Checking…",
      verified: "Checking…",
      model: "Checking…",
      lastCheck: "Not checked yet",
      message: "Checking Gemini status…",
    };
  }

  return (
    <div
      className="service-status-group"
      ref={containerRef}
      role="group"
      aria-label="Service status"
    >
      <div
        className="service-status-item"
        onMouseEnter={() => handleMouseEnter("backend")}
        onMouseLeave={handleMouseLeave}
      >
        <button
          ref={(element) => {
            buttonsRef.current.backend = element;
          }}
          type="button"
          className={`service-indicator status-${backendView.color}`}
          aria-label={`FastAPI Backend status: ${backendView.statusLabel}`}
          aria-haspopup="dialog"
          aria-expanded={open === "backend"}
          aria-controls="backend-service-status"
          onClick={() => toggle("backend")}
        >
          <span className="status-dot" aria-hidden="true" />
          <span className="status-name">Backend</span>
        </button>
        {open === "backend" && (
          <div
            id="backend-service-status"
            className="service-popover"
            role="dialog"
            aria-label="FastAPI Backend status details"
          >
            <div className="service-popover-head">
              <h3>FastAPI Backend</h3>
              <span className={`status-pill status-${backendView.color}`}>
                {backendView.statusLabel}
              </span>
            </div>
            <dl className="service-facts">
              <dt>Status</dt>
              <dd>{backendView.statusLabel}</dd>
              <dt>FastAPI reachable</dt>
              <dd>{backendView.reachable}</dd>
              <dt>ML model loaded</dt>
              <dd>{backendView.modelLoaded}</dd>
              <dt>API endpoint</dt>
              <dd>{backendView.endpoint}</dd>
              <dt>Last successful check</dt>
              <dd>{backendView.lastCheck}</dd>
            </dl>
            <p className="service-popover-message">{backendView.message}</p>
          </div>
        )}
      </div>

      <div
        className="service-status-item"
        onMouseEnter={() => handleMouseEnter("gemini")}
        onMouseLeave={handleMouseLeave}
      >
        <button
          ref={(element) => {
            buttonsRef.current.gemini = element;
          }}
          type="button"
          className={`service-indicator status-${geminiView.color}`}
          aria-label={`Google Gemini API status: ${geminiView.statusLabel}`}
          aria-haspopup="dialog"
          aria-expanded={open === "gemini"}
          aria-controls="gemini-service-status"
          onClick={() => toggle("gemini")}
        >
          <span className="status-dot" aria-hidden="true" />
          <span className="status-name">Gemini</span>
        </button>
        {open === "gemini" && (
          <div
            id="gemini-service-status"
            className="service-popover"
            role="dialog"
            aria-label="Google Gemini API status details"
          >
            <div className="service-popover-head">
              <h3>Google Gemini API</h3>
              <span className={`status-pill status-${geminiView.color}`}>
                {geminiView.statusLabel}
              </span>
            </div>
            <dl className="service-facts">
              <dt>Status</dt>
              <dd>{geminiView.statusLabel}</dd>
              <dt>API key configured</dt>
              <dd>{geminiView.configured}</dd>
              <dt>Connectivity verified</dt>
              <dd>{geminiView.verified}</dd>
              <dt>Model</dt>
              <dd>{geminiView.model}</dd>
              <dt>Last successful check</dt>
              <dd>{geminiView.lastCheck}</dd>
            </dl>
            <p className="service-popover-message">{geminiView.message}</p>
          </div>
        )}
      </div>
    </div>
  );
}
