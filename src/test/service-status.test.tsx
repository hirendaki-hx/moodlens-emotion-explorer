import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ServiceStatus } from "@/components/moodlens/service-status";
import { getServiceStatus, type ServiceStatusData } from "@/lib/gemini";

vi.mock("@/lib/gemini", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/gemini")>();
  return { ...actual, getServiceStatus: vi.fn() };
});

const mockedGetStatus = vi.mocked(getServiceStatus);

const healthyStatus: ServiceStatusData = {
  backend: {
    status: "green",
    reachable: true,
    model_loaded: true,
    last_checked_at: "2026-12-17T12:00:00Z",
    message: "FastAPI is reachable and the ML model is loaded.",
  },
  gemini: {
    status: "yellow",
    configured: false,
    connection_verified: false,
    connection_status: "not_configured",
    model: "gemini-3.5-flash-lite",
    last_successful_check: null,
    last_checked_at: null,
    message: "Gemini is not configured on this server.",
  },
  checked_at: "2026-12-17T12:00:00Z",
};

const geminiVerifiedStatus: ServiceStatusData = {
  ...healthyStatus,
  gemini: {
    status: "green",
    configured: true,
    connection_verified: true,
    connection_status: "verified",
    model: "gemini-3.5-flash-lite",
    last_successful_check: "2026-12-17T12:00:00Z",
    last_checked_at: "2026-12-17T12:00:00Z",
    message: "Gemini is connected and verified.",
  },
};

describe("ServiceStatus navbar indicators", () => {
  beforeEach(() => {
    mockedGetStatus.mockReset();
    vi.stubEnv("VITE_API_BASE_URL", "https://api.test.example");
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllEnvs();
  });

  it("shows green for an operational backend and yellow for unconfigured Gemini", async () => {
    mockedGetStatus.mockResolvedValue(healthyStatus);
    render(<ServiceStatus />);

    const backend = await screen.findByRole("button", {
      name: "FastAPI Backend status: Operational",
    });
    const gemini = screen.getByRole("button", {
      name: "Google Gemini API status: Not configured",
    });

    expect(backend).toHaveClass("status-green");
    expect(gemini).toHaveClass("status-yellow");
  });

  it("shows backend details on hover without exposing secrets", async () => {
    mockedGetStatus.mockResolvedValue(healthyStatus);
    render(<ServiceStatus />);
    const backend = await screen.findByRole("button", {
      name: "FastAPI Backend status: Operational",
    });

    fireEvent.mouseEnter(backend.parentElement as HTMLElement);

    const dialog = screen.getByRole("dialog", {
      name: "FastAPI Backend status details",
    });
    expect(dialog).toHaveTextContent("FastAPI Backend");
    expect(dialog).toHaveTextContent("Operational");
    expect(dialog).toHaveTextContent("FastAPI reachable");
    expect(dialog).toHaveTextContent("Yes");
    expect(dialog).toHaveTextContent("ML model loaded");
    expect(dialog).toHaveTextContent("https://api.test.example/status");
    expect(dialog).toHaveTextContent("Last successful check");
    expect(dialog).toHaveTextContent("FastAPI is reachable and the ML model is loaded.");
    expect(dialog).not.toHaveTextContent("GEMINI_API_KEY");
  });

  it("shows Gemini configuration, model, verification, and failure details on click", async () => {
    mockedGetStatus.mockResolvedValue({
      ...healthyStatus,
      gemini: {
        status: "red",
        configured: true,
        connection_verified: false,
        connection_status: "error",
        model: "gemini-3.5-flash-lite",
        last_successful_check: "2026-12-17T11:00:00Z",
        last_checked_at: "2026-12-17T12:00:00Z",
        message: "Gemini connection check timed out.",
      },
    });
    render(<ServiceStatus />);
    const gemini = await screen.findByRole("button", {
      name: "Google Gemini API status: Unavailable",
    });
    expect(gemini).toHaveClass("status-red");

    fireEvent.click(gemini);
    expect(gemini).toHaveAttribute("aria-expanded", "true");
    const dialog = screen.getByRole("dialog", {
      name: "Google Gemini API status details",
    });
    expect(dialog).toHaveTextContent("Google Gemini API");
    expect(dialog).toHaveTextContent("API key configured");
    expect(dialog).toHaveTextContent("Connectivity verified");
    expect(dialog).toHaveTextContent("gemini-3.5-flash-lite");
    expect(dialog).toHaveTextContent("Gemini connection check timed out.");
    expect(dialog).not.toHaveTextContent("Not yet verified");
    expect(within(dialog).getAllByText("Yes").length).toBeGreaterThanOrEqual(1);
    expect(within(dialog).getAllByText("No").length).toBeGreaterThanOrEqual(1);

    fireEvent.click(gemini);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("supports tap/click, Escape, outside close, and focus return", async () => {
    mockedGetStatus.mockResolvedValue(healthyStatus);
    render(<ServiceStatus />);
    const backend = await screen.findByRole("button", {
      name: "FastAPI Backend status: Operational",
    });
    const gemini = screen.getByRole("button", {
      name: "Google Gemini API status: Not configured",
    });

    fireEvent.click(gemini);
    expect(
      screen.getByRole("dialog", { name: "Google Gemini API status details" }),
    ).toBeInTheDocument();
    expect(gemini).toHaveAttribute("aria-expanded", "true");

    fireEvent.pointerDown(document.body);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(gemini).toHaveAttribute("aria-expanded", "false");

    fireEvent.click(backend);
    expect(
      screen.getByRole("dialog", { name: "FastAPI Backend status details" }),
    ).toBeInTheDocument();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(backend).toHaveFocus();
  });

  it("shows backend yellow when the ML model is not loaded and reflects verified Gemini", async () => {
    mockedGetStatus.mockResolvedValue({
      ...geminiVerifiedStatus,
      backend: {
        status: "yellow",
        reachable: true,
        model_loaded: false,
        last_checked_at: "2026-12-17T12:00:00Z",
        message: "FastAPI is reachable, but the ML model is not loaded.",
      },
    });
    render(<ServiceStatus />);
    const backend = await screen.findByRole("button", {
      name: "FastAPI Backend status: Degraded",
    });
    const gemini = screen.getByRole("button", {
      name: "Google Gemini API status: Operational",
    });
    expect(backend).toHaveClass("status-yellow");
    expect(gemini).toHaveClass("status-green");

    fireEvent.click(backend);
    const dialog = screen.getByRole("dialog", {
      name: "FastAPI Backend status details",
    });
    expect(dialog).toHaveTextContent("ML model loaded");
    expect(dialog).toHaveTextContent("No");
    expect(dialog).toHaveTextContent("FastAPI is reachable, but the ML model is not loaded.");
  });

  it("shows red backend and unverified Gemini when the backend cannot be reached", async () => {
    mockedGetStatus.mockRejectedValue(new Error("Backend is unreachable."));
    render(<ServiceStatus />);
    const backend = await screen.findByRole("button", {
      name: "FastAPI Backend status: Unavailable",
    });
    const gemini = screen.getByRole("button", {
      name: "Google Gemini API status: Not verified",
    });
    expect(backend).toHaveClass("status-red");
    expect(gemini).toHaveClass("status-yellow");

    fireEvent.click(backend);
    const dialog = screen.getByRole("dialog", {
      name: "FastAPI Backend status details",
    });
    expect(dialog).toHaveTextContent("FastAPI reachable");
    expect(dialog).toHaveTextContent("No");
    expect(dialog).toHaveTextContent("ML model loaded");
    expect(dialog).toHaveTextContent("Unknown");
    expect(dialog).toHaveTextContent("Not available yet");
    expect(dialog).toHaveTextContent("FastAPI is not reachable.");
  });

  it("updates automatically on the polling interval without a refresh", async () => {
    mockedGetStatus.mockResolvedValueOnce(healthyStatus).mockResolvedValue(geminiVerifiedStatus);
    render(<ServiceStatus pollIntervalMs={40} />);

    await screen.findByRole("button", {
      name: "Google Gemini API status: Not configured",
    });
    await waitFor(() => {
      expect(mockedGetStatus.mock.calls.length).toBeGreaterThanOrEqual(2);
    });
    await screen.findByRole("button", {
      name: "Google Gemini API status: Operational",
    });
    expect(mockedGetStatus.mock.calls.length).toBeGreaterThanOrEqual(2);
  });
});
