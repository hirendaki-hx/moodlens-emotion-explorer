import { describe, expect, it, vi } from "vitest";
import {
  STATUS_POLL_INTERVAL_MS,
  analysisSchema,
  analyzeWithGemini,
  correctSentence,
  correctionSchema,
  getServiceStatus,
  serviceStatusSchema,
  statusEndpoint,
} from "@/lib/gemini";

const statusFixture = {
  backend: {
    status: "green" as const,
    reachable: true,
    model_loaded: true,
    last_checked_at: "2026-12-17T12:00:00Z",
    message: "FastAPI is reachable and the ML model is loaded.",
  },
  gemini: {
    status: "yellow" as const,
    configured: false,
    connection_verified: false,
    connection_status: "not_configured" as const,
    model: "gemini-3.5-flash-lite",
    last_successful_check: null,
    last_checked_at: null,
    message: "Gemini is not configured on this server.",
  },
  checked_at: "2026-12-17T12:00:00Z",
};

const correctionFixture = {
  original_sentence: "I is happy today!",
  corrected_sentence: "I am happy today!",
  correction_needed: true,
};

const analysisFixture = {
  analyzed_sentence: "I am happy today!",
  predicted_emotion: "joy" as const,
  explanation: "The speaker clearly states that they are happy.",
  confidence: "high" as const,
  disclaimer: "AI-assisted interpretation, not a verified fact.",
};

function jsonResponse(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Gemini API schemas", () => {
  it("validates a service status response", () => {
    expect(serviceStatusSchema.safeParse(statusFixture).success).toBe(true);
    expect(
      serviceStatusSchema.safeParse({
        ...statusFixture,
        backend: { ...statusFixture.backend, status: "blue" },
      }).success,
    ).toBe(false);
    expect(
      serviceStatusSchema.safeParse({
        ...statusFixture,
        gemini: { ...statusFixture.gemini, connection_status: "unknown" },
      }).success,
    ).toBe(false);
  });

  it("validates correction and six-class analysis responses", () => {
    expect(correctionSchema.safeParse(correctionFixture).success).toBe(true);
    expect(analysisSchema.safeParse(analysisFixture).success).toBe(true);
    expect(
      analysisSchema.safeParse({ ...analysisFixture, predicted_emotion: "happiness" }).success,
    ).toBe(false);
    expect(analysisSchema.safeParse({ ...analysisFixture, confidence: "very high" }).success).toBe(
      false,
    );
    expect(
      analysisSchema.safeParse({
        ...analysisFixture,
        explanation: "I am 87% sure the speaker is happy.",
      }).success,
    ).toBe(false);
    expect(analysisSchema.safeParse({ ...analysisFixture, explanation: "" }).success).toBe(false);
  });

  it("keeps polling at a reasonable interval and builds the status endpoint", () => {
    expect(STATUS_POLL_INTERVAL_MS).toBe(30_000);
    expect(statusEndpoint("https://api.example")).toBe("https://api.example/status");
  });
});

describe("Service status client", () => {
  it("fetches and validates status from the configured backend", async () => {
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(statusFixture));
    const status = await getServiceStatus("https://api.example/", fetcher);
    expect(status).toEqual(statusFixture);
    expect(fetcher).toHaveBeenCalledWith(
      "https://api.example/status",
      expect.objectContaining({ method: "GET" }),
    );
  });

  it("throws safe errors for failed, malformed, and unreachable status checks", async () => {
    const failed = vi.fn<typeof fetch>().mockResolvedValue(new Response("down", { status: 503 }));
    await expect(getServiceStatus("https://api.example", failed)).rejects.toThrow(
      "Service status check failed.",
    );

    const malformed = vi
      .fn<typeof fetch>()
      .mockResolvedValue(jsonResponse({ backend: {}, gemini: {} }));
    await expect(getServiceStatus("https://api.example", malformed)).rejects.toThrow(
      "Service status returned an unexpected response.",
    );

    const invalidJson = vi
      .fn<typeof fetch>()
      .mockResolvedValue(new Response("not json", { status: 200 }));
    await expect(getServiceStatus("https://api.example", invalidJson)).rejects.toThrow(
      "Service status returned an unexpected response.",
    );

    const offline = vi.fn<typeof fetch>().mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(getServiceStatus("https://api.example", offline)).rejects.toThrow(
      "Backend is unreachable.",
    );
  });
});

describe("Gemini grammar correction client", () => {
  it("posts trimmed text and returns the validated correction", async () => {
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(correctionFixture));
    const result = await correctSentence("  I is happy today!  ", "https://api.example/", fetcher);
    expect(result).toEqual(correctionFixture);
    expect(fetcher).toHaveBeenCalledWith(
      "https://api.example/gemini/correct",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ text: "I is happy today!" }),
      }),
    );
  });

  it("does not call the API for empty input", async () => {
    const fetcher = vi.fn<typeof fetch>();
    await expect(correctSentence("   ", "https://api.example", fetcher)).rejects.toThrow(
      "Write a sentence before analyzing.",
    );
    expect(fetcher).not.toHaveBeenCalled();
  });

  it("maps HTTP errors to safe, understandable messages", async () => {
    const cases: [number, string][] = [
      [422, "Please enter a sentence of 1–500 characters that contains letters."],
      [429, "Gemini is busy or the request limit was reached. Please try again shortly."],
      [503, "Gemini is not configured or is unavailable right now."],
      [504, "Gemini took too long to respond. Please try again."],
      [502, "Gemini is temporarily unavailable. Please try again."],
    ];
    for (const [status, message] of cases) {
      const fetcher = vi.fn<typeof fetch>().mockResolvedValue(new Response("error", { status }));
      await expect(
        correctSentence("I is happy today!", "https://api.example", fetcher),
      ).rejects.toThrow(message);
    }
  });

  it("handles invalid JSON, invalid shape, network failures, and timeouts safely", async () => {
    const invalidJson = vi
      .fn<typeof fetch>()
      .mockResolvedValue(new Response("not json", { status: 200 }));
    await expect(correctSentence("hello", "https://api.example", invalidJson)).rejects.toThrow(
      "Gemini returned an unexpected response.",
    );

    const invalidShape = vi
      .fn<typeof fetch>()
      .mockResolvedValue(jsonResponse({ original_sentence: "hello" }));
    await expect(correctSentence("hello", "https://api.example", invalidShape)).rejects.toThrow(
      "Gemini returned an unexpected response.",
    );

    const offline = vi.fn<typeof fetch>().mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(correctSentence("hello", "https://api.example", offline)).rejects.toThrow(
      "We couldn't connect to the AI assistant.",
    );

    const aborted = vi
      .fn<typeof fetch>()
      .mockRejectedValue(new DOMException("Aborted", "AbortError"));
    await expect(correctSentence("hello", "https://api.example", aborted)).rejects.toThrow(
      "Gemini is taking longer than expected.",
    );
  });
});

describe("Gemini second-opinion client", () => {
  it("posts to the analyze endpoint and returns the validated interpretation", async () => {
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(analysisFixture));
    const result = await analyzeWithGemini("I am happy today!", "https://api.example", fetcher);
    expect(result).toEqual(analysisFixture);
    expect(fetcher).toHaveBeenCalledWith(
      "https://api.example/gemini/analyze",
      expect.objectContaining({ body: JSON.stringify({ text: "I am happy today!" }) }),
    );
  });

  it("rejects invalid labels, confidence, or fabricated percentages", async () => {
    const responses = [
      { ...analysisFixture, predicted_emotion: "happiness" },
      { ...analysisFixture, confidence: "very high" },
      { ...analysisFixture, explanation: "I am 87% certain the speaker is happy." },
      { ...analysisFixture, explanation: "It is 0.87 percent likely." },
      { ...analysisFixture, explanation: "" },
    ];
    for (const payload of responses) {
      const fetcher = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(payload));
      await expect(analyzeWithGemini("hello", "https://api.example", fetcher)).rejects.toThrow(
        "Gemini returned an unexpected response.",
      );
    }
  });
});
