import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AiAssistant } from "@/components/moodlens/ai-assistant";
import {
  analyzeWithGemini,
  correctSentence,
  type GeminiAnalysis,
  type GeminiCorrection,
} from "@/lib/gemini";
import type { Prediction } from "@/lib/emotions";

vi.mock("@/lib/gemini", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/gemini")>();
  return { ...actual, correctSentence: vi.fn(), analyzeWithGemini: vi.fn() };
});

const mockedCorrect = vi.mocked(correctSentence);
const mockedAnalyze = vi.mocked(analyzeWithGemini);

const joyPrediction: Prediction = {
  predicted_emotion: "joy",
  scores: {
    joy: 0.887,
    sadness: 0.0867,
    love: 0.0108,
    fear: 0.0079,
    anger: 0.0062,
    surprise: 0.0014,
  },
};

const sadnessPrediction: Prediction = {
  predicted_emotion: "sadness",
  scores: { joy: 0.02, sadness: 0.9, love: 0.02, fear: 0.02, anger: 0.02, surprise: 0.02 },
};

const correction: GeminiCorrection = {
  original_sentence: "I is happy today!",
  corrected_sentence: "I am happy today!",
  correction_needed: true,
};

const joyAnalysis: GeminiAnalysis = {
  analyzed_sentence: "I am so happy today!",
  predicted_emotion: "joy",
  explanation: "The speaker directly says they are happy.",
  confidence: "high",
  disclaimer: "AI-assisted interpretation, not a verified fact.",
};

function renderAssistant(overrides: Partial<Parameters<typeof AiAssistant>[0]> = {}) {
  const onAcceptCorrection = vi.fn().mockResolvedValue(true);
  const props: Parameters<typeof AiAssistant>[0] = {
    text: "I is happy today!",
    mlPrediction: null,
    mlLoading: false,
    onAcceptCorrection,
    ...overrides,
  };
  const view = render(<AiAssistant {...props} />);
  return { ...view, onAcceptCorrection };
}

describe("AiAssistant grammar correction", () => {
  beforeEach(() => {
    mockedCorrect.mockReset();
    mockedAnalyze.mockReset();
  });

  afterEach(() => {
    cleanup();
  });

  it("shows original and corrected sentences and waits for explicit accept", async () => {
    mockedCorrect.mockResolvedValue(correction);
    const { onAcceptCorrection } = renderAssistant();
    fireEvent.click(screen.getByRole("button", { name: "Check grammar" }));

    expect(await screen.findByText("I am happy today!")).toBeInTheDocument();
    expect(screen.getByText("I is happy today!")).toBeInTheDocument();
    expect(mockedCorrect).toHaveBeenCalledWith("I is happy today!");
    expect(onAcceptCorrection).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Accept correction" }));
    await waitFor(() => expect(onAcceptCorrection).toHaveBeenCalledWith("I am happy today!"));
    expect(await screen.findByText(/Correction applied/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Accept correction" })).not.toBeInTheDocument();
  });

  it("rejects a correction without changing the original sentence or predicting", async () => {
    mockedCorrect.mockResolvedValue(correction);
    const { onAcceptCorrection } = renderAssistant();
    fireEvent.click(screen.getByRole("button", { name: "Check grammar" }));
    await screen.findByText("I am happy today!");

    fireEvent.click(screen.getByRole("button", { name: "Reject" }));
    expect(onAcceptCorrection).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Accept correction" })).not.toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent(
      "Correction rejected. Your original sentence was kept.",
    );
  });

  it("shows no decision buttons when no correction is needed", async () => {
    mockedCorrect.mockResolvedValue({
      original_sentence: "I is happy today!",
      corrected_sentence: "I is happy today!",
      correction_needed: false,
    });
    renderAssistant();
    fireEvent.click(screen.getByRole("button", { name: "Check grammar" }));
    expect(await screen.findByText(/No grammar changes suggested/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Accept correction" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reject" })).not.toBeInTheDocument();
  });

  it("fails gracefully when Gemini is not configured or unavailable", async () => {
    mockedCorrect.mockRejectedValue(
      new Error("Gemini is not configured or is unavailable right now."),
    );
    renderAssistant();
    fireEvent.click(screen.getByRole("button", { name: "Check grammar" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Gemini is not configured or is unavailable right now.");
    expect(screen.queryByRole("button", { name: "Accept correction" })).not.toBeInTheDocument();
  });

  it("reports a failed ML prediction after accepting without crashing", async () => {
    mockedCorrect.mockResolvedValue(correction);
    const onAcceptCorrection = vi.fn().mockResolvedValue(false);
    renderAssistant({ onAcceptCorrection });
    fireEvent.click(screen.getByRole("button", { name: "Check grammar" }));
    await screen.findByText("I am happy today!");
    fireEvent.click(screen.getByRole("button", { name: "Accept correction" }));
    await waitFor(() => expect(onAcceptCorrection).toHaveBeenCalled());
    expect(await screen.findByText(/could not analyze it/)).toBeInTheDocument();
  });
});

describe("AiAssistant Gemini second opinion", () => {
  beforeEach(() => {
    mockedCorrect.mockReset();
    mockedAnalyze.mockReset();
  });

  afterEach(() => {
    cleanup();
  });

  it("shows Gemini's separate interpretation with confidence, disclaimer, and disagreement", async () => {
    mockedAnalyze.mockResolvedValue(joyAnalysis);
    renderAssistant({
      text: "I am so happy today!",
      mlPrediction: sadnessPrediction,
    });
    fireEvent.click(screen.getByRole("button", { name: "Get second opinion" }));

    expect(await screen.findByText("The ML model and Gemini disagree.")).toBeInTheDocument();
    expect(screen.getByText("The speaker directly says they are happy.")).toBeInTheDocument();
    expect(screen.getByText("Confidence: high")).toBeInTheDocument();
    expect(
      screen.getByText(/AI-assisted interpretation, not a verified fact\./),
    ).toBeInTheDocument();
    expect(screen.getByText(/ML model: Sadness · Gemini: Joy/)).toBeInTheDocument();
    expect(screen.getByText(/remains the primary result/)).toBeInTheDocument();
    expect(screen.queryByText(/%/)).not.toBeInTheDocument();
  });

  it("shows agreement without merging scores and prompts for ML comparison when absent", async () => {
    mockedAnalyze.mockResolvedValue(joyAnalysis);
    const first = renderAssistant({
      text: "I am so happy today!",
      mlPrediction: joyPrediction,
    });
    fireEvent.click(screen.getByRole("button", { name: "Get second opinion" }));
    expect(await screen.findByText("Both systems predict Joy.")).toBeInTheDocument();
    first.unmount();

    mockedAnalyze.mockResolvedValue(joyAnalysis);
    renderAssistant({ text: "I am so happy today!", mlPrediction: null });
    fireEvent.click(screen.getByRole("button", { name: "Get second opinion" }));
    expect(
      await screen.findByText(/Run Analyze Emotion to compare this AI-assisted view/),
    ).toBeInTheDocument();
  });

  it("shows safe Gemini errors for the second opinion and disables actions on empty text", async () => {
    mockedAnalyze.mockRejectedValue(
      new Error("Gemini is busy or the request limit was reached. Please try again shortly."),
    );
    renderAssistant({ text: "I am so happy today!" });
    fireEvent.click(screen.getByRole("button", { name: "Get second opinion" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Gemini is busy or the request limit was reached.",
    );
    cleanup();

    renderAssistant({ text: "   " });
    expect(screen.getByRole("button", { name: "Check grammar" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Get second opinion" })).toBeDisabled();
  });
});
