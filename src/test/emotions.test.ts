import { describe, expect, it, vi } from "vitest";
import { predictEmotion, predictionSchema, sortedScores, textSchema } from "@/lib/emotions";
const fixture = {
  predicted_emotion: "joy",
  scores: {
    anger: 0.0062,
    fear: 0.0079,
    joy: 0.887,
    love: 0.0108,
    sadness: 0.0867,
    surprise: 0.0014,
  },
};
describe("MoodLens prediction contract", () => {
  it("rejects empty and whitespace input", () => {
    expect(textSchema.safeParse("").success).toBe(false);
    expect(textSchema.safeParse("   ").success).toBe(false);
  });
  it("limits text to 500 characters and trims it", () => {
    expect(textSchema.safeParse("a".repeat(501)).success).toBe(false);
    expect(textSchema.parse("  I am happy!  ")).toBe("I am happy!");
  });
  it("converts decimals to percentages and sorts descending", () => {
    const scores = sortedScores(predictionSchema.parse(fixture));
    expect(scores.map((s) => s.emotion)).toEqual([
      "joy",
      "sadness",
      "love",
      "fear",
      "anger",
      "surprise",
    ]);
    expect(scores[0]?.percent).toBeCloseTo(88.7);
    expect(scores[1]?.percent).toBeCloseTo(8.67);
  });
  it("posts trimmed text to the configured endpoint and returns only the API result", async () => {
    const fetcher = vi
      .fn<typeof fetch>()
      .mockResolvedValue(new Response(JSON.stringify(fixture), { status: 200 }));
    expect(await predictEmotion("  I am happy!  ", "https://test-api.example/", fetcher)).toEqual(
      fixture,
    );
    expect(fetcher).toHaveBeenCalledWith(
      "https://test-api.example/predict",
      expect.objectContaining({ method: "POST", body: JSON.stringify({ text: "I am happy!" }) }),
    );
  });
  it("does not call the model for invalid input", async () => {
    const fetcher = vi.fn<typeof fetch>();
    await expect(predictEmotion(" ", "", fetcher)).rejects.toThrow();
    expect(fetcher).not.toHaveBeenCalled();
  });
  it("rejects failed API requests without substituting a prediction", async () => {
    const fetcher = vi
      .fn<typeof fetch>()
      .mockResolvedValue(new Response("Unavailable", { status: 503 }));
    await expect(predictEmotion("hello", "", fetcher)).rejects.toThrow(
      "We couldn't reach the emotion model.",
    );
  });
  it("handles an unreachable backend", async () => {
    const fetcher = vi.fn<typeof fetch>().mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(predictEmotion("hello", "", fetcher)).rejects.toThrow(
      "We couldn't connect to the emotion model.",
    );
  });
  it("rejects malformed and incomplete scores", async () => {
    expect(predictionSchema.safeParse({ ...fixture, scores: { joy: 0.88 } }).success).toBe(false);
    expect(
      predictionSchema.safeParse({ ...fixture, scores: { ...fixture.scores, fear: 2 } }).success,
    ).toBe(false);
    const fetcher = vi
      .fn<typeof fetch>()
      .mockResolvedValue(
        new Response(JSON.stringify({ predicted_emotion: "unknown" }), { status: 200 }),
      );
    await expect(predictEmotion("hello", "", fetcher)).rejects.toThrow("unexpected response");
  });
});
