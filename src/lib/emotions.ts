import { z } from "zod";

export const emotions = ["joy", "sadness", "anger", "love", "fear", "surprise"] as const;
export type Emotion = (typeof emotions)[number];
export const emotionDetails: Record<Emotion, { label: string; emoji: string; example: string }> = {
  joy: { label: "Joy", emoji: "😄", example: "I am so happy about this wonderful news!" },
  sadness: { label: "Sadness", emoji: "😢", example: "I feel lonely and sad today." },
  anger: { label: "Anger", emoji: "😠", example: "I am extremely frustrated with what happened." },
  love: { label: "Love", emoji: "❤️", example: "I care about you more than words can explain." },
  fear: { label: "Fear", emoji: "😨", example: "I am scared of what might happen tomorrow." },
  surprise: { label: "Surprise", emoji: "😮", example: "Wow, I never expected this to happen!" },
};
export const textSchema = z
  .string()
  .trim()
  .min(1, "Write a sentence before analyzing.")
  .max(500, "Please keep your text to 500 characters.");
const score = z.number().finite().min(0).max(1);
export const predictionSchema = z.object({
  predicted_emotion: z.enum(emotions),
  scores: z.object({
    joy: score,
    sadness: score,
    anger: score,
    love: score,
    fear: score,
    surprise: score,
  }),
});
export type Prediction = z.infer<typeof predictionSchema>;
export function sortedScores(prediction: Prediction) {
  return emotions
    .map((emotion) => ({ emotion, percent: prediction.scores[emotion] * 100 }))
    .sort((a, b) => b.percent - a.percent);
}
export async function predictEmotion(
  text: string,
  baseUrl = import.meta.env["VITE_API_BASE_URL"] ?? "",
  fetcher: typeof fetch = fetch,
): Promise<Prediction> {
  const validText = textSchema.parse(text);
  const endpoint = `${baseUrl.trim().replace(/\/+$/, "")}/predict`;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 30000);
  try {
    const response = await fetcher(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ text: validText }),
      signal: controller.signal,
    });
    if (!response.ok) {
      if (response.status === 422)
        throw new Error("The model couldn't process this text. Try a shorter, complete sentence.");
      throw new Error("We couldn't reach the emotion model. Please try again shortly.");
    }
    const result = predictionSchema.safeParse(await response.json());
    if (!result.success)
      throw new Error("The model returned an unexpected response. Please try again.");
    return result.data;
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError")
      throw new Error("The model is taking longer than expected. Please try again.");
    if (error instanceof TypeError)
      throw new Error(
        "We couldn't connect to the emotion model. Check your connection and try again.",
      );
    if (error instanceof SyntaxError)
      throw new Error("The model returned an unexpected response. Please try again.");
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}
