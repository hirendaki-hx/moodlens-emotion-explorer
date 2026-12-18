import { z } from "zod";
import { emotions, textSchema } from "@/lib/emotions";

export const STATUS_POLL_INTERVAL_MS = 30_000;
const STATUS_TIMEOUT_MS = 12_000;
const GEMINI_TIMEOUT_MS = 20_000;
const UNEXPECTED_GEMINI_ERROR = "Gemini returned an unexpected response. Please try again.";
const PROBABILITY_TEXT_PATTERN = /\d+(?:\.\d+)?\s*%|\bpercent(?:age)?\b/i;

function normalizedBaseUrl(baseUrl: string): string {
  return baseUrl.trim().replace(/\/+$/, "");
}

function isAbortError(error: unknown): boolean {
  return (
    typeof error === "object" &&
    error !== null &&
    "name" in error &&
    (error as { name?: unknown }).name === "AbortError"
  );
}

export const statusColorSchema = z.enum(["green", "yellow", "red"]);
export type StatusColor = z.infer<typeof statusColorSchema>;

export const serviceStatusSchema = z.object({
  backend: z.object({
    status: statusColorSchema,
    reachable: z.boolean(),
    model_loaded: z.boolean(),
    last_checked_at: z.string(),
    message: z.string(),
  }),
  gemini: z.object({
    status: statusColorSchema,
    configured: z.boolean(),
    connection_verified: z.boolean(),
    connection_status: z.enum(["verified", "not_configured", "not_verified", "error"]),
    model: z.string(),
    last_successful_check: z.string().nullable(),
    last_checked_at: z.string().nullable(),
    message: z.string(),
  }),
  checked_at: z.string(),
});
export type ServiceStatusData = z.infer<typeof serviceStatusSchema>;

export const correctionSchema = z.object({
  original_sentence: z.string(),
  corrected_sentence: z.string(),
  correction_needed: z.boolean(),
});
export type GeminiCorrection = z.infer<typeof correctionSchema>;

export const analysisSchema = z.object({
  analyzed_sentence: z.string(),
  predicted_emotion: z.enum(emotions),
  explanation: z
    .string()
    .trim()
    .min(1)
    .max(500)
    .refine((value) => !PROBABILITY_TEXT_PATTERN.test(value), {
      message: "Explanation must not include probability values.",
    }),
  confidence: z.enum(["low", "medium", "high"]),
  disclaimer: z.string().min(1),
});
export type GeminiAnalysis = z.infer<typeof analysisSchema>;

export function apiBaseUrl(): string {
  return (import.meta.env["VITE_API_BASE_URL"] ?? "").trim().replace(/\/+$/, "");
}

export function statusEndpoint(baseUrl = apiBaseUrl()): string {
  return `${baseUrl}/status`;
}

function geminiHttpMessage(status: number): string {
  switch (status) {
    case 422:
      return "Please enter a sentence of 1–500 characters that contains letters.";
    case 429:
      return "Gemini is busy or the request limit was reached. Please try again shortly.";
    case 503:
      return "Gemini is not configured or is unavailable right now.";
    case 504:
      return "Gemini took too long to respond. Please try again.";
    default:
      return "Gemini is temporarily unavailable. Please try again.";
  }
}

async function postGemini(
  path: string,
  text: string,
  baseUrl: string,
  fetcher: typeof fetch,
): Promise<unknown> {
  const input = textSchema.safeParse(text);
  if (!input.success) {
    throw new Error(input.error.issues[0]?.message ?? "Please write a sentence.");
  }
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), GEMINI_TIMEOUT_MS);
  try {
    const response = await fetcher(`${normalizedBaseUrl(baseUrl)}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ text: input.data }),
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(geminiHttpMessage(response.status));
    try {
      return await response.json();
    } catch {
      throw new Error(UNEXPECTED_GEMINI_ERROR);
    }
  } catch (error) {
    if (isAbortError(error)) {
      throw new Error("Gemini is taking longer than expected. Please try again.");
    }
    if (error instanceof TypeError) {
      throw new Error(
        "We couldn't connect to the AI assistant. Check your connection and try again.",
      );
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

export async function correctSentence(
  text: string,
  baseUrl = apiBaseUrl(),
  fetcher: typeof fetch = fetch,
): Promise<GeminiCorrection> {
  const payload = await postGemini("/gemini/correct", text, baseUrl, fetcher);
  const parsed = correctionSchema.safeParse(payload);
  if (!parsed.success) throw new Error(UNEXPECTED_GEMINI_ERROR);
  return parsed.data;
}

export async function analyzeWithGemini(
  text: string,
  baseUrl = apiBaseUrl(),
  fetcher: typeof fetch = fetch,
): Promise<GeminiAnalysis> {
  const payload = await postGemini("/gemini/analyze", text, baseUrl, fetcher);
  const parsed = analysisSchema.safeParse(payload);
  if (!parsed.success) throw new Error(UNEXPECTED_GEMINI_ERROR);
  return parsed.data;
}

export async function getServiceStatus(
  baseUrl = apiBaseUrl(),
  fetcher: typeof fetch = fetch,
): Promise<ServiceStatusData> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), STATUS_TIMEOUT_MS);
  try {
    const response = await fetcher(statusEndpoint(normalizedBaseUrl(baseUrl)), {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: controller.signal,
    });
    if (!response.ok) throw new Error("Service status check failed.");
    let payload: unknown;
    try {
      payload = await response.json();
    } catch {
      throw new Error("Service status returned an unexpected response.");
    }
    const parsed = serviceStatusSchema.safeParse(payload);
    if (!parsed.success) throw new Error("Service status returned an unexpected response.");
    return parsed.data;
  } catch (error) {
    if (isAbortError(error)) {
      throw new Error("Status check timed out.");
    }
    if (error instanceof TypeError) throw new Error("Backend is unreachable.");
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}
