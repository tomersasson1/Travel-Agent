/**
 * API base URL:
 * - If NEXT_PUBLIC_API_URL is set → use it (trimmed, no trailing slash).
 * - In development, default to http://127.0.0.1:8000 so `/plan` bypasses Next.js rewrites.
 *   The dev proxy often resets long requests (ECONNRESET / "socket hang up"), which surfaces as 500.
 * - In production, use same-origin `/travel-api` (proxied or edge) unless NEXT_PUBLIC_API_URL is set.
 */
export function getApiBase(): string {
  const raw =
    typeof process !== "undefined"
      ? process.env.NEXT_PUBLIC_API_URL?.trim()
      : "";
  if (raw) {
    return raw.replace(/\/$/, "");
  }
  if (process.env.NODE_ENV === "development") {
    return "http://127.0.0.1:8000";
  }
  return "/travel-api";
}

export interface Activity {
  time_window: string;
  title: string;
  description: string;
  rationale: string;
  source_ids: string[];
  /** false = general suggestion / not grounded on retrieved Wikivoyage chunks */
  is_verified?: boolean;
  lat?: number | null;
  lon?: number | null;
  estimated_minutes: number;
}

export interface TripDay {
  day_number: number;
  city: string;
  theme: string;
  activities: Activity[];
}

export interface SourceChunk {
  id: string;
  text: string;
  score: number;
  metadata: Record<string, unknown>;
}

export interface TripPlan {
  title: string;
  summary: string;
  days: TripDay[];
  sources_used: SourceChunk[];
  /** chunk_id -> human-readable label from backend */
  sources_index?: Record<string, string>;
  verification_notes: string[];
  tool_trace: string[];
}

export interface MediaSuggestResponse {
  url: string | null;
  attribution: string | null;
  provider: string | null;
}

/** Only cache successful responses so transient failures can retry. */
const _mediaOkCache = new Map<string, MediaSuggestResponse>();

export async function suggestActivityMedia(
  city: string,
  title: string
): Promise<MediaSuggestResponse> {
  const key = `${city.trim()}\0${title.trim()}`;
  const cached = _mediaOkCache.get(key);
  if (cached) return cached;

  const base = getApiBase();
  const r = await fetch(`${base}/media/suggest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ city, title }),
  });

  if (!r.ok) {
    const errText = await r.text().catch(() => "");
    if (process.env.NODE_ENV === "development") {
      console.warn(
        "[media/suggest] HTTP",
        r.status,
        r.statusText,
        errText.slice(0, 400)
      );
    }
    return { url: null, attribution: null, provider: null };
  }

  const data = (await r.json()) as MediaSuggestResponse;
  if (process.env.NODE_ENV === "development") {
    if (!data.url) {
      console.warn("[media/suggest] No image URL for", {
        city,
        title,
        provider: data.provider,
      });
    }
  }
  if (data.url) {
    _mediaOkCache.set(key, data);
  }
  return data;
}

export async function planTrip(body: {
  prompt: string;
  user_id?: string | null;
  use_optimizer?: boolean;
  require_citations?: boolean;
  max_days?: number;
}): Promise<TripPlan> {
  const base = getApiBase();
  let r: Response;
  try {
    r = await fetch(`${base}/plan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: body.prompt,
        user_id: body.user_id ?? null,
        use_optimizer: body.use_optimizer ?? true,
        require_citations: body.require_citations ?? true,
        max_days: body.max_days ?? 14,
      }),
    });
  } catch (e) {
    const hint =
      base.startsWith("/")
        ? " Is the Next.js dev server running (npm run dev) and the API on port 8000 (python run_api.py)?"
        : " Check NEXT_PUBLIC_API_URL and that the FastAPI server is running.";
    throw new Error(
      `Network error (cannot reach API).${hint} Details: ${e instanceof Error ? e.message : String(e)}`
    );
  }
  if (!r.ok) {
    const err = await r.text();
    throw new Error(err || r.statusText);
  }
  return r.json();
}
