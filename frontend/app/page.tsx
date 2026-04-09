"use client";

import { useState } from "react";
import { TripTimeline } from "@/components/TripTimeline";
import { planTrip, type TripPlan } from "@/lib/api";

export default function Home() {
  const [prompt, setPrompt] = useState(
    "Plan a 7-day trip to Spain focusing on Barcelona and Madrid: food, art museums, moderate pace."
  );
  const [userId, setUserId] = useState("");
  const [plan, setPlan] = useState<TripPlan | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setPlan(null);
    try {
      const p = await planTrip({
        prompt,
        user_id: userId.trim() || undefined,
        use_optimizer: true,
        require_citations: true,
        max_days: 14,
      });
      setPlan(p);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="mx-auto max-w-5xl px-4 py-10">
      <header className="mb-10">
        <h1 className="text-3xl font-semibold tracking-tight text-white">
          AI Travel Agent
        </h1>
        <p className="mt-2 text-slate-400">
          Grounded itineraries with RAG, LangGraph, and source citations. In local dev the app calls
          FastAPI directly at <code className="text-slate-500">127.0.0.1:8000</code> (CORS is allowed)
          so long <code className="text-slate-500">/plan</code> requests are not cut off by the Next.js
          dev proxy. Keep <code className="text-slate-500">python run_api.py</code> running.
        </p>
      </header>

      <form
        onSubmit={onSubmit}
        className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/50 p-6"
      >
        <div>
          <label className="mb-1 block text-sm text-slate-400">Trip brief</label>
          <textarea
            className="min-h-[120px] w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 placeholder:text-slate-600 focus:border-teal-600 focus:outline-none focus:ring-1 focus:ring-teal-600"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            required
          />
        </div>
        <div>
          <label className="mb-1 block text-sm text-slate-400">
            User ID (optional, for saved preferences)
          </label>
          <input
            className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 focus:border-teal-600 focus:outline-none"
            value={userId}
            onChange={(e) => setUserId(e.target.value)}
            placeholder="demo-user"
          />
        </div>
        <button
          type="submit"
          disabled={loading}
          className="rounded-lg bg-teal-600 px-4 py-2 text-sm font-medium text-white hover:bg-teal-500 disabled:opacity-50"
        >
          {loading ? "Planning…" : "Generate itinerary"}
        </button>
      </form>

      {error ? (
        <div className="mt-6 rounded-lg border border-red-900/50 bg-red-950/40 px-4 py-3 text-sm text-red-200">
          {error}
        </div>
      ) : null}

      {plan ? <TripTimeline plan={plan} /> : null}
    </main>
  );
}
