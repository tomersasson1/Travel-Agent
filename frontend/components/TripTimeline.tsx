"use client";

import Image from "next/image";
import { useEffect, useState } from "react";
import {
  suggestActivityMedia,
  type Activity,
  type SourceChunk,
  type TripPlan,
} from "@/lib/api";

function wikivoyageHref(
  meta: Record<string, unknown> | undefined
): string | undefined {
  const src = meta?.source;
  const pt = meta?.page_title;
  if (src === "Wikivoyage" && typeof pt === "string" && pt.trim()) {
    return `https://en.wikivoyage.org/wiki/${encodeURIComponent(
      pt.trim().replace(/ /g, "_")
    )}`;
  }
  return undefined;
}

function sourceLabel(plan: TripPlan, id: string, chunk?: SourceChunk): string {
  const fromIndex = plan.sources_index?.[id];
  if (fromIndex) return fromIndex;
  const pt = chunk?.metadata?.page_title;
  if (typeof pt === "string" && pt.trim()) return pt.trim();
  const src = chunk?.metadata?.source;
  if (typeof src === "string" && src.trim()) return src.trim();
  return id.length > 14 ? `${id.slice(0, 12)}…` : id;
}

const ACTIVITY_IMAGE_PLACEHOLDER = "/travel-placeholder.svg";

function ActivityImage({ city, title }: { city: string; title: string }) {
  const [remoteUrl, setRemoteUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [imgBroken, setImgBroken] = useState(false);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setImgBroken(false);
    setRemoteUrl(null);
    suggestActivityMedia(city, title)
      .then((r) => {
        if (!alive) return;
        const u = typeof r.url === "string" && r.url ? r.url : null;
        if (process.env.NODE_ENV === "development" && !u) {
          console.warn("[ActivityImage] no remote URL", {
            city,
            title,
            provider: r.provider,
          });
        }
        setRemoteUrl(u);
      })
      .catch((err) => {
        if (!alive) return;
        if (process.env.NODE_ENV === "development") {
          console.warn("[ActivityImage] fetch failed", city, title, err);
        }
        setRemoteUrl(null);
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [city, title]);

  const useRemote = Boolean(remoteUrl && !imgBroken);

  return (
    <div className="relative h-40 w-full shrink-0 overflow-hidden rounded-xl bg-slate-900 md:h-auto md:min-h-[160px] md:w-[42%]">
      {loading ? (
        <div
          className="absolute inset-0 animate-pulse bg-gradient-to-br from-slate-800 to-slate-900"
          aria-hidden
        />
      ) : useRemote ? (
        <Image
          src={remoteUrl!}
          alt=""
          fill
          className="object-cover"
          sizes="(max-width: 768px) 100vw, 280px"
          onError={() => setImgBroken(true)}
        />
      ) : (
        // eslint-disable-next-line @next/next/no-img-element -- local SVG fallback; avoids next/image SVG quirks
        <img
          src={ACTIVITY_IMAGE_PLACEHOLDER}
          alt=""
          className="absolute inset-0 h-full w-full object-cover"
        />
      )}
    </div>
  );
}

function OpenInMapsLink({ lat, lon }: { lat: number; lon: number }) {
  const href = `https://www.openstreetmap.org/?mlat=${lat}&mlon=${lon}#map=16/${lat}/${lon}`;
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="mt-3 inline-flex items-center gap-1.5 text-xs font-medium text-teal-400/90 underline-offset-2 hover:text-teal-300 hover:underline"
    >
      Open location in maps
      <span aria-hidden className="text-teal-600">↗</span>
    </a>
  );
}

function ActivityCard({
  plan,
  city,
  activity,
  flip,
}: {
  plan: TripPlan;
  city: string;
  activity: Activity;
  flip: boolean;
}) {
  const row =
    flip ? "md:flex-row-reverse" : "md:flex-row";

  return (
    <div
      className={`flex flex-col gap-0 overflow-hidden rounded-xl border border-slate-800 bg-slate-900/35 shadow-sm md:flex-row ${row}`}
    >
      <ActivityImage city={city} title={activity.title} />
      <div className="flex min-w-0 flex-1 flex-col p-4">
        <div className="flex flex-wrap items-baseline gap-2">
          {activity.time_window ? (
            <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-teal-300">
              {activity.time_window}
            </span>
          ) : null}
          <h4 className="text-base font-medium text-white">{activity.title}</h4>
        </div>
        <p className="mt-2 text-sm leading-relaxed text-slate-400">
          {activity.description}
        </p>
        {activity.rationale ? (
          <p className="mt-2 text-xs text-slate-500">{activity.rationale}</p>
        ) : null}
        {activity.lat != null && activity.lon != null ? (
          <OpenInMapsLink lat={activity.lat} lon={activity.lon} />
        ) : null}
        {activity.is_verified === false ? (
          <p className="mt-3 text-xs font-medium text-amber-200/90">
            General suggestion — not tied to a retrieved guide source; confirm details before booking.
          </p>
        ) : null}
        {activity.is_verified !== false && activity.source_ids.length > 0 ? (
          <div className="mt-3 flex flex-wrap gap-2">
            <span className="text-xs text-slate-600">Sources</span>
            {activity.source_ids.map((sid) => {
              const ch = plan.sources_used.find((s) => s.id === sid);
              const label = sourceLabel(plan, sid, ch);
              const href = ch ? wikivoyageHref(ch.metadata) : undefined;
              const inner = (
                <span className="max-w-[220px] truncate" title={label}>
                  {label}
                </span>
              );
              return href ? (
                <a
                  key={sid}
                  href={href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="rounded-full border border-teal-900/60 bg-teal-950/30 px-2.5 py-0.5 text-xs text-teal-200/90 hover:border-teal-600/50"
                >
                  {inner}
                </a>
              ) : (
                <span
                  key={sid}
                  className="rounded-full border border-slate-700 bg-slate-800/50 px-2.5 py-0.5 text-xs text-slate-400"
                >
                  {inner}
                </span>
              );
            })}
          </div>
        ) : activity.is_verified !== false && activity.source_ids.length === 0 ? (
          <p className="mt-3 text-xs text-slate-600">No source link for this item.</p>
        ) : null}
      </div>
    </div>
  );
}

export function TripTimeline({ plan }: { plan: TripPlan }) {
  return (
    <div className="mt-10 space-y-10">
      <section>
        <h2 className="text-2xl font-semibold tracking-tight text-white">
          {plan.title}
        </h2>
        <p className="mt-2 max-w-3xl text-slate-400">{plan.summary}</p>
      </section>

      <section>
        <h3 className="mb-6 text-lg font-medium text-slate-200">
          Daily timeline
        </h3>
        <div className="relative">
          <div
            className="absolute left-[11px] top-3 bottom-3 w-px bg-gradient-to-b from-teal-700/50 via-slate-700 to-slate-800 md:left-1/2 md:-translate-x-px"
            aria-hidden
          />
          <ol className="relative space-y-12">
            {plan.days.map((d) => (
              <li key={d.day_number} className="md:grid md:grid-cols-2 md:gap-8">
                <div
                  className={`mb-4 flex items-start gap-3 md:mb-0 md:justify-end md:pr-10 ${
                    d.day_number % 2 === 0 ? "md:order-2 md:justify-start md:pl-10 md:pr-0" : ""
                  }`}
                >
                  <span className="relative z-10 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-teal-600 text-xs font-semibold text-white shadow-lg shadow-teal-900/40">
                    {d.day_number}
                  </span>
                  <div className="min-w-0 pt-0.5">
                    <p className="text-sm font-semibold text-teal-400">
                      {d.city}
                      {d.theme ? ` · ${d.theme}` : ""}
                    </p>
                  </div>
                </div>
                <div
                  className={`space-y-4 pl-10 md:pl-0 ${
                    d.day_number % 2 === 0 ? "md:order-1" : ""
                  }`}
                >
                  {d.activities.map((a, i) => (
                    <ActivityCard
                      key={`${d.day_number}-${i}`}
                      plan={plan}
                      city={d.city}
                      activity={a}
                      flip={i % 2 === 1}
                    />
                  ))}
                </div>
              </li>
            ))}
          </ol>
        </div>
      </section>

      {plan.verification_notes.length > 0 ? (
        <section>
          <h3 className="mb-2 text-lg font-medium text-amber-200/90">
            Verification
          </h3>
          <ul className="list-inside list-disc text-sm text-amber-100/80">
            {plan.verification_notes.map((n, i) => (
              <li key={i}>{n}</li>
            ))}
          </ul>
        </section>
      ) : null}

      {plan.tool_trace.length > 0 ? (
        <section>
          <h3 className="mb-2 text-lg font-medium text-slate-200">Tool trace</h3>
          <ul className="space-y-1 text-xs text-slate-500">
            {plan.tool_trace.map((t, i) => (
              <li key={i}>{t}</li>
            ))}
          </ul>
        </section>
      ) : null}

      <section>
        <h3 className="mb-3 text-lg font-medium text-slate-200">
          Retrieved sources
        </h3>
        <ul className="space-y-3">
          {plan.sources_used.slice(0, 12).map((s) => {
            const title =
              (s.metadata?.page_title as string) ||
              (s.metadata?.title as string) ||
              "Source";
            const src = (s.metadata?.source as string) || "";
            const city = (s.metadata?.city as string) || "";
            const headline = [title, src, city].filter(Boolean).join(" · ");
            const href = wikivoyageHref(s.metadata);
            return (
              <li
                key={s.id}
                className="rounded-lg border border-slate-800 bg-slate-900/30 p-3 text-xs text-slate-400"
              >
                <div className="flex flex-wrap items-center gap-2">
                  {href ? (
                    <a
                      href={href}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="font-medium text-teal-400 hover:text-teal-300"
                    >
                      {headline}
                    </a>
                  ) : (
                    <span className="font-medium text-teal-400">{headline}</span>
                  )}
                  <span className="font-mono text-[10px] text-slate-600">
                    {s.id.slice(0, 8)}…
                  </span>
                </div>
                <p className="mt-2 line-clamp-4 text-slate-500">{s.text}</p>
              </li>
            );
          })}
        </ul>
      </section>
    </div>
  );
}
