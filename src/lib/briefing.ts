// "Since your last visit" headlines. The homepage embeds a compact list of
// recently ingested stories; the same renderer runs at build time (no-JS
// fallback) and in the browser once the reader's last visit is known.
import { displayWhy, escapeHtml, fetchedMs, importanceScore, publishedMs, type ArticleItem } from "./articles";
import { brandHue } from "./visuals";

export interface Headline {
  id: string;
  t: string;
  c: string;
  u: string;
  d: string | null;
  f: string;
  k: string;
  i: number;
  w?: string;
}

const DAY_MS = 24 * 60 * 60 * 1000;

function shorten(text: string, max: number): string {
  const clean = text.replace(/\s+/g, " ").trim();
  return clean.length <= max ? clean : `${clean.slice(0, max - 1).replace(/\s+\S*$/, "")}…`;
}

export function toHeadline(a: ArticleItem): Headline {
  const why = displayWhy(a) || a.summary;
  return {
    id: a.id,
    t: a.title,
    c: a.company,
    u: a.url,
    d: a.date,
    f: a.fetched_at,
    k: a.category,
    i: Math.round(importanceScore(a) * 10) / 10,
    ...(why ? { w: shorten(why, 150) } : {}),
  };
}

/** Recently ingested stories, newest ingestion first. */
export function recentHeadlines(items: ArticleItem[], days = 10, cap = 180): Headline[] {
  const byFetch = [...items].sort((a, b) => fetchedMs(b) - fetchedMs(a));
  const newest = byFetch.length ? fetchedMs(byFetch[0]) : 0;
  return byFetch
    .filter((a) => newest - fetchedMs(a) <= days * DAY_MS)
    .slice(0, cap)
    .map(toHeadline);
}

export const headlineFetchedMs = (h: Headline) => fetchedMs({ fetched_at: h.f });
export const headlinePublishedMs = (h: Headline) => publishedMs({ date: h.d });

const byImportance = (a: Headline, b: Headline) =>
  b.i - a.i || headlinePublishedMs(b) - headlinePublishedMs(a) || headlineFetchedMs(b) - headlineFetchedMs(a);

/** The most important stories ingested within `days` of the newest ingestion. */
export function topRecent(list: Headline[], days: number, count: number): Headline[] {
  const newest = Math.max(0, ...list.map(headlineFetchedMs));
  return list
    .filter((h) => newest - headlineFetchedMs(h) <= days * DAY_MS)
    .sort(byImportance)
    .slice(0, count);
}

export function rankHeadlines(list: Headline[], count: number): Headline[] {
  return [...list].sort(byImportance).slice(0, count);
}

export function relativeTime(ms: number, nowMs: number): string {
  if (!ms) return "";
  const diff = Math.max(0, nowMs - ms);
  const mins = Math.round(diff / 60000);
  if (mins < 60) return mins <= 1 ? "just now" : `${mins} min ago`;
  const hours = Math.round(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.round(hours / 24);
  if (days < 14) return `${days} day${days === 1 ? "" : "s"} ago`;
  const weeks = Math.round(days / 7);
  return `${weeks} week${weeks === 1 ? "" : "s"} ago`;
}

function importanceTone(i: number): string {
  if (i >= 8) return "bg-rose-500";
  if (i >= 6) return "bg-amber-500";
  return "bg-emerald-500";
}

export function renderHeadlineRow(h: Headline, nowMs: number): string {
  const company = h.c.replace(/\s*\(.*?\)\s*/g, "");
  const when = relativeTime(headlinePublishedMs(h) || headlineFetchedMs(h), nowMs);
  return `<li class="briefing-row group flex gap-3">
  <span class="mt-1.5 w-2 h-2 rounded-full shrink-0 ${importanceTone(h.i)}" title="Importance ${h.i}/10" aria-hidden="true"></span>
  <div class="min-w-0">
    <div class="flex items-center gap-2 font-mono text-[10px] text-theme-muted">
      <span class="chart-swatch" style="--h:${brandHue(h.c)}" aria-hidden="true"></span>
      <span class="uppercase tracking-wider truncate">${escapeHtml(company)}</span>
      ${when ? `<span aria-hidden="true">·</span><span class="shrink-0">${escapeHtml(when)}</span>` : ""}
    </div>
    <a href="${escapeHtml(h.u)}" target="_blank" rel="noopener noreferrer" class="block text-sm font-semibold text-theme-primary leading-snug mt-0.5 group-hover:text-emerald-700 dark:group-hover:text-emerald-400 transition-colors">${escapeHtml(h.t)}<span class="sr-only"> (importance ${h.i} of 10, opens in a new tab)</span></a>
    ${h.w ? `<p class="text-xs text-theme-muted leading-relaxed mt-1 line-clamp-2">${escapeHtml(h.w)}</p>` : ""}
  </div>
</li>`;
}
