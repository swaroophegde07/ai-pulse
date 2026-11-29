// Shared, isomorphic article helpers. The same card renderer runs at build time
// (NewsCard.astro) and in the browser (News/Research pages render cards from
// /data/articles.json), so markup never drifts between the two.
import { brandHue, brandMark } from "./visuals";

export interface SourceItem {
  title?: string;
  url: string;
  publisher?: string;
}

export interface FeedRecord {
  id: string;
  title: string;
  company: string;
  source: string;
  summary: string;
  url: string;
  date: string | null;
  category: string;
  fetched_at: string;
  _demo?: boolean;
  topics?: string[];
  tags?: string[];
  key_points?: string[];
  impact_score?: number | null;
  sources?: SourceItem[];
  priority_label?: string;
  priority_explanation?: string;
  priority_score?: number;
  why_it_matters?: string;
  source_type?: string;
  summary_status?: string;
  image_url?: string | null;
  summary_provider?: string | null;
  summary_model?: string | null;
}

export interface ArticleItem {
  id: string;
  title: string;
  company: string;
  source: string;
  summary: string;
  url: string;
  date: string | null;
  fetched_at: string;
  category: string;
  topics: string[];
  tags: string[];
  key_points: string[];
  impact_score: number | null;
  sources: SourceItem[];
  priority_label: string | null;
  priority_explanation: string | null;
  priority_score: number | null;
  why_it_matters: string | null;
  source_type: string | null;
  summary_status: string | null;
  image_url: string | null;
  summary_provider: string | null;
  summary_model: string | null;
  demo: boolean;
}

const str = (v: unknown, fallback = ""): string => (typeof v === "string" ? v : fallback);
const strOrNull = (v: unknown): string | null => (typeof v === "string" && v !== "" ? v : null);
const strList = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];

/** Fill defaults for a feed record or a compact JSON record. */
export function toArticleItem(raw: Partial<FeedRecord> & { demo?: boolean }): ArticleItem {
  const sources = Array.isArray(raw.sources)
    ? raw.sources.filter((s): s is SourceItem => !!s && typeof s.url === "string")
    : [];
  return {
    id: str(raw.id),
    title: str(raw.title),
    company: str(raw.company),
    source: str(raw.source),
    summary: str(raw.summary),
    url: str(raw.url),
    date: strOrNull(raw.date),
    fetched_at: str(raw.fetched_at),
    category: str(raw.category, "News") || "News",
    topics: strList(raw.topics),
    tags: strList(raw.tags),
    key_points: strList(raw.key_points),
    impact_score: typeof raw.impact_score === "number" ? raw.impact_score : null,
    sources,
    priority_label: strOrNull(raw.priority_label),
    priority_explanation: strOrNull(raw.priority_explanation),
    priority_score: typeof raw.priority_score === "number" ? raw.priority_score : null,
    why_it_matters: strOrNull(raw.why_it_matters),
    source_type: strOrNull(raw.source_type),
    summary_status: strOrNull(raw.summary_status),
    image_url: strOrNull(raw.image_url),
    summary_provider: strOrNull(raw.summary_provider),
    summary_model: strOrNull(raw.summary_model),
    demo: raw.demo === true || raw._demo === true,
  };
}

/** Drop empty values so the client archive stays small; `toArticleItem` refills them. */
export function compactArticle(item: ArticleItem): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(item)) {
    if (value === null || value === "" || value === false) continue;
    if (Array.isArray(value) && value.length === 0) continue;
    out[key] = value;
  }
  return out;
}

export function publishedMs(item: Pick<ArticleItem, "date">): number {
  if (!item.date) return 0;
  const ms = new Date(item.date).getTime();
  return Number.isNaN(ms) ? 0 : ms;
}

export function fetchedMs(item: Pick<ArticleItem, "fetched_at">): number {
  const ms = new Date(item.fetched_at).getTime();
  return Number.isNaN(ms) ? 0 : ms;
}

/** Newest publication first, ingestion time as the tie-breaker. */
export function compareNewest(a: ArticleItem, b: ArticleItem): number {
  return publishedMs(b) - publishedMs(a) || fetchedMs(b) - fetchedMs(a);
}

/** Editorial importance on a 1–10 scale, shared by the homepage, News sort and follows. */
export function importanceScore(
  a: Pick<ArticleItem, "impact_score" | "priority_label" | "priority_score">
): number {
  if (typeof a.impact_score === "number" && a.impact_score >= 1 && a.impact_score <= 10) {
    return a.impact_score;
  }
  const prio = (a.priority_label || "").toLowerCase();
  if (prio === "deep dive") return 8;
  if (prio === "must know") return 6;
  if (typeof a.priority_score === "number" && a.priority_score > 0) {
    return Math.min(10, Math.max(1, a.priority_score * 1.5));
  }
  return 3;
}

const GENERIC_MARKERS = [
  "Provides verified empirical",
  "Highlights important industry",
  "Expands foundation model",
  "Introduces algorithmic methodologies",
];

export function isGenericText(text?: string | null): boolean {
  return !text || text.trim().length === 0 || GENERIC_MARKERS.some((m) => text.includes(m));
}

export function validKeyPoints(item: Pick<ArticleItem, "key_points">): string[] {
  const kp = item.key_points;
  return kp.length === 3 && kp.every((p) => !isGenericText(p)) ? kp : [];
}

export function displayWhy(item: Pick<ArticleItem, "key_points" | "why_it_matters">): string | null {
  return validKeyPoints(item).length === 0 && !isGenericText(item.why_it_matters) ? item.why_it_matters : null;
}

const PROVIDER_NAMES: Record<string, string> = { gemini: "Gemini", groq: "Groq" };
export function providerName(provider: string | null): string | null {
  return provider ? (PROVIDER_NAMES[provider] ?? provider) : null;
}

export function formatDisplayDate(iso: string | null): string {
  if (!iso) return "Date unknown";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "Date unknown";
  return d.toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric", timeZone: "UTC" });
}

function formatFetchedAt(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" : d.toISOString().slice(0, 16).replace("T", " ") + " UTC";
}

export function escapeHtml(value: unknown): string {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const attr = (name: string, value: unknown): string =>
  value === undefined || value === null ? "" : ` ${name}="${escapeHtml(value)}"`;

/** Lowercased search text covering every field the News search looks at. */
export function searchHaystack(item: ArticleItem): string {
  return [
    item.title,
    item.company,
    item.summary,
    item.category,
    item.topics.join(","),
    (item.tags.length ? item.tags : item.topics).join(","),
    item.key_points.join(" "),
  ]
    .join("\n")
    .toLowerCase();
}

export type CoverSize = "sm" | "md" | "lg";
const COVER_SIZES: Record<CoverSize, string> = {
  sm: "article-cover--sm",
  md: "article-cover--md",
  lg: "article-cover--lg",
};

export function renderArticleCover(opts: {
  company: string;
  category: string;
  image_url?: string | null;
  size?: CoverSize;
  className?: string;
}): string {
  const hue = brandHue(opts.company);
  const hue2 = (hue + 40) % 360;
  const pattern = (opts.category || "news").toLowerCase().replace(/\s+/g, "-");
  const image = typeof opts.image_url === "string" && opts.image_url.startsWith("https://") ? opts.image_url : null;
  const cls = `article-cover ${COVER_SIZES[opts.size ?? "md"]} ${opts.className ?? ""}`;
  return (
    `<div class="${escapeHtml(cls)}" data-pattern="${escapeHtml(pattern)}" style="--h:${hue};--h2:${hue2}" aria-hidden="true">` +
    `<span class="article-cover__art"></span>` +
    (image
      ? `<img class="article-cover__img" src="${escapeHtml(image)}" alt="" loading="lazy" decoding="async" referrerpolicy="no-referrer" onerror="this.remove()">`
      : "") +
    `<span class="article-cover__mark">${escapeHtml(brandMark(opts.company))}</span>` +
    `</div>`
  );
}

const CATEGORY_STYLES: Record<string, string> = {
  News: "text-sky-700 dark:text-sky-400 bg-sky-500/10 border-sky-500/20",
  Research: "text-violet-700 dark:text-violet-400 bg-violet-500/10 border-violet-500/20",
  Benchmark: "text-amber-800 dark:text-amber-300 bg-amber-500/10 border-amber-500/20",
  "Product Release": "text-emerald-700 dark:text-emerald-400 bg-emerald-500/10 border-emerald-500/20",
  Opinion: "text-rose-700 dark:text-rose-400 bg-rose-500/10 border-rose-500/20",
};

const PRIORITY_STYLES: Record<string, string> = {
  "Must Know": "text-amber-800 dark:text-amber-300 bg-amber-500/10 border-amber-500/30",
  "Deep Dive": "text-cyan-700 dark:text-cyan-300 bg-cyan-500/10 border-cyan-500/30",
  "Worth a Look": "text-theme-muted bg-theme-elevated border-theme-border",
};

/** JSON consumed by ReaderModal via `data-article-payload`. */
export function readerPayload(item: ArticleItem): string {
  const tags = item.tags.length ? item.tags : item.topics;
  return JSON.stringify({
    id: item.id,
    title: item.title,
    company: item.company,
    source: item.source,
    summary: item.summary,
    url: item.url,
    date: item.date,
    displayDate: formatDisplayDate(item.date),
    category: item.category,
    topics: item.topics,
    tags,
    key_points: validKeyPoints(item),
    impact_score: item.impact_score,
    sources: item.sources,
    priority_label: item.priority_label,
    priority_explanation: item.priority_explanation,
    why_it_matters: displayWhy(item),
    source_type: item.source_type,
    summary_status: item.summary_status,
    image_url: item.image_url,
    summary_provider: providerName(item.summary_provider),
    summary_model: item.summary_model,
  });
}

const BOOKMARK_ICON =
  '<svg class="w-4 h-4 bookmark-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 5a2 2 0 012-2h10a2 2 0 012 2v16l-7-3.5L5 21V5z"></path></svg>';
const EXTERNAL_ICON =
  '<svg class="w-3 h-3 group-hover/link:translate-x-0.5 group-hover/link:-translate-y-0.5 transition-transform duration-150" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14"></path></svg>';
const EXPAND_ICON =
  '<svg class="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 8V4m0 0h4M4 4l5 5m11-1V4m0 0h-4m4 0l-5 5M4 16v4m0 0h4m-4 0l5-5m11 5l-5-5m5 5v-4m0 4h-4"></path></svg>';

function renderSummary(item: ArticleItem, hasKeyPoints: boolean): string {
  const { summary, summary_status: status } = item;
  const unavailable = !summary || summary.startsWith("[Automated summary unavailable]");
  const stripped = summary.replace("[Automated summary unavailable] ", "");
  if (hasKeyPoints && (unavailable || status === "pending_quota")) {
    return (
      `<div class="flex items-center gap-2 py-0.5">` +
      `<span class="inline-flex items-center gap-1.5 text-[10px] font-mono text-emerald-700 dark:text-emerald-400 bg-emerald-500/10 border border-emerald-500/20 px-2 py-0.5 rounded font-medium"><span class="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse"></span><span>Priority TL;DR Briefing</span></span>` +
      `<span class="text-[10px] font-mono text-theme-muted">${status === "pending_quota" ? "Extended narrative in queue" : "Executive 3-point briefing"}</span>` +
      `</div>`
    );
  }
  if (
    status === "publisher_excerpt" ||
    status === "unverified_excerpt" ||
    (summary.startsWith("[Automated summary unavailable] ") && summary.length > 40)
  ) {
    return `<p class="font-sans text-[13.5px] sm:text-sm text-theme-secondary leading-relaxed line-clamp-4"><span class="text-theme-muted font-mono text-[9px] mr-1 uppercase border border-theme-border bg-theme-elevated px-1 py-0.5 rounded tracking-wider">[Excerpt]</span>${escapeHtml(stripped)}</p>`;
  }
  if (status === "pending_quota") {
    const body =
      !unavailable && summary.length > 20
        ? escapeHtml(stripped)
        : `<span class="italic text-theme-muted">Summary pending quota refresh — read the original article.</span>`;
    return `<p class="font-sans text-[13.5px] sm:text-sm text-theme-secondary leading-relaxed line-clamp-4"><span class="text-amber-800 dark:text-amber-300 font-mono text-[9px] mr-1.5 uppercase border border-amber-500/30 px-1 py-0.5 rounded bg-amber-500/10">Summary in queue</span>${body}</p>`;
  }
  if (unavailable) {
    return `<p class="font-sans text-[13.5px] sm:text-sm text-theme-muted italic leading-relaxed line-clamp-4">Summary unavailable — read the original article.</p>`;
  }
  return `<p class="font-sans text-[13.5px] sm:text-sm text-theme-secondary leading-relaxed line-clamp-4">${escapeHtml(summary)}</p>`;
}

export interface RenderCardOptions {
  base: string;
  nowMs?: number;
  showCover?: boolean;
}

/** Full News card markup. Keep in sync with the styles in global.css (`.news-card`). */
export function renderNewsCard(item: ArticleItem, opts: RenderCardOptions): string {
  const { base, nowMs = Date.now(), showCover = true } = opts;
  const tags = item.tags.length ? item.tags : item.topics;
  const keyPoints = validKeyPoints(item);
  const why = displayWhy(item);
  const provider = providerName(item.summary_provider);
  const displayDate = formatDisplayDate(item.date);
  const displayFetched = formatFetchedAt(item.fetched_at);
  const articleMs = publishedMs(item);
  const isFresh = articleMs > 0 && articleMs <= nowMs && nowMs - articleMs <= 36 * 60 * 60 * 1000;
  const impact = item.impact_score;
  const catStyle = CATEGORY_STYLES[item.category] ?? CATEGORY_STYLES.News;
  const isNewsletterRoundup = /^(?:the download|the batch|the rundown|newsletter roundup)\s*:/i.test(item.title);

  let badge = "";
  if (impact !== null && impact >= 8) {
    badge = `<span class="font-mono text-[9px] font-semibold uppercase tracking-wider px-1.5 py-0.5 rounded border border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-300" title="Editorial Impact Score: ${impact}/10">High Impact · ${impact}/10</span>`;
  } else if (impact !== null && impact >= 6) {
    badge = `<span class="font-mono text-[9px] font-medium tracking-wider px-1.5 py-0.5 rounded border border-theme-border bg-theme-elevated text-theme-secondary" title="Editorial Impact Score: ${impact}/10">Impact ${impact}/10</span>`;
  } else if (item.priority_label) {
    const prioStyle = PRIORITY_STYLES[item.priority_label] ?? PRIORITY_STYLES["Worth a Look"];
    badge = `<span class="font-mono text-[9px] font-medium tracking-wider uppercase px-1.5 py-0.5 rounded border ${prioStyle}"${attr("title", item.priority_explanation)}>${escapeHtml(item.priority_label)}</span>`;
  }

  const timeTitle = item.date
    ? `Published: ${new Date(item.date).toUTCString()}${displayFetched ? ` · Ingested: ${displayFetched}` : ""}`
    : displayFetched
      ? `Ingested: ${displayFetched}`
      : "Publication date unverified";

  const keyPointsHtml = keyPoints.length
    ? `<div class="bg-theme-elevated border border-theme-border rounded-md p-3 space-y-2 text-theme-secondary">` +
      `<div class="font-mono text-[9px] uppercase tracking-wider text-theme-muted font-semibold mb-1 flex items-center justify-between"><span>AI-generated TL;DR</span><span class="text-[8px] text-emerald-700 dark:text-emerald-400 font-medium">Synthesized Analysis</span></div>` +
      (["What happened:", "Why it matters:", "Who is affected:"] as const)
        .map(
          (label, i) =>
            `<div class="flex items-start gap-1.5"><span class="font-mono text-emerald-700 dark:text-emerald-400 font-bold shrink-0 text-[10px]">${label}</span><span class="font-sans text-[13px] text-theme-secondary leading-snug">${escapeHtml(keyPoints[i])}</span></div>`
        )
        .join("") +
      `</div>`
    : "";

  const whyHtml = why
    ? `<div class="bg-theme-elevated border border-theme-border rounded px-2.5 py-1.5 text-theme-secondary leading-relaxed"><span class="font-mono text-emerald-700 dark:text-emerald-400 font-medium mr-1.5 uppercase tracking-wider text-[9px]">Why it matters:</span><span class="font-sans text-[13px] text-theme-secondary">${escapeHtml(why)}</span></div>`
    : "";

  const tagsHtml = tags.length
    ? `<div class="flex flex-wrap gap-1.5 pt-0.5">` +
      tags
        .slice(0, 5)
        .map(
          (t) =>
            `<a href="${escapeHtml(`${base}/news/?q=${encodeURIComponent(t.toLowerCase())}`)}" class="tag-pill chip-interactive text-[10px] font-mono text-theme-muted bg-theme-elevated hover:text-emerald-700 dark:hover:text-emerald-400 hover:border-theme-border-accent px-2 py-0.5 rounded border border-theme-border" data-tag="${escapeHtml(t.toLowerCase())}" title="${escapeHtml(`Filter articles tagged #${t}`)}">#${escapeHtml(t)}</a>`
        )
        .join("") +
      `</div>`
    : "";

  const providerHtml = provider
    ? `<span class="inline-flex items-center gap-1 font-mono text-[9px] uppercase tracking-wider text-theme-dim" title="${escapeHtml(item.summary_model ? `AI summary generated by ${provider} (${item.summary_model})` : `AI summary generated by ${provider}`)}"><span aria-hidden="true">✦</span> AI summary · ${escapeHtml(provider)}</span>`
    : "";

  const alsoHtml =
    item.sources.length > 1
      ? `<div class="font-mono text-[10px] text-theme-muted flex flex-wrap items-center gap-1.5 pt-0.5"><span class="text-theme-dim">Also reported by:</span>` +
        item.sources
          .slice(1)
          .map(
            (s) =>
              `<a href="${escapeHtml(s.url)}" target="_blank" rel="noopener noreferrer" class="text-theme-muted hover:text-emerald-700 dark:hover:text-emerald-400 transition-colors inline-flex items-center gap-0.5" title="${escapeHtml(s.title || s.publisher || "Source link")}"><span>${escapeHtml(s.publisher || "Source")}</span><span>↗</span></a>`
          )
          .join("") +
        `</div>`
      : "";

  return (
    `<article class="group relative flex flex-col bg-theme-surface border border-theme-border rounded-lg overflow-hidden hover:border-theme-border-accent hover:bg-theme-hover news-card cursor-pointer"` +
    attr("data-id", item.id) +
    attr("data-title", item.title.toLowerCase()) +
    attr("data-company", item.company.toLowerCase()) +
    attr("data-category", item.category.toLowerCase()) +
    attr("data-date", item.date ?? "") +
    attr("data-impact", impact ?? 0) +
    attr("data-priority", item.priority_label ? item.priority_label.toLowerCase() : "worth a look") +
    attr("data-article-payload", readerPayload(item)) +
    `>` +
    (item.demo
      ? `<div class="absolute top-0 left-0 right-0 h-px bg-gradient-to-r from-transparent via-amber-500/50 to-transparent"></div>`
      : "") +
    (showCover ? renderArticleCover({ company: item.company, category: item.category, image_url: item.image_url, size: "md" }) : "") +
    `<div class="flex flex-col flex-1 p-5 gap-3">` +
    `<div class="flex items-center justify-between gap-2 flex-wrap">` +
    `<div class="flex items-center gap-1.5 flex-wrap">` +
    `<span class="font-mono text-[10px] font-medium tracking-widest uppercase px-2 py-0.5 rounded border ${catStyle}">${escapeHtml(item.category)}</span>` +
    (isFresh
      ? `<span class="inline-flex items-center gap-1 font-mono text-[9px] uppercase tracking-wider px-1.5 py-0.5 rounded border border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400 font-semibold" title="Published within the last 36 hours"><span class="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" aria-hidden="true"></span>New</span>`
      : "") +
    (isNewsletterRoundup
      ? `<span class="font-mono text-[9px] uppercase tracking-wider px-1.5 py-0.5 rounded border border-sky-500/30 bg-sky-500/10 text-sky-800 dark:text-sky-300" title="This publisher entry may cover multiple stories">Newsletter roundup</span>`
      : "") +
    badge +
    `</div>` +
    `<div class="flex items-center gap-2">` +
    `<span class="font-mono text-[10px] text-theme-muted tracking-wide truncate max-w-[140px]" title="${escapeHtml(item.source_type ? `${item.company} (${item.source_type})` : item.company)}">` +
    (item.demo ? `<span class="text-amber-800 dark:text-amber-300 mr-1">[DEMO]</span>` : "") +
    `${escapeHtml(item.company)}</span>` +
    `<button type="button" class="bookmark-btn inline-flex items-center justify-center w-8 h-8 -mr-1.5 rounded text-theme-muted hover:text-amber-800 dark:hover:text-amber-300 hover:bg-theme-elevated focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-400 active:scale-90 transition-all duration-150 cursor-pointer"${attr("data-article-id", item.id)}${attr("data-article-title", item.title)}${attr("data-article-url", item.url)} aria-label="Save article bookmark" title="Save article to local bookmarks" aria-pressed="false">${BOOKMARK_ICON}</button>` +
    `</div>` +
    `</div>` +
    `<h3 class="font-sans text-[15px] sm:text-base font-semibold text-theme-primary leading-snug group-hover:text-emerald-700 dark:group-hover:text-emerald-400 transition-colors line-clamp-3"><a href="${escapeHtml(item.url)}" target="_blank" rel="noopener noreferrer" class="hover:text-emerald-700 dark:hover:text-emerald-400 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-emerald-500 rounded transition-colors">${escapeHtml(item.title)}</a></h3>` +
    renderSummary(item, keyPoints.length > 0) +
    keyPointsHtml +
    whyHtml +
    tagsHtml +
    `<footer class="flex flex-col gap-1.5 pt-2 border-t border-theme-border-subtle mt-auto">` +
    `<div class="flex items-center justify-between gap-2 flex-wrap">` +
    `<span class="font-mono text-[10px] text-theme-muted tracking-wide"${attr("title", item.source_type)}>${escapeHtml(item.source)}</span>` +
    `<time datetime="${escapeHtml(item.date ?? "")}" data-article-time="true" data-pubdate="${escapeHtml(item.date ?? "")}" class="font-mono text-[10px] text-theme-muted tracking-wide" title="${escapeHtml(timeTitle)}" aria-label="${escapeHtml(item.date ? `Published ${displayDate}` : "Publication date unverified")}">${escapeHtml(displayDate)}</time>` +
    `</div>` +
    providerHtml +
    alsoHtml +
    `<div class="flex items-center justify-between gap-2 mt-0.5 pt-0.5">` +
    `<a href="${escapeHtml(item.url)}" target="_blank" rel="noopener noreferrer" class="inline-flex items-center gap-1.5 font-mono text-[10px] text-theme-muted hover:text-emerald-700 dark:hover:text-emerald-400 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-emerald-500 rounded px-1 -mx-1 transition-colors duration-150 group/link w-fit" aria-label="${escapeHtml(`Read full article: ${item.title} (opens in new tab)`)}"><span>Read source</span>${EXTERNAL_ICON}</a>` +
    `<button type="button" class="expand-btn btn-interactive inline-flex items-center gap-1 font-mono text-[10px] text-theme-muted hover:text-emerald-700 dark:hover:text-emerald-400 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-emerald-500 rounded px-1.5 py-0.5 hover:bg-theme-elevated transition-colors cursor-pointer"${attr("data-expand-id", item.id)} title="Expand briefing into focused reader view" aria-label="${escapeHtml(`Expand full briefing for ${item.title}`)}"><span>Expand</span>${EXPAND_ICON}</button>` +
    `</div>` +
    `</footer>` +
    `</div>` +
    `</article>`
  );
}
