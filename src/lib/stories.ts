// Build-time "developing threads": named products, models and organisations that
// keep reappearing across publishers in recent coverage. Grouping is purely
// keyword-based; it does not verify that reports describe the same event.
import { publishedMs, type ArticleItem } from "./articles";

const DAY_MS = 24 * 60 * 60 * 1000;
const WINDOW_DAYS = 21;
const MAX_TAG_DF = 25;
const MIN_TAG_DF = 3;
const TIMELINE_LIMIT = 5;

// Broad subjects that recur constantly; they describe topics, not stories.
const GENERIC_KEYS = new Set([
  "ai", "agi", "genai", "llm", "llms", "ml", "nlp", "rag", "api", "apis", "gpu", "gpus",
  "agents", "ai agents", "llm agents", "open source", "open-source", "open-source ai",
  "ai models", "ai research", "ai adoption", "ai infrastructure", "enterprise ai",
  "multimodal ai", "physical ai", "python", "rust", "github", "google", "microsoft",
]);

export type ThreadRole = "Primary source" | "Independent reporting" | "Research / preprint" | "Technical / analysis";

export interface ThreadEntry {
  id: string;
  title: string;
  url: string;
  company: string;
  date: string;
  role: ThreadRole;
  titled: boolean;
}

export interface StoryThread {
  key: string;
  label: string;
  score: number;
  memberCount: number;
  publishers: string[];
  dayCount: number;
  firstMs: number;
  lastMs: number;
  timeline: ThreadEntry[];
}

export function threadRole(sourceType: string | null): ThreadRole {
  const s = (sourceType || "").toLowerCase();
  if (s.includes("primary") || s.includes("laboratory")) return "Primary source";
  if (s.includes("independent")) return "Independent reporting";
  if (s.includes("research") || s.includes("preprint")) return "Research / preprint";
  return "Technical / analysis";
}

const isArxiv = (a: ArticleItem) => a.company.toLowerCase().includes("arxiv");

const escapeRegExp = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const keyPattern = (key: string, flags = "") =>
  new RegExp(`(?<![a-z0-9])${escapeRegExp(key)}(?![a-z0-9])`, flags);

/** Keys written with capitals in most summary mentions read as names (Gemini, GPT-6), not topics. */
function looksLikeName(key: string, summaries: string): boolean {
  const rx = keyPattern(key, "gi");
  let total = 0;
  let capitalised = 0;
  for (const match of summaries.matchAll(rx)) {
    total++;
    if (match[0] !== match[0].toLowerCase()) capitalised++;
  }
  return total >= 3 && capitalised / total >= 0.7;
}

export function buildStoryThreads(items: ArticleItem[], nowMs: number, limit = 3): StoryThread[] {
  const dated = items.filter((a) => {
    const ms = publishedMs(a);
    return ms > 0 && ms <= nowMs;
  });
  if (dated.length === 0) return [];
  const newestMs = Math.max(...dated.map(publishedMs));
  const recent = dated.filter((a) => !isArxiv(a) && newestMs - publishedMs(a) <= WINDOW_DAYS * DAY_MS);

  const df = new Map<string, number>();
  const spellings = new Map<string, Map<string, number>>();
  for (const a of items) {
    for (const raw of new Set(a.tags.map((t) => t.trim()).filter(Boolean))) {
      const key = raw.toLowerCase();
      df.set(key, (df.get(key) || 0) + 1);
      const forms = spellings.get(key) ?? new Map<string, number>();
      forms.set(raw, (forms.get(raw) || 0) + 1);
      spellings.set(key, forms);
    }
  }

  const summaries = items.map((a) => a.summary).join("\n");
  const candidates = [...df.entries()]
    .filter(([key, count]) => count >= MIN_TAG_DF && count <= MAX_TAG_DF && key.length >= 3 && !GENERIC_KEYS.has(key))
    .map(([key]) => key)
    .filter((key) => /\d/.test(key) || looksLikeName(key, summaries));

  const threads: (StoryThread & { ids: Set<string> })[] = [];
  for (const key of candidates) {
    const rx = keyPattern(key);
    const members: { a: ArticleItem; titled: boolean }[] = [];
    for (const a of recent) {
      const titled = rx.test(a.title.toLowerCase());
      if (titled || rx.test(a.tags.join(",").toLowerCase())) members.push({ a, titled });
    }
    const titledCount = members.filter((m) => m.titled).length;
    const publishers = [...new Set(members.map((m) => m.a.company))];
    const days = new Set(members.map((m) => (m.a.date || "").slice(0, 10)));
    if (members.length < 3 || publishers.length < 2 || titledCount < 2 || days.size < 2) continue;

    const times = members.map((m) => publishedMs(m.a));
    const lastMs = Math.max(...times);
    const score = titledCount * 3 + publishers.length * 2 + members.length - 0.5 * ((newestMs - lastMs) / DAY_MS);

    // Headlines naming the key come first, then the most recent mentions.
    const picked = [...members]
      .sort((x, y) => Number(y.titled) - Number(x.titled) || publishedMs(y.a) - publishedMs(x.a))
      .slice(0, TIMELINE_LIMIT)
      .sort((x, y) => publishedMs(x.a) - publishedMs(y.a));

    const forms = spellings.get(key);
    const label = forms ? [...forms.entries()].sort((x, y) => y[1] - x[1])[0][0] : key;

    threads.push({
      key,
      label,
      score,
      memberCount: members.length,
      publishers,
      dayCount: days.size,
      firstMs: Math.min(...times),
      lastMs,
      timeline: picked.map(({ a, titled }) => ({
        id: a.id,
        title: a.title,
        url: a.url,
        company: a.company,
        date: a.date || "",
        role: threadRole(a.source_type),
        titled,
      })),
      ids: new Set(members.map((m) => m.a.id)),
    });
  }

  threads.sort((x, y) => y.score - x.score);
  const kept: (StoryThread & { ids: Set<string> })[] = [];
  for (const t of threads) {
    const overlaps = kept.some((k) => {
      let shared = 0;
      for (const id of t.ids) if (k.ids.has(id)) shared++;
      return shared / Math.min(t.ids.size, k.ids.size) > 0.5;
    });
    if (!overlaps) kept.push(t);
    if (kept.length >= limit) break;
  }
  return kept.map(({ ids: _ids, ...thread }) => thread);
}
