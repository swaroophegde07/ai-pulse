// Homepage "For you": since-last-visit briefing, the follows panel and every
// follow toggle on the page. Visit history and follows live in localStorage only.
import { escapeHtml } from "../lib/articles";
import {
  headlineFetchedMs,
  rankHeadlines,
  relativeTime,
  renderHeadlineRow,
  topRecent,
  type Headline,
} from "../lib/briefing";
import { loadArticleIndex, type IndexedArticle } from "./articleIndex";
import { FOLLOWS_EVENT, followUrl, getFollows, importFollows, isFollowing, matchesFollow, shareFollowsUrl, toggleFollow, type Follow, type FollowType } from "./follows";

const VISIT_KEY = "ai_pulse_last_visit";
const BASELINE_KEY = "ai_pulse_visit_baseline";
const WEEK_MS = 7 * 24 * 60 * 60 * 1000;

interface Visit {
  /** Newest ingestion time the reader had been shown. */
  seen: number;
  /** When that visit happened. */
  at: number;
}

function parseVisit(raw: string | null): Visit | null {
  try {
    const v = JSON.parse(raw || "null");
    return v && typeof v.seen === "number" && typeof v.at === "number" ? v : null;
  } catch {
    return null;
  }
}

/**
 * The previous visit, fixed for the whole browser session so reloads don't
 * reset "new". The stored visit is advanced to the current data immediately.
 */
function resolveBaseline(newestSeen: number): Visit | null {
  let baseline: Visit | null = null;
  try {
    const session = sessionStorage.getItem(BASELINE_KEY);
    if (session !== null) {
      baseline = parseVisit(session);
    } else {
      baseline = parseVisit(localStorage.getItem(VISIT_KEY));
      sessionStorage.setItem(BASELINE_KEY, JSON.stringify(baseline));
    }
  } catch {}
  try {
    const stored = parseVisit(localStorage.getItem(VISIT_KEY));
    localStorage.setItem(VISIT_KEY, JSON.stringify({ seen: Math.max(newestSeen, stored?.seen ?? 0), at: Date.now() }));
  } catch {}
  return baseline;
}

function setBaseline(visit: Visit) {
  try {
    sessionStorage.setItem(BASELINE_KEY, JSON.stringify(visit));
  } catch {}
}

const byId = <T extends HTMLElement>(id: string) => document.getElementById(id) as T | null;

function renderSinceVisit(headlines: Headline[], baseline: Visit | null) {
  const eyebrow = byId("since-visit-eyebrow");
  const title = byId("since-visit-title");
  const note = byId("since-visit-note");
  const list = byId("since-visit-list");
  const caughtUp = byId<HTMLButtonElement>("since-visit-caught-up");
  if (!eyebrow || !title || !note || !list) return;

  const now = Date.now();
  let items: Headline[];
  let showCaughtUp = false;

  if (!baseline) {
    eyebrow.textContent = "Your briefing";
    title.textContent = "Start here: the stories that matter most right now";
    note.textContent = "Come back later and this panel will show only what's new since this visit.";
    items = topRecent(headlines, 2, 3);
  } else {
    const fresh = headlines.filter((h) => headlineFetchedMs(h) > baseline.seen);
    const oldest = Math.min(...headlines.map(headlineFetchedMs));
    const away = relativeTime(baseline.at, now) || "recently";
    if (fresh.length > 0) {
      const more = baseline.seen < oldest ? "+" : "";
      eyebrow.textContent = "Since your last visit";
      title.textContent = `${fresh.length}${more} new ${fresh.length === 1 ? "story" : "stories"} since you were here`;
      note.textContent = `Last visit ${away}. Most important first.`;
      items = rankHeadlines(fresh, 5);
      showCaughtUp = true;
    } else {
      eyebrow.textContent = "You're all caught up";
      title.textContent = "Nothing new since your last visit";
      note.textContent = `Last visit ${away}. Worth catching up on from the past week:`;
      items = topRecent(headlines, 7, 3);
    }
  }

  list.innerHTML = items.length
    ? items.map((h) => renderHeadlineRow(h, now)).join("")
    : `<li class="text-xs text-theme-muted">No recent stories yet. Check back after the next pipeline run.</li>`;
  caughtUp?.classList.toggle("hidden", !showCaughtUp);
}

function followTypeLabel(type: FollowType): string {
  return type === "publisher" ? "Lab" : type === "topic" ? "Topic" : "Story";
}

function paintFollowButtons() {
  document.querySelectorAll<HTMLButtonElement>("[data-follow-type][data-follow-value]").forEach((btn) => {
    const on = isFollowing(btn.dataset.followType as FollowType, btn.dataset.followValue || "");
    btn.setAttribute("aria-pressed", String(on));
    btn.hidden = false;
    const icon = btn.querySelector("[data-follow-icon]");
    if (icon) icon.textContent = on ? "✓" : "+";
    const text = btn.querySelector("[data-follow-text]");
    if (text) text.textContent = (on ? btn.dataset.followTextOn : btn.dataset.followTextOff) || text.textContent;
  });
}

function followRow(f: Follow, base: string, detail: string, latest: IndexedArticle | null): string {
  const latestHtml = latest
    ? `<a href="${escapeHtml(latest.item.url)}" target="_blank" rel="noopener noreferrer" class="block text-xs text-theme-muted mt-1 truncate hover:text-emerald-700 dark:hover:text-emerald-400 transition-colors">Latest: ${escapeHtml(latest.item.title)}</a>`
    : "";
  return `<div class="flex items-start gap-3 rounded-lg border border-theme-border-subtle bg-theme-page px-3 py-2.5">
  <span class="mt-0.5 shrink-0 font-mono text-[9px] uppercase tracking-wider px-1.5 py-0.5 rounded border border-theme-border text-theme-muted">${followTypeLabel(f.type)}</span>
  <div class="min-w-0 flex-1">
    <div class="flex items-baseline justify-between gap-2">
      <a href="${escapeHtml(followUrl(base, f))}" class="text-sm font-semibold text-theme-primary truncate hover:text-emerald-700 dark:hover:text-emerald-400 transition-colors">${escapeHtml(f.label)}</a>
      <span class="shrink-0 font-mono text-[10px] text-theme-muted">${detail}</span>
    </div>
    ${latestHtml}
  </div>
  <button type="button" class="shrink-0 -mr-1 px-1.5 rounded text-theme-muted hover:text-rose-600 transition-colors" data-unfollow-type="${f.type}" data-unfollow-value="${escapeHtml(f.value)}" data-unfollow-label="${escapeHtml(f.label)}" aria-label="Unfollow ${escapeHtml(f.label)}">×</button>
</div>`;
}

let followRender = 0;

async function renderFollows(base: string, baseline: Visit | null) {
  const panel = byId("follows-panel");
  const list = byId("follows-list");
  const title = byId("follows-title");
  const note = byId("follows-note");
  const suggestLabel = byId("follows-suggest-label");
  const shareButton = byId<HTMLButtonElement>("share-follows-btn");
  const exportButton = byId<HTMLButtonElement>("export-follows-btn");
  if (!panel || !list || !title || !note) return;
  panel.hidden = false;

  const follows = getFollows();
  for (const button of [shareButton, exportButton]) {
    if (button) button.disabled = follows.length === 0;
  }
  const run = ++followRender;
  if (follows.length === 0) {
    list.hidden = true;
    list.innerHTML = "";
    title.textContent = "Track what you care about";
    note.textContent = "Follow storylines, labs and topics. Your list stays in this browser.";
    if (suggestLabel) suggestLabel.textContent = "Suggestions";
    return;
  }

  title.textContent = `Following ${follows.length}`;
  note.textContent = "Matches across the full archive. Click a follow to open it in the News feed.";
  if (suggestLabel) suggestLabel.textContent = "Add more";
  list.hidden = false;
  list.innerHTML = follows.map((f) => followRow(f, base, "Loading…", null)).join("");

  let index: IndexedArticle[];
  try {
    index = await loadArticleIndex(`${base}/data/articles.json`);
  } catch {
    if (run === followRender) list.innerHTML = follows.map((f) => followRow(f, base, "Couldn't load matches", null)).join("");
    return;
  }
  if (run !== followRender) return;

  const now = Date.now();
  const newestMs = Math.max(0, ...index.map((e) => (e.dateMs <= now ? e.dateMs : 0)));
  list.innerHTML = follows
    .map((f) => {
      const matches = index.filter((e) => matchesFollow(f, e));
      const week = matches.filter((e) => e.dateMs && e.dateMs <= now && newestMs - e.dateMs <= WEEK_MS).length;
      const fresh = baseline ? matches.filter((e) => new Date(e.item.fetched_at).getTime() > baseline.seen).length : 0;
      const latest = matches.filter((e) => e.dateMs <= now).sort((a, b) => b.dateMs - a.dateMs)[0] ?? null;
      const parts = [`${week} this week`];
      if (fresh > 0) parts.unshift(`<span class="text-emerald-700 dark:text-emerald-400 font-semibold">${fresh} new</span>`);
      if (matches.length === 0) parts.splice(0, parts.length, "No matches yet");
      return followRow(f, base, parts.join(" · "), latest);
    })
    .join("");
}

export function initHomeBriefing() {
  const root = byId("for-you");
  if (!root) return;
  const base = root.dataset.base || "";
  const fileInput = byId<HTMLInputElement>("import-follows-file");

  byId("share-follows-btn")?.addEventListener("click", async () => {
    const url = new URL(shareFollowsUrl(base), window.location.origin).toString();
    try {
      await navigator.clipboard.writeText(url);
      window.dispatchEvent(new CustomEvent("ai-pulse:toast", { detail: { message: "Share link copied", color: "bg-emerald-500" } }));
    } catch {
      window.prompt("Copy your share link:", url);
    }
  });

  byId("export-follows-btn")?.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(getFollows(), null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "ai-pulse-follows.json";
    anchor.click();
    URL.revokeObjectURL(url);
  });

  byId("import-follows-btn")?.addEventListener("click", () => fileInput?.click());
  fileInput?.addEventListener("change", async () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    let added = 0;
    try {
      added = importFollows(await file.text());
    } catch {
      window.dispatchEvent(new CustomEvent("ai-pulse:toast", { detail: { message: "Couldn't read that follows file", color: "bg-rose-500" } }));
      fileInput.value = "";
      return;
    }
    window.dispatchEvent(new CustomEvent("ai-pulse:toast", { detail: { message: added ? `Imported ${added} follows` : "No new follows found", color: added ? "bg-emerald-500" : "bg-theme-muted" } }));
    fileInput.value = "";
  });

  let headlines: Headline[] = [];
  try {
    headlines = JSON.parse(byId("home-headlines")?.textContent || "[]");
  } catch {}

  const newestSeen = Math.max(0, ...headlines.map(headlineFetchedMs));
  let baseline = resolveBaseline(newestSeen);
  renderSinceVisit(headlines, baseline);

  byId("since-visit-caught-up")?.addEventListener("click", () => {
    baseline = { seen: newestSeen, at: Date.now() };
    setBaseline(baseline);
    renderSinceVisit(headlines, baseline);
    void renderFollows(base, baseline);
  });

  document.addEventListener("click", (event) => {
    const target = event.target as HTMLElement | null;
    const toggle = target?.closest<HTMLButtonElement>("[data-follow-type][data-follow-value]");
    if (toggle) {
      toggleFollow(toggle.dataset.followType as FollowType, toggle.dataset.followValue || "", toggle.dataset.followLabel || "");
      return;
    }
    const unfollow = target?.closest<HTMLButtonElement>("[data-unfollow-type]");
    if (unfollow) {
      toggleFollow(unfollow.dataset.unfollowType as FollowType, unfollow.dataset.unfollowValue || "", unfollow.dataset.unfollowLabel || "");
    }
  });

  window.addEventListener(FOLLOWS_EVENT, () => {
    paintFollowButtons();
    void renderFollows(base, baseline);
  });
  window.addEventListener("storage", (event) => {
    if (event.key === "ai_pulse_follows") {
      paintFollowButtons();
      void renderFollows(base, baseline);
    }
  });

  paintFollowButtons();
  void renderFollows(base, baseline);
}
