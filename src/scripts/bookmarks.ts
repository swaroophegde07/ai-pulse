// Local bookmark storage shared by the News, Research and Reader views.
const KEY = "ai_pulse_bookmarks";

export function getBookmarks(): string[] {
  try {
    const parsed = JSON.parse(localStorage.getItem(KEY) || "[]");
    return Array.isArray(parsed) ? parsed.filter((x) => typeof x === "string") : [];
  } catch {
    return [];
  }
}

function toast(message: string, color: string) {
  window.dispatchEvent(new CustomEvent("ai-pulse:toast", { detail: { message, color } }));
}

/** Toggle a bookmark and return whether the article is now saved. */
export function toggleBookmark(id: string): boolean {
  const set = new Set(getBookmarks());
  const saved = !set.has(id);
  if (saved) set.add(id);
  else set.delete(id);
  try {
    localStorage.setItem(KEY, JSON.stringify(Array.from(set)));
  } catch {}
  toast(saved ? "Article saved to bookmarks" : "Article removed from bookmarks", saved ? "bg-amber-400" : "bg-theme-muted");
  return saved;
}

/** Reflect saved state on every card bookmark button inside `root`. */
export function paintBookmarkButtons(root: ParentNode = document): void {
  const saved = new Set(getBookmarks());
  root.querySelectorAll<HTMLElement>("article.news-card").forEach((card) => {
    const btn = card.querySelector<HTMLButtonElement>(".bookmark-btn");
    const icon = btn?.querySelector<SVGElement>(".bookmark-icon");
    if (!btn || !icon) return;
    const isSaved = saved.has(card.dataset.id || "");
    btn.setAttribute("aria-pressed", isSaved ? "true" : "false");
    btn.classList.toggle("text-amber-800", isSaved);
    btn.classList.toggle("dark:text-amber-300", isSaved);
    btn.classList.toggle("text-theme-muted", !isSaved);
    icon.setAttribute("fill", isSaved ? "currentColor" : "none");
  });
}
