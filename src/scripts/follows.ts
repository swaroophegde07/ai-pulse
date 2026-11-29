// On-device follows: searches, publishers and topics a reader wants to track.
// Stored only in localStorage; nothing leaves the browser.
export type FollowType = "query" | "publisher" | "topic";

export interface Follow {
  type: FollowType;
  value: string;
  label: string;
  added: number;
}

/** Minimal shape needed to test an article against a follow. */
export interface Followable {
  text: string;
  company: string;
  topics: string[];
}

const KEY = "ai_pulse_follows";
export const FOLLOWS_EVENT = "ai-pulse:follows-changed";

export function getFollows(): Follow[] {
  try {
    const parsed = JSON.parse(localStorage.getItem(KEY) || "[]");
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (f): f is Follow =>
        !!f && ["query", "publisher", "topic"].includes(f.type) && typeof f.value === "string" && f.value !== ""
    );
  } catch {
    return [];
  }
}

function save(list: Follow[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(list));
  } catch {}
  window.dispatchEvent(new CustomEvent(FOLLOWS_EVENT));
}

export function isFollowing(type: FollowType, value: string): boolean {
  const v = value.toLowerCase();
  return getFollows().some((f) => f.type === type && f.value === v);
}

/** Toggle a follow and return whether it is now followed. */
export function toggleFollow(type: FollowType, value: string, label: string): boolean {
  const v = value.toLowerCase().trim();
  if (!v) return false;
  const list = getFollows();
  const idx = list.findIndex((f) => f.type === type && f.value === v);
  if (idx >= 0) {
    list.splice(idx, 1);
    save(list);
    window.dispatchEvent(new CustomEvent("ai-pulse:toast", { detail: { message: `Unfollowed ${label}`, color: "bg-theme-muted" } }));
    return false;
  }
  list.push({ type, value: v, label: label.trim() || v, added: Date.now() });
  save(list);
  window.dispatchEvent(new CustomEvent("ai-pulse:toast", { detail: { message: `Following ${label}`, color: "bg-emerald-500" } }));
  return true;
}

export function matchesFollow(f: Follow, a: Followable): boolean {
  if (f.type === "publisher") return a.company === f.value;
  if (f.type === "topic") return a.topics.includes(f.value);
  return a.text.includes(f.value);
}

export function followUrl(base: string, f: Follow): string {
  const param = f.type === "query" ? "q" : f.type;
  return `${base}/news/?${param}=${encodeURIComponent(f.value)}`;
}
