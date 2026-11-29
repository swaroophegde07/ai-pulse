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

function normalizeFollows(parsed: unknown): Follow[] {
  if (!Array.isArray(parsed)) return [];
  const seen = new Set<string>();
  return parsed
    .filter(
      (f): f is Follow =>
        !!f &&
        ["query", "publisher", "topic"].includes(f.type) &&
        typeof f.value === "string" &&
        f.value.trim() !== ""
    )
    .slice(0, 50)
    .map((f) => ({
      type: f.type,
      value: f.value.trim().toLowerCase().slice(0, 160),
      label: (typeof f.label === "string" ? f.label : f.value).trim().slice(0, 160),
      added: typeof f.added === "number" ? f.added : 0,
    }))
    .filter((f) => {
      const key = `${f.type}:${f.value}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
}

export function parseFollows(raw: string): Follow[] {
  try {
    return normalizeFollows(JSON.parse(raw));
  } catch {
    return [];
  }
}

export function getFollows(): Follow[] {
  return parseFollows(localStorage.getItem(KEY) || "[]");
}

function save(list: Follow[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(list));
  } catch {}
  window.dispatchEvent(new CustomEvent(FOLLOWS_EVENT));
}

export function importFollows(raw: string): number {
  const merged = getFollows();
  const initialCount = merged.length;
  const existing = new Set(merged.map((f) => `${f.type}:${f.value}`));
  const parsed: unknown = JSON.parse(raw);
  if (!Array.isArray(parsed)) throw new Error("Follows file must contain a JSON array");
  const incoming = normalizeFollows(parsed);
  for (const follow of incoming) {
    const key = `${follow.type}:${follow.value}`;
    if (!existing.has(key) && merged.length < 50) {
      merged.push({ ...follow, added: Date.now() });
      existing.add(key);
    }
  }
  save(merged);
  return merged.length - initialCount;
}

export function shareFollowsUrl(base: string, follows = getFollows()): string {
  const params = new URLSearchParams({ view: "following", follows: JSON.stringify(follows) });
  return `${base}/news/?${params.toString()}`;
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
