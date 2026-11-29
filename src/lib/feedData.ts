// Build-time access to the article feed. Never import this from client scripts:
// it inlines the whole feed. Browsers load /data/articles.json instead.
import feedData from "../data/feed.json";
import { compareNewest, toArticleItem, type ArticleItem, type FeedRecord } from "./articles";

let cached: ArticleItem[] | null = null;

/** Every non-demo article, newest publication first. */
export function getArticleItems(): ArticleItem[] {
  if (!cached) {
    cached = (feedData as FeedRecord[])
      .filter((a) => !a._demo)
      .map((a) => toArticleItem(a))
      .sort(compareNewest);
  }
  return cached;
}
