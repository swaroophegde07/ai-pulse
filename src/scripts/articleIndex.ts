// Loads the compact article archive once per page and pre-computes search data.
import { importanceScore, publishedMs, searchHaystack, toArticleItem, type ArticleItem } from "../lib/articles";

export interface IndexedArticle {
  item: ArticleItem;
  text: string;
  dateMs: number;
  dayKey: string;
  importance: number;
  company: string;
  category: string;
  topics: string[];
}

let pending: Promise<IndexedArticle[]> | null = null;

export function loadArticleIndex(url: string): Promise<IndexedArticle[]> {
  if (!pending) {
    pending = fetch(url, { credentials: "same-origin" })
      .then((res) => {
        if (!res.ok) throw new Error(`Archive request failed: ${res.status}`);
        return res.json();
      })
      .then((rows: unknown[]) =>
        rows.map((raw) => {
          const item = toArticleItem(raw as Parameters<typeof toArticleItem>[0]);
          const dateMs = publishedMs(item);
          return {
            item,
            text: searchHaystack(item),
            dateMs,
            dayKey: dateMs ? new Date(dateMs).toISOString().slice(0, 10) : "",
            importance: importanceScore(item),
            company: item.company.toLowerCase(),
            category: item.category.toLowerCase(),
            topics: item.topics.map((t) => t.toLowerCase()),
          };
        })
      )
      .catch((err) => {
        pending = null;
        throw err;
      });
  }
  return pending;
}
