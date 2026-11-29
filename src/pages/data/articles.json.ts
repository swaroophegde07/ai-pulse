// src/pages/data/articles.json.ts — compact article archive loaded on demand by
// the News and Research pages, so their HTML only carries the first page of cards.
import type { APIRoute } from "astro";
import { compactArticle } from "../../lib/articles";
import { getArticleItems } from "../../lib/feedData";

export const GET: APIRoute = () =>
  new Response(JSON.stringify(getArticleItems().map(compactArticle)), {
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
