import type { Metadata } from "next";
import ResearchArticle from "@/components/research/ResearchArticle";

// 메타데이터는 정적 HTML (링크 미리보기 · 검색) 용이라 영어로 둔다. 화면 문구는 i18n research
// 날짜는 lib/research.ts (published · revised) 와 같게 둔다
const TITLE = "Two Ways to Win: What a Single Stuff Grade Hides";
const DESCRIPTION =
  "Two pitches with the same stuff grade can win in very different ways. An interpretable pitch-level model shows how each one misses bats, how it limits damage on contact, and where our usual definition of stuff falls short.";

export const metadata: Metadata = {
  title: `${TITLE} · Stuff Lab`,
  description: DESCRIPTION,
  authors: [{ name: "Yongwon Choi" }],
  openGraph: {
    type: "article",
    title: TITLE,
    description: DESCRIPTION,
    publishedTime: "2026-12-16",
    modifiedTime: "2026-12-17",
    authors: ["Yongwon Choi"],
    siteName: "Stuff Lab",
  },
  twitter: { card: "summary", title: TITLE, description: DESCRIPTION },
};

export default function ResearchPage() {
  return <ResearchArticle />;
}
