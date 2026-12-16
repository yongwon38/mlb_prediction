import type { Metadata } from "next";
import ResearchArticle from "@/components/research/ResearchArticle";

// 메타데이터는 정적 HTML (링크 미리보기 · 검색) 용이라 영어로 둔다. 화면 문구는 i18n research
const TITLE = "Two Ways to Win: Separating Whiff Stuff from Contact Stuff with an Interpretable Neural Network";
const DESCRIPTION =
  "A location-free MLB Stuff model that splits every grade exactly into a whiff path and a weak-contact path. Method, validation and 2026 findings from Stuff Lab.";

export const metadata: Metadata = {
  title: `${TITLE} · Stuff Lab`,
  description: DESCRIPTION,
  authors: [{ name: "Yongwon Choi" }],
  openGraph: { type: "article", title: TITLE, description: DESCRIPTION, publishedTime: "2026-12-17", authors: ["Yongwon Choi"], siteName: "Stuff Lab" },
  twitter: { card: "summary", title: TITLE, description: DESCRIPTION },
};

export default function ResearchPage() {
  return <ResearchArticle />;
}
