import type { Metadata } from "next";
import Script from "next/script";
import "./globals.css";
import AppNav from "@/components/AppNav";
import SiteFooter from "@/components/SiteFooter";
import { LANG_INIT_SCRIPT } from "@/lib/i18n/init";

const DESCRIPTION =
  "Location-free MLB Stuff grades (20–80) for graded pitches since 2024 (waste pitches excluded), from an interpretable neural network that splits each grade into a whiff path and a contact path.";

export const metadata: Metadata = {
  metadataBase: new URL("https://stuff-lab.vercel.app"),
  title: "Stuff Lab · MLB Stuff grades",
  description: DESCRIPTION,
  openGraph: { type: "website", siteName: "Stuff Lab", title: "Stuff Lab · MLB Stuff grades", description: DESCRIPTION, locale: "en_US" },
  twitter: { card: "summary", title: "Stuff Lab · MLB Stuff grades", description: DESCRIPTION },
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    // 언어 속성은 첫 렌더 전 스크립트가 바꾸므로 html 속성 불일치 경고는 무시
    <html lang="en" className="h-full antialiased" suppressHydrationWarning>
      <head>
        {/* Pretendard (한글·라틴 UI 글꼴, 쓰인 글자만 내려받는 dynamic subset) */}
        <link rel="preconnect" href="https://cdn.jsdelivr.net" crossOrigin="anonymous" />
        <link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css" />
      </head>
      <body className="min-h-full flex flex-col font-sans">
        <Script id="lang-init" strategy="beforeInteractive">
          {LANG_INIT_SCRIPT}
        </Script>
        <AppNav />
        {children}
        <SiteFooter />
      </body>
    </html>
  );
}
