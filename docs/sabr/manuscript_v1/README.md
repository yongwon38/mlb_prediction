# SABR 출품 원고 v1 백업 (피드백 반영 전 원본)

- 원본 공개 : 2026-12-16 (KST), https://stuff-lab.vercel.app/research
- git 태그 : `sabr-manuscript-v1` (커밋 `8d167cb`)
- 수치 출처 : `outputs/sabr/` (`experiments/sabr_validation.py`, 2026-12-16 실행). 이 폴더와 스크립트는 바꾸지 않는다.

| 파일 | 내용 |
|---|---|
| `manuscript_v1_en.md` | 라이브 페이지 영어 본문 (렌더링 텍스트) |
| `manuscript_v1_ko.md` | 라이브 페이지 한국어 본문 (렌더링 텍스트) |
| `research.ts` | 원본 수치 파일 (`web/lib/research.ts`) |
| `ResearchArticle.tsx` | 원본 페이지 컴포넌트 |
| `page.tsx` | 원본 라우트 (`web/app/research/page.tsx`, OG 메타) |

원본 문구 (i18n `research` 블록) 는 태그에서 볼 수 있다 : `git show sabr-manuscript-v1:web/lib/i18n/en.ts`, `git show sabr-manuscript-v1:web/lib/i18n/ko.ts`
