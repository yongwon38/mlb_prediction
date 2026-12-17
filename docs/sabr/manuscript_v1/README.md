# First version of the article (December 16, 2026)

This folder keeps the article as it was first published at https://stuff-lab.vercel.app/research, before the December 17 revision. The same version is pinned by tag `sabr-manuscript-v1` (commit `8d167cb`).

Its figures come from `experiments/sabr_validation.py` and are stored in `outputs/sabr/`. Both are left unchanged. The current version uses `experiments/sabr_validation_v2.py` and `outputs/sabr_v2/`.

| File | Contents |
|---|---|
| `manuscript_v1_en.md` | English text as rendered on the page |
| `manuscript_v1_ko.md` | Korean text as rendered on the page |
| `research.ts` | figures file (`web/lib/research.ts`) |
| `ResearchArticle.tsx` | page component |
| `page.tsx` | route and link-preview metadata (`web/app/research/page.tsx`) |

The original wording is also in the tag:

```bash
git show sabr-manuscript-v1:web/lib/i18n/en.ts
git show sabr-manuscript-v1:web/lib/i18n/ko.ts
```
