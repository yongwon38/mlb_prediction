# Stuff Lab

Stuff grades for every MLB pitch, computed from pitch physics only. Count, batter and location are not inputs.

- Site: https://stuff-lab.vercel.app
- Research article: [Two Ways to Win: What a Single Stuff Grade Hides](https://stuff-lab.vercel.app/research)

The site grades each pitch on the 20–80 scouting scale and splits every grade into a whiff path and a contact path. A GitHub Actions job pulls new Statcast data each day, grades the new pitches and redeploys the site.

## How a pitch is graded

1. **Batted-ball value.** A random forest turns exit velocity, launch angle, spray angle and attack angle into the probabilities of an out, a single, a double or triple, and a home run.
2. **Target score.** Those probabilities become an ordinal value (0 × out + 1 × single + 2 × double/triple + 3 × home run), mapped to a 0–1 score with a Gamma-to-Beta calibration. A whiff scores 0. Foul balls and taken pitches are not part of the training target.
3. **Stuff model.** CHIN predicts that score from velocity, movement, release point, extension, spin, arm angle, approach angle and differences from the pitcher's primary fastball. It has two heads, one for whiffs and one for contact quality, and its grade splits exactly by path, by factor and by factor combination.
4. **20–80 scale.** Predictions are converted to normal quantiles of the 2025 training distribution and reported as 50 + 10z.

Pitches far outside the zone, hit-by-pitches and pitches with missing tracking data are not graded. The model was fitted on the 2025 regular season through August 28; 2024 and 2026 are scored out of sample.

## Reproducing the article

Every number in the article comes from two scripts. Run them from the repository root with Python 3.12.

```bash
pip install -r requirements.txt
python experiments/sabr_validation_v2.py        # writes outputs/sabr_v2/
python experiments/sabr_benchmark_fg.py <xlsx>   # FanGraphs comparison (see below)
```

- `outputs/sabr_v2/` has one CSV per table and chart, so the results can be checked without rerunning anything.
- `web/lib/research.ts` holds the figures the article shows, and `experiments/sabr_check_numbers.py` checks each of them against `outputs/sabr_v2/`.
- Tag `sabr-manuscript-v2.6` pins the current version. The first version (December 16, 2026) is tag `sabr-manuscript-v1`, and its text is in `docs/sabr/manuscript_v1/`.
- The FanGraphs comparison needs the 2026 Stuff+ and PitchingBot leaderboards, downloaded by hand. FanGraphs data is not redistributed here; only aggregate results are kept, in `outputs/sabr_v2/benchmark_fg_*`.
- Statcast data is not in the repository. The scripts download it through pybaseball on first use and cache it locally.

## Running the site

```bash
python export_web_data.py        # builds web/public/data from Statcast and models/
cd web && npm install && npm run dev
```

The site is a static Next.js export. A push to `main` runs the `deploy` workflow, which rebuilds what changed and publishes to Vercel.

## Repository layout

```
stuff_pipeline.py        data loading, batted-ball model, target score, pitch features
chin_model.py            CHIN inference and its exact decomposition
build_chin_web_model.py  exports the CHIN checkpoint to models/chin/
stuff_model.py           common interface for the stuff models
export_web_data.py       grades every pitch and writes the site data
experiments/             validation and comparison scripts
outputs/                 results of those scripts (CSV, JSON, figures)
models/                  model files; chin/ is the site default, v4/ is the LightGBM comparison
web/                     the Next.js site
docs/sabr/               first version of the article and the source table for its figures
.github/workflows/       daily update, deploy and maintenance jobs
```

## Automation

| Workflow | When | What it does |
|---|---|---|
| `daily` | every day, 15:00 KST | pulls the last three days of Statcast, grades new pitches, redeploys |
| `deploy` | push to `main` | rebuilds the site; regenerates every season if model or export code changed |
| `shap` | model change, monthly | computes explanation caches for the tree models |
| `pattern` | weekly | updates the pitch-sequencing page |
| `bootstrap` | manual, once | loads a full season of Statcast into the data store |

Statcast is cached as monthly Parquet files in a [Hugging Face dataset](https://huggingface.co/datasets/elcax1/mlb-statcast). The workflows need the `HF_TOKEN`, `VERCEL_TOKEN`, `VERCEL_ORG_ID` and `VERCEL_PROJECT_ID` secrets.
