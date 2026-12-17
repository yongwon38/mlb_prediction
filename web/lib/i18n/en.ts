import type { Dict } from "./ko";
import { r3, r2, sg, p1, p0, ci, s3 } from "../researchFmt";

const n = (x: number) => x.toLocaleString("en-US");
const ord = (i: number) => {
  const s = i % 100 >= 11 && i % 100 <= 13 ? "th" : (["th", "st", "nd", "rd"][i % 10] ?? "th");
  return `${i}${s}`;
};
/** 비율 -> 서수 백분위 : 0.499 -> "50th" */
const pOrd = (v: number) => ord(Math.round(v * 100));
const pN = (v: number) => String(Math.round(v * 100));
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const BASES = ["1st", "2nd", "3rd"];
const EN_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const fmtEnDate = (d: string) => (([y, m, dd]) => `${EN_MONTHS[m - 1]} ${dd}, ${y}`)(d.split("-").map(Number));

export const en: Dict = {
  meta: {
    title: "Stuff Lab · MLB Stuff grades",
  },
  langName: "English",
  langAria: "Language",
  theme: { aria: "Theme", system: "System", light: "Light", dark: "Dark" } as Record<string, string>,
  model: {
    aria: "Stuff model",
    names: { lgbm: "LGBM", hof: "HOF-Net", chin: "CHIN" } as Record<string, string>,
    titles: { lgbm: "LightGBM v4", hof: "HOF-Net-R (neural net)", chin: "CHIN E20-F (default, interpretable neural net)" } as Record<string, string>,
    notice:
      "HOF-Net-R (experimental) grades. Pitch-level accuracy is on par with LightGBM; correlation between Stuff rank and whiff rate is slightly lower. Breakdowns are factor-group Shapley values.",
  },

  nav: { home: "Home", pitcher: "Pitchers", games: "Games", explain: "Why this grade", simulator: "Simulator", similar: "Similar pitches", pattern: "Sequencing", research: "Research" },
  footer: { credit: "Data: Baseball Savant (Statcast) · Player photos and team logos © MLB · Unofficial analysis site" },

  research: {
    eyebrow: "Research",
    title: "Two Ways to Win: What a Single Stuff Grade Hides",
    dek: "Two pitches with the same stuff grade can win in very different ways. An interpretable pitch-level model shows how each one misses bats, how it limits damage on contact, and where our usual definition of stuff falls short.",
    author: "Yongwon Choi",
    published: (d) => `Published ${fmtEnDate(d)}`,
    revised: (d) => `Revised ${fmtEnDate(d)}`,
    launched: (d) => `Stuff Lab live since ${fmtEnDate(d)}`,
    tocTitle: "Contents",
    keyTitle: "Key findings",
    key: (r) => [
      `Our stuff grade is predominantly a whiff grade. Across the ${n(r.groups2026.g300)} pitcher-pitch types with 300+ eligible pitches in 2026, the whiff path of the grade varies about four times as much as the contact path (standard deviation ${r.pathSize.groupSdW.toFixed(1)} vs. ${r.pathSize.groupSdC.toFixed(1)} grade points). What a stuff grade rewards depends on how it was built; Stuff+, fitted to run value, ranks pitch types differently (section 8).`,
      `At the same grade, the mix is associated with whiffs. At a fixed grade and pitch type, a 10-point increase in whiff tilt was associated with a ${p1(r.sameGrade.whiff.coef26[0])}-percentage-point increase in 2026 whiff rate (95% interval ${ci(r.sameGrade.whiff.coef26, p1)}). However, the improvement in out-of-sample predictive accuracy for a model fitted on 2025 was small and statistically inconclusive (R² ${((w) => `${w.dR2[0] >= 0 ? "+" : "−"}${Math.abs(w.dR2[0]).toFixed(4)}, interval ${w.dR2[1].toFixed(4)} to ${w.dR2[2].toFixed(4)}`)(r.sameGrade.whiff)}). The same test did not show this for xwOBA on contact; one season of batted balls cannot tell whether that reflects noise or a limit of the contact path.`,
      `The contact score is stable even when contact results are not. From 2025 to 2026 the contact path repeated at r = ${r2(r.nextSeason.yoy.c)}; xwOBA on contact repeated at r = ${r2(r.nextSeason.yoy.xc)}. The contact path ranked next season's xwOBAcon slightly better than xwOBAcon itself (|ρ| ${r2(-r.nextSeason.contact.pooled.c[0])} vs. ${r2(r.nextSeason.contact.pooled.self[0])}), though within a pitch type the difference cannot be told apart from zero. A stable score is not proof of a stable skill: a model can be consistently wrong.`,
      `Sinkers grade lowest (${r.pitchTypes.find((x) => x.pt === "SI")!.stuff.toFixed(1)} on average), and several things contribute at once. Sinkers miss few bats, and the training target ignores foul balls (${p0(r.swingRV.SI.share.foul)}% of swings against sinkers, though four-seamers draw even more at ${p0(r.swingRV.FF.share.foul)}%). Counting every swing outcome, sinkers saved ${r.pitchTypes.find((x) => x.pt === "SI")!.rvSw.toFixed(2)} runs per 100 swings, more than four-seamers (${r.pitchTypes.find((x) => x.pt === "FF")!.rvSw.toFixed(2)}) or curveballs (${r.pitchTypes.find((x) => x.pt === "CU")!.rvSw.toFixed(2)}). The model also misses its own target, grading sinkers about ${r.pitchTypes.find((x) => x.pt === "SI")!.bias.toFixed(1)} points too low and curveballs ${Math.abs(r.pitchTypes.find((x) => x.pt === "CU")!.bias).toFixed(1)} too high. Run value ranks sinkers differently: Stuff+, which is fitted to it, puts the average sinker at the ${pOrd(r.benchmark.byType.find((x) => x.pt === "SI")!.sp[0])} percentile of all pitches, where CHIN puts it at the ${pOrd(r.benchmark.byType.find((x) => x.pt === "SI")!.chin[0])}. The low grade reflects what the target rewards and a calibration error within CHIN, not an absence of baseball value.`,
      `The grade itself holds up, and it adds something to public grades. In 2026, a season not used to fit the model, CHIN's average grade by pitcher and pitch type ranks whiff rate better (ρ ${r3(r.validity.y2026.chin.whiff)}) than a LightGBM model trained on the same target (${r3(r.validity.y2026.lgbm.whiff)}). Within a pitch type it also ranks whiff rate better than FanGraphs' Stuff+ (${r3(r.benchmark.within.chin[0][0])} vs. ${r3(r.benchmark.within.stuffPlus[0][0])}), and among pitches with similar Stuff+ the half with the larger whiff path missed bats ${(r.benchmark.bins.stuffPlus.whiff[0] * 100).toFixed(1)} percentage points more often. Stuff+, which is fitted to run value, is better on contact quality; on run value the two are not clearly apart (difference ${s3(r.benchmark.deltaWithin.stuffPlus[2][0])}, 95% interval ${ci(r.benchmark.deltaWithin.stuffPlus[2])}). In the forward 2025→2026 test CHIN predicts next season's whiff rate about as well as whiff rate itself (${r3(r.predictive.forward.chin)} vs. ${r3(r.predictive.forward.whiff)}).`,
    ],

    s1Title: "Same grade, two different pitches",
    s1a: (r) => {
      const m = r.cases.meyer, b = r.cases.bassitt;
      return [
        `Max Meyer's sweeper and Chris Bassitt's curveball finished 2026 with nearly the same stuff grade: ${m.stuff.toFixed(1)} and ${b.stuff.toFixed(1)} on the 20–80 scouting scale. They got there in opposite ways. The model credits Meyer's sweeper with ${sg(m.w)} points through the whiff path and ${sg(m.c)} through the contact path. Bassitt's curveball gets ${sg(b.w)} and ${sg(b.c)}.`,
        `The results line up with that split. Meyer's sweeper drew whiffs on ${p1(m.whiff)}% of swings, Bassitt's curveball on ${p1(b.whiff)}%. When hitters made contact, Bassitt's curveball allowed an xwOBA on contact of ${r3(b.xc)} and Meyer's sweeper ${r3(m.xc)}, with Bassitt's barrel rate about half of Meyer's (${p1(b.barrel)}% vs. ${p1(m.barrel)}%). Both samples are small: ${m.bip} and ${b.bip} batted balls.`,
      ];
    },
    pairLegend: ["Whiff path", "Contact path"],
    pairAria: "Whiff path and contact path, in grade points, for Meyer's sweeper and Bassitt's curveball",
    pairSub: (pt, g) => `${pt} · grade ${g.toFixed(1)}`,
    pairCaption: (r) =>
      `2026 regular season. Bars are each path's grade points relative to the baseline grade of ${r.baseGrade.toFixed(1)}. The two pitches' total grades differ by ${(r.cases.meyer.stuff - r.cases.bassitt.stuff).toFixed(1)} points.`,
    caseHead: ["", "Meyer · sweeper", "Bassitt · curveball"],
    caseRows: ["Stuff grade", "Whiff path", "Contact path", "Whiff head π̂", "Contact head μ̂", "Whiff%", "CSW%", "xwOBAcon", "Barrel%", "GB%", "Avg exit velocity (mph)", "Avg launch angle (°)", "Batted balls", "Eligible pitches"],
    caseCaption: (r) =>
      `2026 regular season, eligible pitches. Path values are grade points relative to the baseline grade of ${r.baseGrade.toFixed(1)}. π̂ and μ̂ are the raw outputs of the two heads, averaged over the pitch's eligible pitches. CSW% is called strikes plus whiffs per pitch. Data: Baseball Savant.`,
    s1b: "A curveball and a sweeper are different pitches, so here are pairs within one pitch type: 2026 sweepers with 300+ eligible pitches whose grades differ by less than half a point and whose paths differ the most.",
    sweeperHead: ["Sweeper", "Grade", "Whiff path", "Contact path", "Whiff%", "xwOBAcon", "BIP"],
    sweeperCaption: "In each pair the first row is the whiff-leaning pitch and the second the contact-leaning one. In all four pairs the contact-leaning sweeper allowed the lower xwOBAcon; the whiff-leaning one had the higher whiff rate in two of four. BIP = batted balls with an xwOBA.",
    s1c: (r) => {
      const p = r.sameGrade.pairs;
      return `Four pairs prove little on their own. Across all ${n(p.n)} pairs of 2026 pitcher-pitch types with 100+ eligible pitches, grades within one point and tilts at least 10 points apart, the whiff-leaning pitch had the higher whiff rate ${p0(p.whiff[0])}% of the time (95% interval ${p0(p.whiff[1])}–${p0(p.whiff[2])}%). The contact-leaning pitch had the lower xwOBAcon ${p0(p.xc[0])}% of the time (${p0(p.xc[1])}–${p0(p.xc[2])}%), no better than a coin flip. Section 6 examines this pattern across the full sample; it finds that at a fixed grade the split is associated with whiff rates, but one season of batted balls does not show the same for contact quality.`;
    },

    s2Title: "What a single stuff grade hides",
    s2: [
      "Stuff models grade a pitch from its physical traits: velocity, movement, release, extension and spin. Location, count and the hitter are left out on purpose, so the grade describes the ball rather than how it was used. [Stuff+](https://library.fangraphs.com/pitching/stuff-location-and-pitching-primer/) and [tjStuff+](https://medium.com/@thomasjamesnestico/modelling-tjstuff-v3-0-10b48294c7fb) are well-known public examples, and Stuff Lab uses the same definition.",
      "Splitting a pitch's value by outcome is not new. [PitchingBot](https://library.fangraphs.com/pitching/pitchingbot-pitch-modeling-primer/), developed by Cameron Grove, combines many smaller sub-models that each predict the likelihood of one event, and FanGraphs has used those sub-models to look at [which pitches carry home-run risk](https://blogs.fangraphs.com/the-spiciest-meatballs-of-2024/). What a single headline grade usually does not show is how a specific pitch earned it.",
      "This article uses CHIN, an interpretable neural network. Its contribution is a combination of three things: explicit higher-order interaction terms chosen for pitch physics, two output heads for whiffs and for contact quality, and an additive split of every grade by path (whiff vs. contact), by factor and by factor combination that follows directly from the model's functional form. Post-hoc methods such as SHAP explain a trained model from the outside; for tree models, TreeSHAP even does this exactly. CHIN needs no such step: the split comes from its own equation, so the explanation and the prediction cannot disagree.",
      "Four questions follow. Are the two paths valid inside a pitch type, not just across types? At the same grade, does the mix of paths predict different results? Are sinkers bad pitches, or is our definition of stuff biased toward missing bats? And when the model is wrong, why?",
    ],

    s3Title: "Data and scope",
    s3: (r) => [
      `Pitch-level Statcast data from Baseball Savant (via pybaseball), regular season only. Every count, grade and outcome below uses one set of eligible pitches: the pitches that receive a stuff grade. Pitches far outside the zone ("waste" pitches), hit-by-pitches and pitches with missing tracking data are not graded. That leaves ${n(r.pitches.y2024)} eligible pitches in 2024, ${n(r.pitches.y2025)} in 2025 and ${n(r.pitches.y2026)} in 2026.`,
      "The model was fitted on the 2025 regular season through August 28 and checked on the final month (August 29 onward). Its parameters never saw 2024 or 2026. Most results are by pitcher and pitch type (Statcast's pitch classification), using pitches with 100+ or 300+ eligible pitches in a season. Whiff% is whiffs per swing, xwOBAcon is Statcast's expected wOBA on balls in play, and CSW% is called strikes plus whiffs per pitch.",
      "One disclosure. 2026 was not used to fit CHIN, but it was not untouched either. When we chose the version that now runs on the site, we looked at 2026 results, and another variant scored slightly higher on the 2025→2026 whiff test (.793 vs. .786 on the sample used at the time). We chose this version anyway because its decomposition is exact and it does not depend on a second \"teacher\" model. Treat 2026 as out of sample for the model's parameters, not as a fully blind test of every design choice.",
    ],

    s4Title: "How CHIN splits a grade",
    s4Intro: "The grade comes from four steps.",
    steps: [
      ["Batted-ball value.", "A random forest turns exit velocity, launch angle, spray angle and attack angle into the probabilities of four classes: out, single, double or triple, and home run."],
      ["Target score.", "Those probabilities become an ordinal value, 0 × P(out) + 1 × P(single) + 2 × P(double or triple) + 3 × P(home run). This is not expected bases: doubles and triples share a class, and the scale only orders the outcomes. A fitted Gamma-to-Beta calibration maps the value to a 0–1 score. A whiff scores 0. Foul balls and taken pitches (balls and called strikes) are not part of the training target."],
      ["Stuff model (CHIN).", "Predicts that score from pitch physics only: velocity, movement, release point, extension, spin, arm angle, vertical approach angle adjusted for plate-crossing height, and differences from the pitcher's primary fastball. Left-handers' horizontal values are mirrored."],
      ["20–80 scale.", "Lower predicted values are better. Predictions are converted to normal quantiles of the 2025 training distribution and reported as 50 + 10z, so 50 is the median pitch in the training data and 10 points is one standard deviation on that scale."],
    ],
    chinTitle: "How CHIN is built",
    chin: [
      "CHIN (Contextual Higher-order Interaction Network) works like a scoring sheet. Each factor group, such as velocity or vertical movement, has its own learned curve, and a short list of two- and three-factor combinations has curves of their own. That lets the model learn, for example, that the same velocity is worth more when it comes with a particular kind of movement.",
      "The model has two heads, each a sum of these curves. The whiff head estimates the probability of a swing-and-miss among pitches that result in either a whiff or an eligible batted ball. Foul balls and takes are excluded from the training target. The contact head estimates the expected batted-ball value score when the ball is put in play. The prediction combines them:",
    ],
    formulaLines: [
      "E[score | X] = (1 − π(X)) · μ(X)",
      "whiff path D_W = k · ½(μ + μᵣ) · (π − πᵣ)",
      "contact path D_C = −k · (1 − ½(π + πᵣ)) · (μ − μᵣ)",
      "stuff grade − baseline grade = D_W + D_C",
    ],
    formulaNote: (r) =>
      `π = whiff head, μ = contact head, r = a reference pitch. The split is averaged over 64 reference pitches and over the ensemble members, and k is the pitch's own ratio of grade change to prediction change. The two terms add up exactly to the change in prediction relative to each reference pitch; on the grade scale the largest remaining error in 2026 is ${r.check.pathSum.toFixed(4)} points (only pitches right at the baseline use a derivative instead). The baseline grade of ${r.baseGrade.toFixed(1)} is the grade of the reference pitches' average prediction.`,
    quantHead: ["", "What it is", "Scale", "2026 check"],
    quantRows: (r) => [
      ["π̂ (whiff head)", "Probability of a whiff, given the pitch ends in a whiff or a batted ball", "0–1", `mean ${r3(r.heads.piTarget)}, actual ${r3(r.heads.wOverWB)}`],
      ["μ̂ (contact head)", "Expected batted-ball value score, given a ball in play", "0–1 (lower is better)", `mean ${r3(r.heads.muBip)}, actual ${r3(r.heads.hitBip)}`],
      ["D_W (whiff path)", "Grade points from the change in π̂ relative to the reference pitches", "grade points", `pitch-level SD ${r.pathSize.pitchSdW.toFixed(1)}`],
      ["D_C (contact path)", "Grade points from the change in μ̂, weighted by how often contact happens", "grade points", `pitch-level SD ${r.pathSize.pitchSdC.toFixed(1)}`],
    ],
    quantCaption: (r) =>
      `π̂ and μ̂ are what the model predicts; D_W and D_C are how far those predictions move the grade. D_C contains π̂: the same drop in μ̂ is worth more for a pitch that is rarely missed. The π̂ and μ̂ shown are averages over ensemble members, while the prediction averages their product, so (1 − π̂)μ̂ differs from the prediction by at most ${r.check.product.toFixed(4)} in 2026.`,
    cautionTitle: "How to read the split",
    cautions: [
      "The paths are contributions, not independent abilities. The contact path depends on π̂ as well as μ̂, and the two heads share inputs. Even within a pitch type, pitches with a better contact path also tend to have higher whiff rates (ρ .33).",
      "The split is exact but not unique. It depends on the reference pitches and on the rule that divides the product into two terms (here a symmetric one). Another rule, such as crediting whiffs first, gives different numbers that also add up.",
      "It describes the model, not cause and effect. A large velocity contribution means the model's prediction moves with velocity, not that adding velocity would produce that many more whiffs.",
    ],

    s5Title: "How well does the grade hold up?",
    valIntro:
      "CHIN (the site default) and a LightGBM model both run on Stuff Lab and share the same target, inputs, training window and 20–80 scale, so comparing them isolates the model. Outside models (FanGraphs' Stuff+ and PitchingBot) are compared separately below. The first test is the standard one for stuff models: do pitches with better grades get more whiffs and weaker contact?",
    valHead: ["Model", "ρ with whiff%, 2026", "ρ with xwOBAcon, 2026", "ρ with whiff%, 2024"],
    models: { chin: "CHIN (default)", lgbm: "LightGBM" },
    valCaption: (r) =>
      `Regular seasons not used for fitting: ${n(r.validity.groups.y2026)} pitcher-pitch types with 100+ eligible pitches in 2026 and ${n(r.validity.groups.y2024)} in 2024. Spearman rank correlation of the average grade with whiff% and with xwOBAcon (negative is good). Difference in 2026 whiff% ρ: CHIN − LightGBM = ${s3(r.delta.lgbm[0])} (95% interval ${ci(r.delta.lgbm)}), from 1,000 bootstrap resamples of pitchers. On the 2025 validation month (${n(r.validity.groups.valid25)} groups) the order is the same: ${r3(r.validity.valid25.chin)} vs. ${r3(r.validity.valid25.lgbm)}. On xwOBAcon CHIN is weaker than LightGBM.`,
    benchTitle: "Against public stuff grades",
    benchIntro: (r) =>
      `FanGraphs publishes two stuff grades by pitcher and pitch type: Stuff+, and the stuff grade of PitchingBot. We downloaded both for the 2026 regular season and matched them to our pitcher-pitch types by name (${n(r.benchmark.groups)} pitch types with 100+ eligible pitches, ${p1(r.benchmark.matchShare)}% of them). FanGraphs does not separate sweepers from sliders, so here a pitcher's sliders and sweepers are combined. Both outside models are built to predict run value, not our target, so the question is not which grade is best. It is whether the two paths tell us something a single public grade does not. We compare within pitch type, because Stuff+ sets its scale across pitch types by run value, which makes a pooled correlation with whiff rate unfair to it (pooled whiff ρ: Stuff+ ${r3(r.benchmark.pooledWhiff.stuffPlus)}, CHIN ${r3(r.benchmark.pooledWhiff.chin)}).`,
    benchHead: ["Grade", "ρ with whiff%", "ρ with xwOBAcon", "ρ with run value"],
    benchRows: { stuffPlus: "Stuff+ (FanGraphs)", bot: "PitchingBot Stuff (FanGraphs)", lgbm: "LightGBM (ours)", chin: "CHIN grade", w: "CHIN whiff path", c: "CHIN contact path", pi: "CHIN whiff head π̂", mu: "CHIN contact head μ̂ (higher = more damage)" },
    benchCaption: (r) =>
      `2026 regular season, ${n(r.benchmark.groups)} pitcher-pitch types (${n(r.benchmark.pitchers)} pitchers) with 100+ eligible pitches. Spearman ρ within pitch type (percentile ranks with pitch-type means removed), with 95% intervals from 1,000 bootstrap resamples of pitchers. Run value is per 100 pitches from the pitcher's side (higher is better); for xwOBAcon, negative is good. Stuff+ and PitchingBot: [FanGraphs leaderboards](https://www.fangraphs.com/leaders/major-league), retrieved December 17, 2026.`,
    benchRead: (r) => {
      const b = r.benchmark, d = b.deltaWithin;
      return `Within a pitch type, CHIN ranks whiff rate better than both public grades (difference with Stuff+ ${s3(d.stuffPlus[0][0])}, 95% interval ${ci(d.stuffPlus[0])}; with PitchingBot ${s3(d.bot[0][0])}, ${ci(d.bot[0])}). Stuff+ ranks xwOBAcon better than CHIN (${r2(b.within.stuffPlus[1][0])} vs. ${r2(b.within.chin[1][0])}; gap ${r3(d.stuffPlus[1][0])}, 95% interval ${ci(d.stuffPlus[1])}); on run value the two are not clearly apart (${r2(b.within.stuffPlus[2][0])} vs. ${r2(b.within.chin[2][0])}; difference ${s3(d.stuffPlus[2][0])}, ${ci(d.stuffPlus[2])}). Contact quality is hard for any grade to rank: xwOBAcon repeats at only r = ${r2(r.nextSeason.yoy.xc)} from one season to the next, and even Stuff+ reaches only ${r2(b.within.stuffPlus[1][0])} within a pitch type. Two differences may help explain the gap. One is what each grade was built to reward: our target leaves out foul balls, ${p0(r.swingRV.SI.share.foul)}% of swings against sinkers, while Stuff+ is fitted to run value, which counts them. The other may be error in CHIN's contact head itself; section 8 shows the model misses its own target for some pitch types. The whiff path also adds information to a public grade. Holding Stuff+ fixed within a pitch type, the whiff path still correlates with whiff rate at ${r2(b.partial.stuffPlus.wWhiff[0])} (${ci(b.partial.stuffPlus.wWhiff, r2)}); among pitches of the same type in the same fifth of Stuff+, the half with the larger whiff path missed bats ${(b.bins.stuffPlus.whiff[0] * 100).toFixed(1)} percentage points more often (${ci(b.bins.stuffPlus.whiff, (v) => (v * 100).toFixed(1))}). The contact path adds little to Stuff+ for xwOBAcon (partial ρ ${r2(b.partial.stuffPlus.cXc[0])}, ${ci(b.partial.stuffPlus.cXc, r2)}) and a little to PitchingBot (${r2(b.partial.bot.cXc[0])}, ${ci(b.partial.bot.cXc, r2)}). The raw heads in the last two rows agree with the paths: π̂ ranks whiff rate as well as the whiff path does (${r2(b.within.pi[0][0])}), and μ̂, which is on the batter's scale, tracks xwOBAcon (${r2(b.within.mu[1][0])}) about as weakly as the contact path. All of these are same-season associations in 2026; they do not show that CHIN predicts next season better than the public grades.`;
    },
    fgSlider: "Slider/sweeper",
    benchPairsTitle: "Same Stuff+, different paths",
    benchPairs1: (r) => {
      const p = r.benchmark.pairs;
      return `What does the split look like for pitches a public grade cannot tell apart? We paired 2026 pitches of the same type, each with 300+ eligible pitches, whose Stuff+ differs by at most 1 and whose CHIN grade differs by at most 3 points: ${n(p.n)} pairs among ${n(p.pitches)} pitches. In each pair, the pitch with the larger tilt (whiff path − contact path) is the whiff-leaning one. The table shows the pair with the largest gap in tilt for each pitch type, for the three types where that gap is largest.`;
    },
    benchPairsHead: ["Pitch", "Leans", "Stuff+", "Grade", "Whiff path", "Contact path", "Whiff%", "xwOBAcon (BIP)"],
    benchLean: ["Whiff", "Contact"],
    benchPairsCaption: (r) =>
      `2026. Stuff+ from FanGraphs (100 = average), retrieved December 17, 2026; FanGraphs does not separate sliders from sweepers. Pairs: same pitch type, 300+ eligible pitches each, Stuff+ within 1 and CHIN grade within 3 points (${n(r.benchmark.pairs.n)} pairs in all). Shown: the pair with the largest gap in tilt for each pitch type, for the three types with the largest gaps. BIP = batted balls with an xwOBA.`,
    benchPairs2: (r) => {
      const p = r.benchmark.pairs, dw = p.rows.map((x) => (x.w.whiff - x.c.whiff) * 100), ex = p.rows.find((x) => x.c.xc >= x.w.xc)!;
      return `In all three pairs the whiff-leaning pitch missed more bats, by ${Math.min(...dw).toFixed(1)} to ${Math.max(...dw).toFixed(1)} percentage points. In two of the three the contact-leaning pitch allowed weaker contact; the exception is ${ex.c.name}'s curveball, which allowed ${r3(ex.c.xc)} against ${r3(ex.w.xc)} for ${ex.w.name}'s. Across all ${n(p.n)} pairs the pattern is weaker: the whiff-leaning pitch had the higher whiff rate ${p0(p.whiff)}% of the time, and the contact-leaning pitch had the lower xwOBAcon ${p0(p.xc)}% of the time, a coin flip. Among the ${p.big.n} pairs whose tilt differs by 10 points or more, the counts are ${p.big.whiff} and ${p.big.xc} of ${p.big.n}. The pairs illustrate the binned comparison above; they are not separate evidence. Even among pitches a public grade rates the same, the whiff side of the split shows up in results. The contact side needs more than one season of batted balls.`;
    },
    benchCase: (r) => {
      const c = r.benchmark.cases;
      return `The two public grades also disagree about the pair that opened this article. Stuff+ puts Bassitt's curveball (${c.bassitt.sp}) at the ${pOrd(c.bassitt.spPct)} percentile of 2026 curveballs and Meyer's slider (${c.meyer.sp}) at the ${pOrd(c.meyer.spPct)} of sliders. PitchingBot reverses the order: ${pOrd(c.meyer.botPct)} for Meyer, ${pOrd(c.bassitt.botPct)} for Bassitt. CHIN puts both near the top of their type (${pOrd(c.meyer.chinPct)} and ${pOrd(c.bassitt.chinPct)}). As in the rest of this comparison, Meyer's slider and sweeper are combined, as FanGraphs does. A single number has to decide how much a missed bat is worth against weak contact, and the two public grades decide differently. The two paths show which way each pitch wins.`;
    },
    stabIntro:
      "A useful grade should be stable and should say something about next season. For pitcher-pitch types with 100+ eligible pitches in both seasons, we compare each pitch's grade with the same pitch's whiff rate a year later. The 2025→2026 test is the forward one: 2025 grades predict a season the model was not fitted on. The 2024→2025 test is retrospective, because the 2025 outcomes are the ones the model was trained on.",
    stabHead: ["", "Grade r, 25→26 (forward)", "Next whiff% ρ, 25→26 (forward)", "Grade r, 24→25 (retro.)", "Next whiff% ρ, 24→25 (retro.)"],
    whiffItself: "Whiff% itself",
    stabCaption: (r) =>
      `${n(r.stability.forward.groups)} (forward) and ${n(r.stability.retro.groups)} (retrospective) pitcher-pitch types. "Grade r" is the Pearson correlation of a pitch's average grade (or whiff%) in consecutive seasons; "next whiff%" is the Spearman correlation with the following season's whiff%. In the forward test the grade predicts next season's whiff rate about as well as whiff rate itself (${r3(r.predictive.forward.chin)} vs. ${r3(r.predictive.forward.whiff)}).`,
    stabilizeTitle: "How fast a grade stabilizes",
    stabilize1: (r) =>
      `A reliability model fitted to the split-half correlations suggests that stuff grades may stabilize considerably faster than observed whiff rates. Splitting each 2026 pitch's appearances into alternating halves (${n(r.splitHalf.groups)} pitcher-pitch types, pitch-type averages removed), the halves agree at r = ${r2(r.splitHalf.stuffR)} for the grade and ${r2(r.splitHalf.whiffR)} for whiff rate. Under r(n) = n/(n + K), that implies a reliability of 0.5 after about ${Math.round(r.splitHalf.stuffK)} pitches for the grade and about ${Math.round(r.splitHalf.whiffK)} swings for whiff rate.`,
    stabilize2:
      "That is an extrapolation, so we also measured it directly. For each pitch we drew two non-overlapping random samples of n pitches (or n swings), computed the correlation across pitches, and repeated this 200 times.",
    curveSeries: ["Stuff grade (n pitches)", "Whiff% (n swings)"],
    curveLabels: {
      x: "Sample size n (log scale)",
      y: "Correlation between two samples",
      ref: "Reliability 0.5",
      aria: "Correlation between two random samples by sample size, for the stuff grade and for whiff rate",
      hover: (nn, vals) => `n = ${nn}: stuff grade ${vals[0]}, whiff% ${vals[1]}`,
      hint: "Hover or tap the chart to read the values.",
      table: "Show as a table (with reliability-model values)",
      cols: ["n", "Stuff grade r (95% range)", "Stuff model", "Whiff% r (95% range)", "Whiff% model"],
    },
    curveCaption: (r) =>
      `2026, pitcher-pitch types large enough for two samples of 100 (stuff grade: ${n(r.curve.stuff.groups)} with 200+ eligible pitches; whiff%: ${n(r.curve.whiff.groups)} with 200+ swings). Pitch-type averages removed. Bands show the 2.5–97.5% range across 200 repetitions.`,
    stabilize3: (r) =>
      `The direct curve agrees on the order and is, if anything, faster for the grade. Two samples of only 5 pitches already correlate at ${r2(r.curve.stuff.r[0])}, while whiff rates from 5 swings correlate at ${r2(r.curve.whiff.r[0])} and pass 0.5 only between 50 and 100 swings. Random samples mix pitches from the whole season, while the split-half used whole appearances, so the two measures are not identical. The two curves also use different sets of pitches (${n(r.curve.stuff.groups)} for the grade, ${n(r.curve.whiff.groups)} for whiff rate), so part of the gap may reflect which pitches qualify. Keep in mind what this measures. The grade is a function of pitch physics, which are themselves stable, so a stable grade can still be stably wrong. It is a reason to trust a grade's consistency early, not its accuracy.`,
    headsTitle: "The raw heads",
    heads: (r) =>
      `Each head was checked against its own target. Among 2026 pitches that ended in a whiff or a batted ball, the average π̂ is ${r3(r.heads.piTarget)} against an actual whiff share of ${r3(r.heads.wOverWB)}, and across deciles of π̂ the two stay within ${r3(r.heads.deciles.maxGap)} (lowest decile ${r3(r.heads.deciles.lo[0])} vs. ${r3(r.heads.deciles.lo[1])}, highest ${r3(r.heads.deciles.hi[0])} vs. ${r3(r.heads.deciles.hi[1])}). π̂ is not whiffs per swing: on all swings the actual whiff rate is ${r3(r.heads.wOverSwing)}, because fouls count as swings but are not training targets. Even so, across the ${n(r.groups2026.g300)} pitches with 300+ eligible pitches π̂ ranks ordinary whiff% well (ρ = ${r2(r.heads.rhoPiWhiff)}). The contact head's average μ̂ on balls in play is ${r3(r.heads.muBip)}, against a realized score of ${r3(r.heads.hitBip)}.`,
    pvTitle: "Are the paths valid within a pitch type?",
    pvIntro: (r) => {
      const w = r.pathValidity.rows.find((x) => x.key === "wWhiff")!, c = r.pathValidity.rows.find((x) => x.key === "cXc")!;
      return `Pooled across pitch types, the whiff path tracks whiff rate (ρ ${r2(w.pooled[0])}) and the contact path tracks xwOBAcon (ρ ${r2(c.pooled[0])}). But pooling mixes in differences between pitch types: sliders get more whiffs than sinkers, and a model only needs to know the pitch type to get part of that right. The table also shows the correlations after removing each pitch type's average.`;
    },
    pvHead: ["Pair", "Pooled ρ", "Within pitch type ρ"],
    pvLabels: {
      wWhiff: "Whiff path ~ whiff%",
      piWhiff: "Whiff head π̂ ~ whiff%",
      cXc: "Contact path ~ xwOBAcon",
      muXc: "Contact head μ̂ ~ xwOBAcon",
      cBarrel: "Contact path ~ barrel%",
      cGb: "Contact path ~ GB%",
      cWhiff: "Contact path ~ whiff%",
    },
    pvCaption: (r) =>
      `2026, ${n(r.pathValidity.groups)} pitcher-pitch types with 300+ eligible pitches. Spearman ρ with 95% intervals from 1,000 bootstrap resamples of pitchers. For the contact path, a negative ρ with xwOBAcon or barrel% is good.`,
    pvRead: (r) => {
      const row = (k: string) => r.pathValidity.rows.find((x) => x.key === k)!;
      const bt = (p: string) => r.pathValidity.byType.find((x) => x.pt === p)!;
      return `Inside a pitch type both paths keep a clear signal, but a smaller one: ${r2(row("wWhiff").within[0])} for the whiff path and ${r2(row("cXc").within[0])} for the contact path. By pitch type, the contact path does best for sweepers (${r2(bt("ST").rho)}), sinkers (${r2(bt("SI").rho)}), changeups (${r2(bt("CH").rho)}) and sliders (${r2(bt("SL").rho)}), and shows nothing for cutters (${r2(bt("FC").rho)}) or curveballs (${r2(bt("CU").rho)}, only ${bt("CU").groups} pitches). The contact path is not a ground-ball meter: within a pitch type its correlation with GB% is ${r2(row("cGb").within[0])}. It also overlaps with the whiff side (ρ ${r2(row("cWhiff").within[0])} with whiff%), so pitches that keep contact weak tend to miss bats too.`;
    },

    s6Title: "2026 findings",
    sizeTitle: "Our grade is mostly a whiff grade",
    size: (r) =>
      `Plotting every 2026 pitch with 300+ eligible pitches by its two paths shows the shape of the grade. The whiff path has a standard deviation of ${r.pathSize.groupSdW.toFixed(1)} grade points, the contact path ${r.pathSize.groupSdC.toFixed(1)}. Pitches spread far more along the horizontal axis than the vertical one, so most of the difference between a 40 and a 60 is the whiff path. The two paths are positively correlated (r = ${r2(r.pathSize.groupCorr)}), not opposites.`,
    scatter: {
      x: "Whiff path (grade points)",
      y: "Contact path (grade points)",
      iso: (g) => `grade ${g}`,
      aria: "Scatter plot of whiff path against contact path for 2026 pitcher-pitch types with 300+ pitches",
      hover: (p, pt) =>
        `${p.name} · ${pt}: grade ${p.stuff.toFixed(1)}, whiff path ${sg(p.whiff_path)}, contact path ${sg(p.contact_path)}, whiff% ${p1(p["whiff%"])}%, xwOBAcon ${p.xc === null ? "-" : r3(p.xc)}`,
      hint: "Hover or tap a point to see the pitch.",
      table: "Show every pitch as a table",
      cols: ["Pitch", "Grade", "Whiff path", "Contact path", "Whiff%", "xwOBAcon"],
    },
    scatterCaption: (r) =>
      `2026 regular season, ${n(r.groups2026.g300)} pitcher-pitch types with 300+ eligible pitches. Dashed lines connect pitches with the same total grade (grade = ${r.baseGrade.toFixed(1)} + whiff path + contact path). Blue points are the pitches discussed in this article.`,
    stableTitle: "The contact score is stable; contact results are not",
    stable1: (r) =>
      `The contact path is small, but it does not move at random from year to year. From 2025 to 2026 the same pitch's contact path correlated at r = ${r2(r.nextSeason.yoy.c)}, close to the whiff path (${r2(r.nextSeason.yoy.w)}). Its xwOBAcon correlated at only ${r2(r.nextSeason.yoy.xc)}. Contact results fluctuate a lot from year to year, while the model's physics-based contact score stays relatively stable. A stable score is not the same as a stable skill, though: the model could be consistently wrong, and the next-season test below is the check on that.`,
    stableHead: ["2025 → 2026", "Pooled ρ", "Within pitch type ρ"],
    stableRows: ["Whiff path → whiff%", "Stuff grade → whiff%", "Whiff% → whiff%", "Contact path → xwOBAcon", "Stuff grade → xwOBAcon", "xwOBAcon → xwOBAcon"],
    stableCaption: (r) =>
      `${n(r.nextSeason.groups)} pitcher-pitch types with 100+ eligible pitches in both seasons. Spearman ρ with 95% intervals from 1,000 pitcher bootstraps. Year-over-year r: whiff path ${r3(r.nextSeason.yoy.w)}, contact path ${r3(r.nextSeason.yoy.c)}, grade ${r3(r.nextSeason.yoy.stuff)}, whiff% ${r3(r.nextSeason.yoy.whiff)}, xwOBAcon ${r3(r.nextSeason.yoy.xc)}.`,
    stable2: (r) => {
      const c = r.nextSeason.contact, w = r.nextSeason.whiff;
      return `For contact, the model's contact path ranks next season's xwOBAcon a little better than last season's xwOBAcon does (|ρ| ${r3(-c.pooled.c[0])} vs. ${r3(c.pooled.self[0])}; difference ${s3(c.pooled.delta[0])}, 95% interval ${ci(c.pooled.delta)}). Within a pitch type both are weak (${r3(c.within.c[0])} vs. ${r3(c.within.self[0])}) and the difference cannot be told apart from zero (${s3(c.within.delta[0])}, ${ci(c.within.delta)}). For whiffs the order reverses within a pitch type: last season's whiff rate beats the whiff path (${r3(w.within.self[0])} vs. ${r3(w.within.w[0])}; difference ${s3(w.within.delta[0])}, ${ci(w.within.delta)}). The model does not beat a full season of observed whiff rate; its advantage is that it gets close in a handful of pitches.`;
    },
    compTitle: "Does the mix matter at the same grade?",
    comp1: (r) =>
      `Here is the test the Meyer–Bassitt pair suggests. Define a pitch's tilt as R = whiff path − contact path. We fit two models on 2025 (${n(r.sameGrade.whiff.nTrain)} pitcher-pitch types with 100+ eligible pitches): one predicts an outcome from grade and pitch type, the other adds the tilt. Then we test both on 2026 (${n(r.sameGrade.whiff.nTest)}).`,
    comp2: (r) => {
      const w = r.sameGrade.whiff, x = r.sameGrade.xc;
      return `For whiff rate the tilt is associated with results at a fixed grade. Every 10 points of tilt toward the whiff path came with ${sg(w.coef26[0] * 100)} percentage points of whiff rate in 2026 (95% interval ${ci(w.coef26, (v) => (v * 100).toFixed(1))}; ${sg(w.coef25 * 100)} in the 2025 fit). As added predictive accuracy it is small and statistically inconclusive: for a model fitted on 2025, out-of-sample R² rises only from ${w.r2m0.toFixed(4)} to ${w.r2m1.toFixed(4)} (${w.dR2[0] >= 0 ? "+" : "−"}${Math.abs(w.dR2[0]).toFixed(4)}, interval ${w.dR2[1].toFixed(4)} to ${w.dR2[2].toFixed(4)}). For xwOBAcon the 2025 coefficient (${s3(x.coef25)} per 10 points) did not carry over (2026: ${s3(x.coef26[0])}, ${ci(x.coef26)}), and adding the tilt made the out-of-sample fit worse (R² ${x.dR2[0].toFixed(3)}).`;
    },
    comp3: "The same thing shows up without a regression. Within each pitch type and grade level (pitch type plus a quadratic in grade), we split 2026 pitches into thirds by tilt and compared each third's results with what its grade predicts.",
    tercileLabels: ["Contact-leaning third", "Middle third", "Whiff-leaning third"],
    tercilePanels: ["Whiff% vs. expected (pct. points)", "xwOBAcon vs. expected"],
    tercileAria: "Difference from expected whiff% and xwOBAcon by tilt third, at the same grade",
    tercileCaption: (r) =>
      `2026, ${n(r.sameGrade.whiff.nTest)} pitcher-pitch types with 100+ eligible pitches (${r.sameGrade.terciles.groups.join(", ")} per third). Points are average differences from the grade-and-pitch-type expectation; lines are 95% intervals from 1,000 pitcher bootstraps. Average grade differs little across thirds (${r.sameGrade.terciles.stuff.map((v) => sg(v, 2)).join(", ")} points).`,
    comp4: (r) => {
      const t = r.sameGrade.terciles;
      return `Whiff-leaning pitches beat their expected whiff rate by ${(t.whiff[2][0] * 100).toFixed(1)} percentage points and contact-leaning ones fell ${(Math.abs(t.whiff[0][0]) * 100).toFixed(1)} points short. On xwOBAcon the thirds are within ${r3(Math.max(...t.xc.map((x) => x[0])) - Math.min(...t.xc.map((x) => x[0])))} of each other and every interval crosses zero. Ground-ball rate does not separate either: the thirds are within ${((Math.max(...t.gb.map((x) => x[0])) - Math.min(...t.gb.map((x) => x[0]))) * 100).toFixed(1)} percentage points of each other${t.gb.every((x) => x[1] < 0 && x[2] > 0) ? ", and every interval crosses zero" : ""}. At the same grade the split tells you something about whiffs; for contact quality, one season of batted balls cannot settle it.`;
    },
    leadersTitle: "Leaders by path",
    whiffLeaders: "Best whiff path, 2026",
    contactLeaders: "Best contact path, 2026",
    leadersSub: "Pitcher-pitch types with 300+ eligible pitches. Paths are grade points relative to the baseline grade of 49.4. BIP = batted balls with an xwOBA.",
    leaderCols: ["Pitch", "Grade", "Whiff path", "Contact path", "Whiff%", "xwOBAcon", "BIP"],
    leadersNote:
      "Read the xwOBAcon column with care. With about 60 batted balls, a pitch's xwOBAcon has a 95% interval of roughly ±.07 to ±.09, which is how Liberatore's curveball (35 batted balls, .450) can sit on the contact list. Section 9 looks at these cases.",
    findRead:
      "The whiff list is mostly sliders, sweepers and curveballs. The contact list mixes pitch types and includes pitches with ordinary whiff rates, such as Taylor Rogers's sweeper (20.2%) and Michael Wacha's changeup (25.2%).",

    s7Title: "Why: the physics behind each case",
    s7a: "Because each grade splits by factor as well as by path, the Meyer–Bassitt contrast can be traced to specific traits. The table gives each factor group's contribution to each path; a group's number includes its share of the combination terms it belongs to.",
    factorHead: ["Factor group", "Meyer: whiff", "Meyer: contact", "Bassitt: whiff", "Bassitt: contact"],
    totalLabel: "Total",
    factorCaption: "2026, grade points. Totals match the paths in section 1, up to rounding.",
    physHead: ["", "Meyer sweeper", "Bassitt curveball"],
    physRows: ["Velocity (mph)", "Induced vertical break (in.)", "Horizontal break, glove side (in.)", "Approach angle, height-adjusted (°)", "Spin (rpm)", "Arm angle (°)", "Extension (ft)", "Velocity vs. primary fastball (mph)", "Vertical break vs. fastball (in.)", "Horizontal break vs. fastball (in.)"],
    physCaption: "2026 averages over eligible pitches. Horizontal values are mirrored for left-handers.",
    s7b: (r) => {
      const fm = r.cases.factors.meyer, fb = r.cases.factors.bassitt, pm = r.cases.physics.meyer, pb = r.cases.physics.bassitt;
      return `Meyer's whiff path rests on spin (${sg(fm[6][0])}) and vertical movement (${sg(fm[1][0])}): an ${pm.velo.toFixed(0)} mph sweeper at ${n(pm.spin)} rpm that drops ${Math.abs(pm.divb).toFixed(1)} inches more than his fastball. Bassitt's grade rests on velocity, which here includes the gap from his fastball. A ${pb.velo.toFixed(0)} mph curveball, ${Math.abs(pb.dv).toFixed(0)} mph slower than his fastball, adds ${sg(fb[0][0])} points through the whiff path and ${sg(fb[0][1])} through the contact path. That one group supplies more than half of Bassitt's contact path: the model treats a slow, big-breaking curve as hard to square up, not just hard to hit.`;
    },
    s7c: (r) => {
      const tm = r.cases.topSets.meyer[0], tb = r.cases.topSets.bassitt;
      return `Combination terms can be large and of either sign. Velocity × vertical movement adds ${sg(tm.pts)} points to Meyer's sweeper and subtracts ${Math.abs(tb[0].pts).toFixed(1)} from Bassitt's curveball (velocity × horizontal movement adds another ${sg(tb[1].pts)}), offset by large single-factor terms. Across all 2026 pitches, velocity × vertical movement is also the combination with the largest average effect.`;
    },
    interTitle: "Which combinations matter",
    interHead: ["Factor combination", "Avg |effect| (grade pts)"],
    interCaption: "2026 regular season, eligible pitches. A group listed on its own is the interaction inside that group (for example, velocity with the velocity gap from the primary fastball).",
    within: (g) => `Within ${g.toLowerCase()}`,

    s8Title: "The sinker question",
    s8Quote: "Are sinkers bad pitches, or is our definition of stuff biased toward missing bats?",
    s8a: (r) => {
      const si = r.pitchTypes.find((x) => x.pt === "SI")!;
      return `Sinkers average ${si.stuff.toFixed(1)} under CHIN, the lowest of any pitch type (LightGBM: ${si.lgbm.toFixed(1)}). Almost all of the gap is the whiff path (${sg(si.w)} points); the contact path gives nothing back (${sg(si.c)}). The table puts each pitch type's grade next to what it actually did.`;
    },
    ptHead: ["Pitch type", "Grade", "Whiff path", "Contact path", "Whiff%", "Foul/swing", "xwOBAcon", "GB%", "Runs saved/100 swings", "Bias vs. own target"],
    ptCaption:
      "2026, eligible pitches, pitch types with 5,000+ pitches. Runs saved/100 swings is Statcast run value from the pitcher's side per 100 swings, counting whiffs, fouls and balls in play. Bias vs. own target is how many grade points the type's average grade would move if its predictions matched its realized training target (whiff = 0, ball in play = batted-ball value score); positive means the model grades the type too low.",
    s8b: (r) => {
      const s = r.swingRV, pt = (p: string) => r.pitchTypes.find((x) => x.pt === p)!;
      return `One part is the definition. The training target counts a whiff as 0 and ignores foul balls. Against sinkers, ${p0(s.SI.share.foul)}% of swings end in a foul and only ${p0(s.SI.share.whiff)}% in a whiff. Counting every swing outcome, sinkers saved ${pt("SI").rvSw.toFixed(2)} runs per 100 swings, more than four-seamers (${pt("FF").rvSw.toFixed(2)}) or curveballs (${pt("CU").rvSw.toFixed(2)}): ${s.SI.whiff.toFixed(2)} from whiffs, ${s.SI.foul.toFixed(2)} from fouls and ${sg(s.SI.bip, 2)} on balls in play, the smallest loss on contact of the three (four-seamers ${sg(s.FF.bip, 2)}, curveballs ${sg(s.CU.bip, 2)}). Fouls alone do not explain the gap, though: four-seamers end even more swings in a foul (${p0(s.FF.share.foul)}%). What sets sinkers apart is the combination of few whiffs and a small loss on contact, and a target built around missing bats has no place to record the value of fouls. Run values depend on count and usage as well as on the pitch, so this is a description, not a grade.`;
    },
    s8out: (r) => {
      const bt = r.benchmark.byType, f = (p: string) => bt.find((x) => x.pt === p)!, si = f("SI"), cu = f("CU"), kc = f("KC");
      return `A grade fitted to run value sees sinkers differently. Ranking all ${n(r.benchmark.groups)} matched 2026 pitcher-pitch types together, the average sinker sits at the ${pOrd(si.chin[0])} percentile of CHIN grades (95% interval ${ci(si.chin, pN)}) and the ${pOrd(si.whiff[0])} of whiff rate, but at the ${pOrd(si.sp[0])} of Stuff+ (${ci(si.sp, pN)}), the ${pOrd(si.xc[0])} of xwOBAcon and the ${pOrd(si.rv[0])} of run value per 100 pitches (${ci(si.rv, pN)}). Stuff+, which is fitted to run value, puts the average sinker in the middle of all pitches, and so do the sinkers' own results. CHIN puts it near the bottom because its target is mostly about missing bats; LightGBM, trained on the same target, does the same (${pOrd(si.lgbm[0])}). The gap runs the other way for curveballs and knuckle-curves: CHIN puts them at the ${pOrd(cu.chin[0])} and ${pOrd(kc.chin[0])} percentiles, their run values at the ${pOrd(cu.rv[0])} and ${pOrd(kc.rv[0])}.`;
    },
    byTypeHead: ["Pitch type", "CHIN", "LightGBM", "Stuff+", "Whiff%", "xwOBAcon", "Run value/100"],
    byTypeCaption: (r) => {
      const b = r.benchmark.byType.map((x) => x.bot[0]);
      return `2026, ${n(r.benchmark.groups)} pitcher-pitch types with 100+ eligible pitches matched to FanGraphs. Each column ranks all of them together as percentiles (higher is better; lower xwOBAcon ranks higher), and each cell is the pitch type's average, so 50 is the middle of all pitches. Sliders include sweepers. Run value is per 100 eligible pitches from the pitcher's side. PitchingBot is left out: its grades average close to the middle for every pitch type (${pN(Math.min(...b))} to ${pN(Math.max(...b))}), so they say nothing about standing across types.`;
    },
    s8c: (r) => {
      const tc = r.targetCheck.SI, pt = (p: string) => r.pitchTypes.find((x) => x.pt === p)!;
      return `Another part is the model. Even against its own target, CHIN predicts sinkers to be worse than they were (average predicted score ${r3(tc.pred)} vs. realized ${r3(tc.real)} on target pitches). On the grade scale that is about ${pt("SI").bias.toFixed(1)} points too low. Curveballs go the other way (${Math.abs(pt("CU").bias).toFixed(1)} points too high) and knuckle-curves further still (${Math.abs(pt("KC").bias).toFixed(1)}). Splitters (${sg(pt("FS").bias)}), changeups (${sg(pt("CH").bias)}) and cutters (${sg(pt("FC").bias)}) are also graded low against their own target; four-seamers and sliders are within half a point.`;
    },
    s8d: (r) => {
      const w = r.sinkerWithin;
      return `Inside the sinker group the contact path does its job. Across ${w.groups} sinkers with 300+ eligible pitches, the contact path correlates with xwOBAcon at ${r2(w.cXc[0])} (95% interval ${ci(w.cXc, r2)}), one of the strongest results by pitch type, and with GB% at ${r2(w.cGb[0])} (${ci(w.cGb, r2)}). The contact path helps separate sinkers by contact quality, even though their overall grades tend to be low.`;
    },
    sinkerHead: ["Sinker", "Grade", "Grade pct. among sinkers", "Contact path", "μ̂ pct. among sinkers", "Whiff%", "xwOBAcon", "GB%", "BIP"],
    sinkerCaption: (r) =>
      `2026 sinkers with 300+ eligible pitches and 100+ batted balls, sorted by xwOBAcon. Percentiles rank each pitch among the ${r.sinkerWithin.groups} sinkers with 300+ pitches (higher is better). All grade below 50.`,
    s8e: "So, are sinkers bad pitches? Not by run value: Stuff+, which is fitted to it, and the sinkers' own results both put the average sinker in the middle of all pitches. The sinker's low grade reflects both the target's emphasis on missing bats and a systematic calibration error within CHIN, rather than an absence of baseball value. We have not retrained the model with fouls in the target, so how much the sinker grade would rise is unknown. The fair reading of a sinker's grade is \"how well this pitch misses bats and limits damage compared with all pitches\", not \"how valuable this pitch is.\" A target that credits fouls and weak contact by run value, or a scale within pitch type, could address this. In the current grade, the part that already ranks sinkers well is the contact path.",

    s9Title: "When the model is wrong",
    s9a: (r) => {
      const lb = r.counter.rows[0], bb = r.counter.rows[1];
      return `Some pitches on the contact leaderboard allowed hard contact anyway. Matthew Liberatore's curveball has the fourth-best contact path in 2026 (${sg(lb.c)}) and allowed a ${r3(lb.xc)} xwOBAcon. Tanner Bibee's sinker (${sg(bb.c)}) allowed ${r3(bb.xc)}. We tested four explanations.`;
    },
    ceHead: ["Pitch", "Contact path", "BIP", "xwOBAcon (95% CI)", "Expected", "z", "2025 xwOBAcon (BIP)"],
    ceCaption: (r) =>
      `2026. "Expected" is the xwOBAcon predicted from the contact head's average on balls in play, fitted within pitch type (${n(r.counter.groups)} pitcher-pitch types with 300+ eligible pitches and 50+ batted balls, weighted by batted balls). z = (actual − expected) / standard error; intervals are ±1.96 standard errors. Liberatore (35 batted balls) is scored with the same fit.`,
    ceItems: (r) => {
      const c = r.counter, lb = c.rows[0], bb = c.rows[1], cs = r.benchmark.cases;
      return [
        ["Noise.", `Under simple assumptions (independent batted balls, and expected values fitted on the same 2026 data and treated as known), sampling error accounts for roughly ${p0(c.noiseShare)}% of the variance of actual minus expected xwOBAcon across the ${n(c.groups)} pitches, and only ${p1(c.shareZ)}% miss by more than 1.96 standard errors (5% would by chance). Treat the ${p0(c.noiseShare)}% as a rough guide, not an identified share: it ignores the dependence of batted balls within games and batters and the uncertainty in the expected values. Liberatore's curveball is consistent with sampling variability: ${lb.bip} batted balls, an interval from ${r3(lb.lo)} to ${r3(lb.hi)}, z = ${lb.z.toFixed(1)}, and ${r3(lb.xc25)} in 2025. The public grades liked it too: Stuff+ ${cs.liberatore.sp} (${pOrd(cs.liberatore.spPct)} percentile of curveballs) and PitchingBot ${cs.liberatore.bot} (${pOrd(cs.liberatore.botPct)}). All three grades read its physics as good; ${lb.bip} batted balls are too few to say otherwise.`],
        ["Location.", `The model ignores location by design. Regressing the misses on each pitch's share in the heart of the zone, its zone rate and its average height and horizontal location explains ${p1(c.locationR2)}% of their variance. Aggregate location measures explain little of the misses, although pitch-level and nonlinear location effects, and interactions with the batter, cannot be ruled out.`],
        ["Target mismatch.", `The training target (batted-ball value) and xwOBAcon agree closely: within a pitch type, a pitch's realized batted-ball value and its xwOBAcon correlate at ${r2(c.rhoHitXc)}. Nor is it the coupling of the two paths: within a pitch type the contact path and the contact head rank pitches almost identically (ρ = −.99).`],
        ["A real miss.", `Bibee's sinker is the one case that looks real: ${bb.bip} batted balls, an expected ${r3(bb.exp)} against an actual ${r3(bb.xc)} (z = ${bb.z.toFixed(1)}), with an average exit velocity of ${c.bibee.ev.toFixed(1)} mph at a ${c.bibee.la.toFixed(1)}° launch angle. In 2025 the same pitch allowed ${r3(bb.xc25)} on ${bb.bip25} batted balls, close to what the model expects. 2026 may be a change the physics did not capture, or a bad year; one season cannot separate the two. The public grades split on it: Stuff+ puts it at the ${pOrd(cs.bibee.spPct)} percentile of sinkers and PitchingBot at the ${pOrd(cs.bibee.botPct)}, against CHIN's ${pOrd(cs.bibee.chinPct)}.`],
      ];
    },
    s9b: "The pattern: sampling variability appears to account for a substantial share of the observed discrepancies. Aggregate location measures and target mismatch explain relatively little in these tests, although more granular location effects and model misspecification cannot be ruled out.",

    conclTitle: "Conclusion: What are we actually grading?",
    concl: (r) => {
      const si = r.benchmark.byType.find((x) => x.pt === "SI")!, wv = r.pathValidity.rows.find((x) => x.key === "wWhiff")!;
      return [
        `Two pitches can earn the same stuff grade for very different reasons. Splitting CHIN's grade into a whiff path and a contact path describes those differences, and the description is firmest for missing bats: within a pitch type the whiff path tracks whiff rate (ρ ${r2(wv.within[0])}), and among pitches with similar Stuff+ the half with the larger whiff path missed bats ${(r.benchmark.bins.stuffPlus.whiff[0] * 100).toFixed(1)} percentage points more often. The evidence for contact suppression is promising but less conclusive. The contact score is stable from season to season (r = ${r2(r.nextSeason.yoy.c)}), but the available data do not establish whether it measures a skill: at a fixed grade it adds no reliable information about xwOBAcon.`,
        `The sinker illustrates a broader point. CHIN puts the average sinker at the ${pOrd(si.chin[0])} percentile of all pitches; Stuff+, fitted to run value, puts it at the ${pOrd(si.sp[0])}. A pitch's grade depends not only on its physics but also on how we define success.`,
        "Perhaps the next question for pitch-quality models is not only which pitch is better, but what makes it better, and whether that is what we meant to measure.",
      ];
    },

    limitTitle: "Limitations",
    limits: (r) => {
      const pt = (p: string) => r.pitchTypes.find((x) => x.pt === p)!, s = r.sensitivity;
      return [
        `Pitch-type bias. Against its own target the model grades sinkers about ${pt("SI").bias.toFixed(1)} points low and curveballs ${Math.abs(pt("CU").bias).toFixed(1)} high (section 8). Stuff+, fitted to run value, shows no such sinker gap. Comparisons within a pitch type are safer than comparisons across types.`,
        `Contact quality is the weak side. CHIN's correlation with xwOBAcon (${r3(r.validity.y2026.chin.xwobacon)}) is weaker than LightGBM's (${r3(r.validity.y2026.lgbm.xwobacon)}), within a pitch type it is weaker than Stuff+'s (${r2(r.benchmark.within.chin[1][0])} vs. ${r2(r.benchmark.within.stuffPlus[1][0])}), and the contact-path signal within a pitch type is small (${r2(r.pathValidity.rows.find((x) => x.key === "cXc")!.within[0])}).`,
        "The outside comparison is limited. The FanGraphs grades were downloaded by hand and matched by name; sliders and sweepers are combined; Stuff+ and PitchingBot are built for run value rather than our target; and we do not know whether their 2026 values were fitted with 2026 outcomes. The raw FanGraphs values are not redistributed in our repository.",
        `2026 measurement changes. In 2026 Statcast measures plate location at the middle of home plate rather than the front, and the top and bottom of the strike zone follow the fixed zone used by the automated ball-strike (ABS) system. The grade does not use location, but the approach-angle adjustment and the waste-pitch filter do. Converting 2026 plate coordinates back to the front of the plate with each pitch's trajectory (mean shift ${s.dz.toFixed(2)} ft) and re-grading moved grades by ${sg(s.meanDelta, 2)} points on average (SD ${s.sdDelta.toFixed(2)}, r = ${r3(s.r)}); curveballs moved ${sg(s.byType.CU)} and knuckle-curves ${sg(s.byType.KC)}. Average grades for pitches with 300+ pitches correlate at ${String(s.rhoGroup300).replace(/^0/, "")} (largest change ${s.maxGroupDelta.toFixed(1)} points), the whiff ρ moves from ${r3(s.rhoWhiff[0])} to ${r3(s.rhoWhiff[1])}, and the xwOBAcon ρ is unchanged. ${n(s.wasteChanged)} pitches changed waste status. The ABS zone boundaries cannot be converted back, so that part is untested.`,
        "Not pitch value. Location, sequencing, deception and count are left out on purpose. A pitch can grade well and still be used badly, and a sinker's job is not fully captured by its grade.",
        "One training season, one seed, one season of results. The model was fitted on 2025 with one random seed, and most findings rest on 2026 alone. 2026 was consulted when choosing among model variants (section 3).",
        "The split is a description. Path contributions depend on the reference pitches and on the symmetric rule that divides the product; they are not causal effects.",
      ];
    },

    reproTitle: "Reproduce it",
    repro: (r) =>
      `The code is public on GitHub: the pipeline, the CHIN model, the export scripts and the validation script behind every number in this version (experiments/sabr_validation_v2.py). The model is ${r.model.name}, checkpoint ${r.model.ckpt}, seed ${r.model.seed}. Each table and chart has its own CSV in outputs/sabr_v2. The repository tag sabr-manuscript-v2.6 pins this version; the ${fmtEnDate(r.published)} version is tag sabr-manuscript-v1, with its text in docs/sabr/manuscript_v1. A GitHub Actions job pulls new Statcast data every day, grades the new pitches and redeploys the site.`,
    links: [
      ["Stuff Lab home", "/"],
      ["Why each pitch grades the way it does", "/explain"],
      ["Code on GitHub", "https://github.com/yongwon38/mlb_prediction"],
      ["Validation script (v2)", "https://github.com/yongwon38/mlb_prediction/blob/main/experiments/sabr_validation_v2.py"],
      ["Outside benchmark script", "https://github.com/yongwon38/mlb_prediction/blob/main/experiments/sabr_benchmark_fg.py"],
      ["Result tables (CSV)", "https://github.com/yongwon38/mlb_prediction/tree/main/outputs/sabr_v2"],
      ["Original version (December 16)", "https://github.com/yongwon38/mlb_prediction/tree/main/docs/sabr/manuscript_v1"],
    ],
    refsTitle: "References",
    refs: [
      ["Grove, C. “PitchingBot Pitch Modeling Primer.” FanGraphs Library, 2023.", "https://library.fangraphs.com/pitching/pitchingbot-pitch-modeling-primer/"],
      ["Clemens, B. “The Spiciest Meatballs of 2024.” FanGraphs, August 14, 2024.", "https://blogs.fangraphs.com/the-spiciest-meatballs-of-2024/"],
      ["“Stuff+, Location+, and Pitching+ Primer.” FanGraphs Library.", "https://library.fangraphs.com/pitching/stuff-location-and-pitching-primer/"],
      ["Nestico, T. “Modelling tjStuff+ v3.0.” Medium.", "https://medium.com/@thomasjamesnestico/modelling-tjstuff-v3-0-10b48294c7fb"],
      ["FanGraphs. 2026 pitching leaderboards, Stuff+ and PitchingBot by pitch type. Retrieved December 17, 2026.", "https://www.fangraphs.com/leaders/major-league"],
    ],
    citeTitle: "Cite as",
    cite: (pub, rev) =>
      `Choi, Yongwon. "Two Ways to Win: What a Single Stuff Grade Hides." Stuff Lab, ${fmtEnDate(pub)} (revised ${fmtEnDate(rev)}). https://stuff-lab.vercel.app/research`,
  },

  common: {
    loadError: (e) => `Failed to load data: ${e}`,
    seasonLoading: "Loading…",
    noRecord: "No data this season",
    noScored: "No graded pitches",
    pitches: (x) => `${n(x)} ${x === 1 ? "pitch" : "pitches"}`,
    throws: (h) => (h === "R" ? "RHP" : "LHP"),
    side: (lhb) => (lhb ? "LHB" : "RHB"),
    season: (s) => `${s}`,
    inning: (i) => ord(i),
    ip: (s) => `${s} IP`,
    count: (b, k) => `${b}-${k} count`,
    stuff: "Stuff",
    stuffOf: (s) => `Stuff ${s}`,
    avgStuff: "Avg Stuff",
    league: "League",
    all: "All",
    pitch: "Pitch",
    result: "Result",
    velo: "Velo",
    ba: "AVG",
    slg: "SLG",
    xwoba: "xwOBA",
    savantFeed: "Savant Gamefeed",
    unscored: "Not graded",
    points: (v) => `${v} pts`,
    month: (m) => MONTHS[m - 1] ?? String(m),
  },

  gameTypes: ["Regular season", "Postseason", "Spring training"],
  rounds: { R: "Regular season", S: "Spring training", F: "Wild Card", D: "Division Series", L: "LCS", W: "World Series" },
  groups: ["Velocity", "Vertical break", "Horizontal break", "Approach angle", "Release point", "Extension", "Spin", "Pitch type & hand"],
  handOnly: "Throwing hand",
  feat: {
    v: "Velocity",
    ivb: "IVB",
    hb: "Horizontal break",
    spin: "Spin rate",
    axis: "Spin axis",
    vaa: "VAA",
    haa: "HAA",
    havaa: "HAVAA (height-adjusted VAA)",
    hahaa: "Adjusted HAA",
    ext: "Extension",
    rz: "Release height",
    arm: "Arm angle",
  },

  results: ["Ball", "Called strike", "Swinging strike", "Foul", "In-play out", "Single", "Double", "Triple", "Home run", "HBP"],
  paEvents: ["", "Out", "Strikeout", "Single", "Double", "Triple", "Home run", "Walk", "HBP", "Sac/other"],
  resultFilters: { ball: "Ball/HBP", called: "Called strike", whiff: "Whiff", foul: "Foul", out: "In-play out", hit: "Hit", hr: "HR" },
  countStates: { first: "First pitch", ahead: "Pitcher ahead", even: "Even", behind: "Hitter ahead", two: "Two strikes" },
  shapes: { dot: "Ball / strike / foul", square: "Out", triangle: "Single", diamond: "Double / triple", star: "Home run" },

  methodology: {
    summary: "How the Stuff grade works",
    s1: "Batted-ball outcome model: spray angle, exit velocity, launch angle and attack angle → out / single / double-triple / home run (random forest).",
    s2: "Expected outcome mapped through a gamma-to-beta transform to a 0–1 contact-quality score. Whiffs = 0; fouls and taken pitches (balls, called strikes) are not in the training target.",
    s3aChin:
      "Contact-quality score predicted from the same pitch characteristics with CHIN: an interpretable neural net that adds single-factor effects and 2–3-factor combination effects, predicting whiff (zero-score) probability and contact quality separately and multiplying them. Raw release velocity and acceleration components excluded (they leak location).",
    s3aHof:
      "Contact-quality score predicted from the same pitch characteristics with HOF-Net-R: an attention-based neural net with a zero-inflated Beta likelihood, averaged over five seeds. Raw release velocity and acceleration components excluded (they leak location).",
    s3a: "Contact-quality score predicted from pitch characteristics with LightGBM: velocity, movement, release point, extension, spin rate and axis, arm angle, differences from the primary fastball, HAVAA. Raw release velocity and acceleration components excluded (they leak location).",
    s3b: "No location, count, hitter or pitch-type label in the inputs,",
    s3c: "so a pitch gets the same grade wherever it's thrown.",
    s4: "Predictions mapped to normal quantiles of the training distribution: 50 + 10z, bounded at 20 and 80. 50 = the median pitch of the 2025 training data.",
    s5: "Waste-region balls (Savant) and HBPs are not graded; plotted for location only.",
    note: "Data: Statcast via pybaseball. Training and league baselines use regular-season pitches only; spring training and postseason pitches are graded with the same model. Pitch height scaled to a 1.5–3.5 ft zone per hitter. Batted-ball coordinates converted to feet; outfield wall approximated at 330–400 ft. The Stuff band filter affects the location and spray charts only.",
  },

  seasonNotice: {
    base: (a, b, end, pitchers, pitches) => `Regular season ${a} – ${b} · through ${end} · ${n(pitchers)} pitchers · ${n(pitches)} pitches`,
    oos: (train) => `· ${train} model, out-of-sample`,
    train: (valid) => `· Training season (validation from ${valid})`,
  },

  header: {
    season: "Season",
    seasonAria: "Select season",
    oosTag: " · out-of-sample",
    trainTag: " · training",
    gameType: "Game type",
    pickPitcher: "Pitchers",
    tabsAria: "Pitcher pages",
    tabs: { pitcher: "Overview", games: "Games", explain: "Summary", "explain/pitch-types": "By pitch", "explain/bands": "By grade", "explain/pitch": "Single pitch" },
    explainGroup: "Breakdown",
  },

  search: {
    modeAria: "Search mode",
    byName: "Name",
    byTeam: "Team",
    loading: "Loading…",
    nameAria: "Pitcher name",
    placeholder: "Pitcher name (e.g. Skenes, deGrom)",
    none: "No matches",
    resultMeta: (pitches, s) => `${n(pitches)} pitches · Stuff ${s}`,
    league: "League",
    pickLeague: "League",
    al: "American League",
    nl: "National League",
    team: "Team",
    pickTeam: "Team",
    leagueFirst: "League first",
    player: "Pitcher",
    pickPlayer: (x) => `Pitcher (${n(x)}, by pitches)`,
    teamFirst: "Team first",
    rosterItem: (name, pitches, s, traded) => `${name} · ${n(pitches)} pitches · Stuff ${s}${traded ? " · traded" : ""}`,
  },

  home: {
    tagline: "Stuff grades for MLB pitches, built only from velocity, movement and release. 50 is the 2025 median on the 20–80 scale.",
    eyebrow: "",
    heroTitle: "Stuff Lab",
    researchTag: "Research",
    researchTitle: "Two ways to win: whiff stuff vs. contact stuff",
    researchSub: "Method, validation and 2026 findings in one article",
    highlights: "Highlights",
    highlightsAria: "Highlight type",
    tabs: { imp: "High leverage", stuff: "Top Stuff outings", pa: "Biggest PAs" } as Record<string, string>,
    explore: "Pages",
    cards: {
      pitcher: "Location, batted balls, arsenal, season stats",
      games: "Pitches and WPA by game and PA",
      explain: "Stuff contribution by factor",
    },
    loading: "Loading…",
    leaders: (gt) => `Stuff leaders · ${gt}`,
    leadersSub: (min) => `Min. ${n(min)} pitches`,
    ptLeaders: (gt) => `Top 5 by pitch type · ${gt}`,
    ptLeadersSub: (min) => `Pitch types by league avg Stuff · min. ${n(min)} of that pitch`,
    ptAvg: (v) => `Lg avg ${v}`,
    buckets: "Results by Stuff band",
    bucketsSub: "All league pitches",
    impGames: "High-leverage outings",
    impGamesSub: "Sum of |WPA| per outing × game-type weight",
    stuffGames: "Top Stuff outings",
    stuffGamesSub: "Avg Stuff per outing · 40+ pitches",
    impPas: "Biggest PAs",
    impPasSub: "Top |WPA| · pitcher's side (+ won, − lost)",
    removed: "Pitcher removed",
    leverage: "Leverage",
    gameMeta: (score, ip, pitches) => `${score} · ${ip} IP, ${n(pitches)} pitches`,
    tiles: {
      pitches: (gt) => `Graded pitches (${gt})`,
      pitchersGames: "Pitchers / games",
    },
    th: { stuff: "Stuff", pitches: "Pitches" },
  },

  pitcherPage: {
    title: "Pitcher",
    info: (season, pitches) => `${season} · ${n(pitches)} pitches`,
    idle: "",
    loading: (name) => `Loading ${name}…`,
    nonRegular: "League comparisons (percentiles, averages, band results) use the regular season.",
    loc: "Pitch location",
    locSub: "Pitch locations from behind the plate. Redder pitches graded higher, bluer ones lower; marker shape shows the result.",
    spray: "Spray chart",
    spraySub: "Balls in play · color and shape = result",
    summary: "Summary",
    summarySub: "Filtered pitches · Statcast",
    notes: "Scouting notes",
    notesSub: "Filtered pitches · rule-based",
    arsenal: "Arsenal",
    arsenalSub: "",
    dist: "Stuff by pitch type",
    distSub: "Gray = league, same pitch",
    zone: "By zone",
    zoneSub: "Statcast zones 1–9 · 4 outside regions",
    bucket: "Results by Stuff band",
    bucketSub: "vs. league",
    countMix: "Pitch mix by count",
    countMixSub: "Usage · avg Stuff",
    trend: "Stuff trends",
    trendSub: "By month · by pitch count",
    platoon: "Platoon splits",
    platoonSub: "",
    board: (season, gt) => `${season} Stuff leaderboard · ${gt}`,
    boardMissing: "No data for that pitcher this season",
    boardSub: "Percentiles among regular-season pitchers",
    minPitches: "Min. pitches",
    boardSmall: (_gt, min) => `Small sample · min. ${n(min)} pitches`,
    top: (p) => `Top ${p}%`,
    boardCols: ["Pitcher", "Team", "Pitches", "Avg Stuff", "Percentile"],
    otherPitcher: "Search pitchers",
  },

  tiles: {
    stuff: "Avg Stuff",
    stuffSub: (p) => `Top ${p}% of pitchers`,
    pitchesPa: "Pitches",
    pitchesPaSub: (pa, k, bb) => `${n(pa)} PA · ${k} K · ${bb} BB`,
    lg: (v) => `Lg ${v}`,
    chaseZoneSub: "Chase / zone",
  },
  noteTone: { good: "Strength", bad: "Weakness", info: "Note" },

  arsenal: {
    pitch: "Pitch",
    n: "#",
    usage: "Usage",
    velo: "Velo",
    veloTitle: "Average velocity (mph)",
    ivbTitle: "Induced vertical break (in)",
    hbTitle: "Horizontal break (in, + = toward 1B, catcher's view)",
    spin: "Spin",
    stuff: "Stuff",
    stuffTitle: "Average Stuff (20–80)",
    pctl: "Lg %ile",
    pctlTitle: "Percentile among pitchers with 50+ of this pitch",
    xwobaconTitle: "xwOBA on contact",
    foot: (min) => `%ile: avg Stuff among pitchers with ${n(min)}+ of the same pitch. Pitches thrown under 20 times are dimmed.`,
    simLink: (pt) => `${pt} in Stuff simulator`,
    similarLink: (pt) => `Pitches similar to this ${pt}`,
  },

  similar: {
    title: "Find similar pitches",
    sub: "The most similar pitches from other pitchers, among pitcher-pitch types with 100+ regular-season pitches",
    pickPlaceholder: "Pitcher name",
    pitch: "Pitch",
    idle: "No pitcher or pitch selected",
    idleBody: "Find a pitcher by name and pick a pitch type to list its 10 most similar pitches",
    space: "Similarity",
    spaceModel: "Similar results",
    spaceInput: "Similar shape",
    spaceModelDef: "Pitches the Stuff model sees the same way; they tend to draw similar whiffs and contact.",
    spaceInputDef: "Pitches with the closest measurements: velocity, movement, release, spin and separation from the primary fastball.",
    query: "Reference pitch",
    results: "10 similar pitches",
    resultsSub: (asOf, total) => `Searched ${n(total)} regular-season pitches through ${asOf}, excluding the same pitcher's other pitches.`,
    cols: ["#", "Pitcher", "Pitch", "Similarity", "Avg Stuff", "Whiff%", "Biggest differences"],
    diffNote: "Biggest differences are the three measurements that differ most from the selected pitch, in standard deviations (lefties mirrored to a right-handed frame).",
    searchThis: "Search with this pitch",
    openSim: "Open in simulator",
    notInIndex: (name, pt) => `${name}'s ${pt} has under 100 regular-season pitches and is not indexed`,
    handDiff: "Different hand",
    noData: "No similar-pitch data for this season",
    loading: "Loading…",
    whiff: (v) => `Whiff ${v}`,
  },

  pattern: {
    title: "Pitch sequencing",
    sub: "What a pitcher throws, when, and to whom. This page is about pitch selection habits, not stuff.",
    pickPlaceholder: "Search pitcher",
    idle: "Sequencing by pitcher",
    idleBody: "Pick a pitcher to see their sequencing style, how it shifts with runners and hitters, and the pitchers who sequence alike along with their results.",
    noData: "No sequencing data for this season yet",
    loading: "Loading…",
    notIn: (name) => `${name}: only pitchers with 300+ regular-season pitches in 3+ games are covered`,
    games: (g) => `${n(g)} ${g === 1 ? "game" : "games"}`,
    types: (k) => `${k} main pitches`,
    read: {
      title: "Next-pitch predictability",
      sub: "How easy it is to guess the next pitch type from the pitches before it, compared with pitchers who carry a similar number of pitch types.",
      levels: ["Hard to read", "Somewhat hard to read", "Average", "Somewhat easy to read", "Easy to read"],
      low: "Harder to read",
      high: "Easier to read",
      pctl: (p) => `${ord(p)} percentile in MLB`,
      note: "A style trait, not a grade. Plenty of pitchers win with stuff even when the next pitch is easy to guess.",
    },
    style: {
      title: "Sequencing style",
      labels: { fb: "Fastball share", zone: "Zone%", fps: "First-pitch strike%", chase: "Chase%", whiff: "Whiff%" },
      hints: {
        fb: "Four-seamers, sinkers and cutters",
        zone: "Pitches inside the strike zone",
        fps: "First pitches of a plate appearance that were not balls",
        chase: "Swings at pitches outside the zone",
        whiff: "Misses per swing",
      },
      pctl: (p) => `${ord(p)} pctl`,
      lgMed: (v) => `MLB median ${v}`,
      tags: {
        fbHi: "Fastball-first",
        fbLo: "Breaking-ball-first",
        zoneHi: "Attacks the zone",
        zoneLo: "Works off the plate",
        fpsHi: "Gets ahead early",
        fpsLo: "Careful with the first pitch",
        chaseHi: "Draws chases",
        whiffHi: "Misses bats",
        whiffLo: "Pitches to contact",
      },
      putaway: (pt, k) => `Put-away pitch: ${pt} (${k} of strikeouts)`,
      putawayWh: (w) => `two-strike whiff rate ${w}`,
    },
    splits: {
      title: "Sequencing by situation",
      sub: "How the pitch mix and results shift with runners, hitters and the count. Regular-season pitches only.",
      tabs: { runners: "Runners", hand: "Batter hand", tto: "Times through", btype: "Hitter type", count: "Count" },
      rows: {
        all: "All",
        empty: "Bases empty",
        on: "Runners on",
        risp: "RISP",
        rhb: "vs RHB",
        lhb: "vs LHB",
        t1: "1st time facing",
        t2: "2nd time facing",
        t3: "3rd time or later",
        agg: "Aggressive hitters",
        mid: "Average hitters",
        pat: "Patient hitters",
      },
      cols: { mix: "Pitch mix", n: "Pitches", zone: "Zone", fps: "1st-pitch K", whiff: "Whiff", xw: "xwOBA" },
      small: "Small sample",
      loading: "Loading pitch log…",
      error: "Could not load the pitch log",
      none: "Nothing differs much from the baseline (5-point mix change, 40-point xwOBA change)",
      changeMix: (sit, pt, a, b, base, up) => `${sit}: ${pt} usage is ${b}, ${up ? "up" : "down"} from ${a} (${base}).`,
      changeZone: (sit, a, b, base, up) => `${sit}: zone rate is ${b}, ${up ? "up" : "down"} from ${a} (${base}).`,
      changeXw: (sit, a, b, base, up) => `${sit}: xwOBA allowed is ${b}, ${up ? "up" : "down"} from ${a} (${base}).`,
      notes: {
        runners: "RISP means a runner on second or third; those plate appearances also count under runners on.",
        hand: "",
        tto: "Split by how many times the pitcher had already faced the same hitter in that game.",
        btype: "Hitter type splits MLB hitters into thirds by last season's chase rate (swings at pitches outside the zone). Hitters with no record last season are left out.",
        count: "Pitcher ahead means more strikes than balls; hitter ahead means more balls. Changes are measured against all pitches.",
      },
      xwNote: "xwOBA allowed is an expected-run measure built from exit velocity and launch angle, with strikeouts and walks included. It swings a lot on few plate appearances.",
      paN: (x) => `${n(x)} PA`,
    },
    similar: "Pitchers who sequence alike",
    similarSub: "The 10 pitchers whose pitch order, locations and count-by-count choices look most like this one, with their regular-season results. Velocity and stuff are ignored.",
    simMe: "Baseline",
    simPct: (p) => `Similarity ${p}`,
    simStats: { ip: "IP", era: "ERA", fip: "FIP", k: "K%", bb: "BB%" },
    simStuff: "Stuff",
    simNoStats: "No official stats",
    simCommon: (pts) => `${pts} mix`,
    simClose: (label) => `similar ${label.toLowerCase()}`,
    simOpen: "View this pitcher",
    stuffLink: "Pitches with similar stuff",
    rank: {
      title: "MLB leaders",
      sub: "Top 10 among pitchers with 300+ regular-season pitches in 3+ games. Pick a name to open that pitcher's sequencing.",
      hard: "Hardest to read",
      easy: "Easiest to read",
      fbHi: "Highest fastball share",
      fbLo: "Highest breaking/offspeed share",
      chase: "Most chases drawn",
      fps: "Most first-pitch strikes",
    },
    timeline: "Game-by-game mix",
    timelineSub: "How closely each game's sequencing matched the pitcher's usual season pattern. Lower points are games that strayed from the usual pattern.",
    tlHigh: "Usual",
    tlLow: "Unusual",
    tlTip: (n) => `${n}-pitch outing`,
    tlNote: "Short outings such as relief appearances swing a lot. Only games with 10+ pitches are shown.",
    setup: "Favorite pitch orders",
    setupSub: "2–3 pitch orders within a plate appearance that show up more often than this pitcher's pitch mix alone would predict (30+ occurrences).",
    setupCols: ["Order", "Count", "vs. expected"],
    times: (x) => `${x.toFixed(1)}×`,
    setupNone: "No pitch order stands out from what the pitch mix predicts (30+ occurrences)",
    after: "Next pitch after the hitter's response",
    afterSub: "Whether the next pitch changes with how the hitter handled the previous one. Counted within the same plate appearance.",
    afterCols: ["", "This pitcher", "MLB avg"],
    afterRows: ["Same pitch again after a whiff", "Same pitch back-to-back overall", "In the zone after a laid-off chase pitch", "In the zone overall"],
    afterN: (w, tk) => `Based on ${n(w)} pitches after a whiff and ${n(tk)} after a laid-off chase pitch`,
    leagueSetup: "MLB-wide: 3-pitch orders with the most whiffs",
    leagueSetupSub: "How much the third pitch's whiff rate beat the average for the same pitch type and count. An association, not proof that the order causes whiffs.",
    leagueCols: ["Order", "Swings", "Whiff%", "vs. avg"],
    pt: {
      FF: "Four-seam", SI: "Sinker", FC: "Cutter", SL: "Slider", SW: "Sweeper", ST: "Sweeper", SV: "Slurve", CU: "Curveball", KC: "Knuckle curve", CS: "Slow curve",
      CH: "Changeup", SC: "Screwball", FS: "Splitter", FO: "Forkball", KN: "Knuckleball", EP: "Eephus", FA: "Other", OT: "Other",
    },
    method: {
      summary: "How it's calculated",
      words: "Each pitch becomes a 'word' (pitch type × one of 13 locations × velocity band relative to the pitcher's own average), and a game becomes a text written in those words. Lefties are mirrored to a right-handed frame.",
      similar: "Similar pitchers: doc2vec (PV-DBOW) game vectors, averaged per season and compared by cosine similarity. Similarity is that cosine × 100.",
      style: "Sequencing style: percentiles are among all pitchers on this page. Tags appear in the top or bottom 30% (bottom 20% for careful first pitches, bottom 25% for pitching to contact). The put-away pitch is the pitch type with the most strikeouts.",
      splits: "By situation: rows under 100 pitches are dimmed. Change notes need 150+ pitches on both sides and a 5-point gap in mix or zone rate, or 80+ PA on both sides and a 40-point gap in xwOBA.",
      timeline: "Game-by-game mix: cosine similarity between a game's average hidden state from a small next-pitch Transformer and the pitcher's season average.",
      read: (raw, rawMed, flow, flowMed) =>
        `Predictability: the Transformer's next-pitch-type perplexity divided by the league expectation for the same count (this pitcher ${raw}, MLB median ${rawMed}) depends heavily on the number of pitch types, so it is regressed on the difficulty implied by the pitch mix alone; the residual (this pitcher ${flow}, MLB median ${flowMed}, lower = easier to read) is shown as a percentile.`,
      data: (train, at, asOf) => `Through ${asOf}. Model trained on ${train} regular-season data (${at}). Sequencing also reflects the catcher's and the dugout's choices.`,
    },
  },

  sim: {
    title: "Stuff simulator",
    sub: "Change the velocity or movement of a pitch and see the Stuff grade it would get.",
    start: "Start",
    srcLeague: "League median",
    srcPitcher: "Pitcher average",
    pitchType: "Pitch",
    pitcherPlaceholder: "Pitcher name",
    noPitcherType: (name, pt) => `${name}'s ${pt}: under 100 regular-season pitches · starting from the league median`,
    hand: "Throws",
    reset: "Back to start",
    asOf: (d) => `As of ${d} · regular season`,
    startN: (x) => `average of ${n(x)} pitches`,
    startLeague: (pt, x) => `median of ${n(x)} league ${pt}`,
    inputs: "Inputs",
    inputsSub: "Lefties mirrored to the right-hander frame · slider range = 1st–99th percentile of the same pitch type",
    fb: "Primary fastball",
    fbSub: "Reference for velo and movement differences",
    primary: "This pitch is the primary fastball (differences 0)",
    outOfRange: "Outside training range",
    result: "Stuff",
    resultSub: "20–80 · scaled on 2025 training-period pitches",
    delta: "vs start",
    pctl: (pt) => `%ile among league ${pt} pitcher averages`,
    otherHand: (h) => `As ${h}`,
    derived: "Computed differences",
    curve: "Response curve",
    curveSub: "One input varied, all other inputs held fixed · range = 1st–99th percentile of the same pitch type · 41 points",
    curveVar: "Variable",
    curveNote:
      "Correlations between inputs are ignored. Changing release height alone leaves approach angle unchanged, so the score can swing on combinations that rarely occur.",
    current: "Current",
    startMark: "Start",
    why: "Factor breakdown of real pitches: Breakdown",
    whyNote: "Factor contributions (Shapley) are provided for real pitches on the Breakdown page.",
    loading: "Loading model…",
    noStarts: "No simulator start data for this season",
    similarTitle: "Similar real pitches",
    similarSub: "The five real pitches that grade most like the one you built",
    similarMore: "More in similar-pitch search",
    feats: {
      release_speed: "Velocity",
      pfx_z: "Induced vertical break",
      pfx_x: "Horizontal break",
      release_spin_rate: "Spin rate",
      spin_axis: "Spin axis",
      vaa_aa: "HAVAA (height-adjusted VAA)",
      release_extension: "Extension",
      release_pos_z: "Release height",
      release_pos_x: "Release side",
      arm_angle: "Arm angle",
      velo_diff: "Velo difference",
      hb_diff: "Horizontal break difference",
      ivb_diff: "Vertical break difference",
      fb_velo: "Velocity",
      fb_hb: "Horizontal break",
      fb_ivb: "Vertical break",
    },
  },

  notes: {
    few: "Fewer than 30 pitches",
    rank: (p) => (p >= 50 ? `top ${100 - p}%` : `bottom ${p}%`),
    overall: (s, min, rank) => `Avg Stuff ${s} · ${rank} among pitchers with ${n(min)}+ pitches`,
    smallSample: " · small sample",
    pitchName: (name, pt) => `${name} (${pt})`,
    best: (nm, s, rank, whiff, usage) => `Best pitch ${nm}: Stuff ${s} (${rank} for the type) · ${whiff} whiff · ${usage} usage`,
    bestMore: "",
    worst: (nm, rank, ba, xc) => `Weakest pitch ${nm}: ${rank} for the type · ${ba} AVG · ${xc} xwOBAcon`,
    worstUsage: (usage) => ` · ${usage} usage`,
    zones: ["high, 3B side", "high, middle", "high, 1B side", "middle, 3B side", "middle-middle", "middle, 1B side", "low, 3B side", "low, middle", "low, 1B side"],
    hot: (zone, ba, h, ab) => `Most hits allowed ${zone}: ${ba} AVG (${h}-for-${ab})`,
    whiffZone: (zone, w, sw) => `Top in-zone whiff spot ${zone}: ${w} (${sw} swings)`,
    chase: (c, z) => `Chase ${c} · Zone ${z}`,
    platoonWeak: (lefties, l, r) => `Weaker vs ${lefties ? "LHB" : "RHB"}: xwOBA ${l} vs L / ${r} vs R`,
    platoonEven: (l, r) => `Small platoon split: xwOBA ${l} vs L / ${r} vs R`,
    twoStrike: (name, usage, w, s) => `Two-strike pitch ${name}: ${usage} usage · ${w} whiff · Stuff ${s}`,
    fatigue: (pt, e, l, d, dv) => `${pt} Stuff ${e} on pitches 1–25 → ${l} from pitch 76 (${d}) · velo ${dv} mph`,
    fatigueMore: "",
    trend: (m1, a, m2, b, up) => `Avg Stuff by month: ${a} in ${MONTHS[m1 - 1]} → ${b} in ${MONTHS[m2 - 1]} (${up ? "up" : "down"})`,
  },

  filters: {
    pitch: "Pitch",
    result: "Result",
    situation: "Split",
    more: "More",
    hand: { all: "All hitters", L: "vs LHB", R: "vs RHB" },
    stuff: "Stuff",
    stuffMin: "Minimum Stuff",
    stuffMax: "Maximum Stuff",
    validTitle: "Pitches not used in training",
    validOnly: (d) => `Validation (${d}+)`,
    shown: (a, b) => `${n(a)} / ${n(b)} pitches`,
    reset: "Reset",
    moreBtn: (k) => (k ? `Filters · ${k}` : "Filters"),
    lessBtn: "Hide",
  },

  band: {
    label: "Stuff band",
    noneTitle: "Waste balls and HBPs (not graded)",
    ghost: "Fade the rest",
    note: "Location and spray charts only",
  },

  zone: {
    left: "← 3B side",
    right: "1B side →",
    aria: (x) => `Pitch locations from the catcher's view, ${n(x)} pitches; color = Stuff`,
    hint: "Open breakdown",
    stuffNone: "Stuff –",
    hbp: "HBP",
    waste: "Waste ball",
    unscoredSuffix: " · not graded",
    tipLine: (date, inn, b, k, lhb) => `${date} · ${ord(inn)} · ${b}-${k} · vs ${lhb ? "LHB" : "RHB"}`,
    movement: "Movement",
    spin: "Spin",
    batted: "Batted ball",
    inGame: "In game",
    gamePitch: (gp) => `Pitch #${gp}`,
    legendUnscored: "Not graded (waste, HBP)",
    shapesAria: "Marker shapes",
  },

  spray: {
    aria: (x) => `Spray chart, ${n(x)} balls in play`,
    left: "← 3B side (LF)",
    right: "(RF) 1B side →",
    legendAria: "Batted ball legend",
    count: (x, missing) => `${n(x)} balls in play${missing ? ` (${missing} without coordinates)` : ""}`,
    rows: ["Balls in play", "Avg exit velo", "Hard-hit% (95+ mph)", "AVG on balls in play", "Pull / center / oppo", "GB / LD / FB / PU"],
    head: "Balls in play",
    selected: "Selected",
    value: "Value",
  },

  charts: {
    distAria: "Stuff distribution by pitch type",
    distMe: "This pitcher (25–75%, whiskers 5–95%)",
    distLg: "League, same pitch (25–75%)",
    median: "Median",
    distHover: (pt, x, m, lm, mean, q1, q3) => `${pt} · ${n(x)} pitches · median ${m} (league ${lm}) · mean ${mean} · IQR ${q1}–${q3}`,
    zoneMetrics: { stuff: "Avg Stuff", usage: "Share", whiff: "Whiff%", ba: "AVG" },
    zoneMetricAria: "Heatmap metric",
    zoneAria: (m) => `${m} by zone`,
    swings: (x) => `${x} sw`,
    zoneRight: "1B side → (catcher's view)",
    zoneHover: (inZone, z, x, s, w, ba, h, ab) => `${inZone ? `Zone ${z}` : "Outside"} · ${n(x)} pitches · Stuff ${s} · Whiff ${w} · AVG ${ba} (${h}-for-${ab})`,
    zoneIdle: "Gray = small sample",
    bucketMetricAria: "Band metric",
    me: "This pitcher",
    bucketFoot: "Numbers below = share of pitches per band. Results use the PA-ending pitch; bands under 10 AB left blank.",
    countAria: "Pitch mix by count",
    countHover: (label, pt, share, s) => `${label} · ${pt} ${share} · Stuff ${s}`,
    trendAria: "Trend by",
    byMonth: "Month",
    byPitchCount: "Pitch count",
    trendMonth: "Avg Stuff by pitch type and month (15+ pitches)",
    trendFatigue: "Avg Stuff by pitch type and pitch-count range (15+ pitches)",
    vsL: "vs LHB",
    vsR: "vs RHB",
    total: "Total",
    paCount: (x) => `(${n(x)} PA)`,
    platoonHead: ["Usage", "Stuff", "Whiff", "AVG"],
    empty: "Small sample",
  },

  stats: {
    title: "Season stats",
    none: "No official stats this season",
    noFile: "Official stats unavailable (MLB Stats API request failed)",
    sub: (asOf) => `Through ${asOf} · MLB Stats API`,
    cells: ["G (GS)", "W-L", "SV / HLD", "IP", "ERA", "FIP", "WHIP", "AVG", "K (K%)", "BB (BB%)", "HR", "K/9 · BB/9"],
    fipTitle: "Constant scaled to league ERA",
  },

  games: {
    title: "Games",
    info: (season, games) => `${season}${games !== null ? ` · ${n(games)} games` : ""}`,
    idle: "",
    loading: (name) => `Loading ${name}…`,
    pick: "No game selected",
    pickBody: "",
    firstRec: "Open top-leverage game",
    gameDist: "Pitch locations",
    gameDistSub: "Color = Stuff",
    seq: "Stuff by pitch",
    seqSub: "Color = pitch type · dashed lines = innings",
    pickerTitle: "Games",
    modeAria: "Mode",
    rec: "Suggested",
    manual: "All games",
    impGames: "High-leverage outings",
    impGamesNote: (d, w, s) => `Sum of |WPA| × weight (postseason ×${d}, World Series ×${w}, spring ×${s})`,
    impGameSub: (score, ip, pitches, wpa) => `${score} · ${ip} IP, ${n(pitches)} pitches · WPA ${wpa}`,
    leverage: "Leverage",
    impPas: "High-leverage PAs",
    impPasNote: "Top |WPA| (+ won, − lost)",
    paMain: (date, batter, res) => `${date} vs ${batter} · ${res}`,
    stuffGames: "Best and worst Stuff outings",
    stuffGamesNote: (min) => `Avg Stuff per outing · ${min}+ pitches`,
    best: "Best",
    worst: "Worst",
    stuffGameSub: (pitches, p60, score) => `${n(pitches)} pitches · ${p60}% at 60+ · ${score}`,
    stuffPas: "Top Stuff PAs",
    stuffPasNote: (min) => `Avg Stuff per PA · ${min}+ pitches`,
    stuffPaSub: (pitches, max, sit) => `${n(pitches)} pitches · max ${max} · ${sit}`,
    searchPh: "Date (2026-06) or opponent (LAD)",
    searchAria: "Find a game",
    starter: "Start",
    reliever: "Relief",
    ipPitches: (ip, pitches) => `${ip} IP, ${n(pitches)} P`,
    manualFoot: (x) => `${n(x)} games · right column = avg Stuff`,
    summaryCells: ["Result", "Role", "IP (est.)", "Pitches", "H / R", "K / BB / HR", "Avg Stuff", "60+ rate", "WPA", "Leverage"],
    summarySub: "From Statcast events on this pitcher's pitches · WPA from the pitcher's side",
    paList: "Plate appearances",
    paListSub: "",
    paHead: ["Inn", "Situation", "Batter", "Result", "P", "Avg Stuff", "WPA"],
    outsRunners: (o, runners) => `${o ?? "-"} out, ${runners}`,
    paView: (batter, lhb) => `vs ${batter} (${lhb ? "LHB" : "RHB"})`,
    paViewSub: (sit, res, wpa) => `${sit} · ${res} · WPA ${wpa}`,
    back: "Full game",
    pitchHead: ["#", "Count", "Pitch", "Velo", "Stuff", "Result"],
    why: "Breakdown",
    paFoot: "Numbers = pitch order in the PA · gray = rest of the game",
    seqEmpty: "No pitches",
    seqAria: (x) => `Stuff for each of ${n(x)} pitches in order`,
    seqAxis: "Pitch order → (hollow = not graded)",
    seqHover: (gp, inn, pt, v) => `Pitch ${gp} · ${ord(inn)} · ${pt} ${v} mph · Stuff `,
  },

  game: {
    loaded: "bases loaded",
    empty: "bases empty",
    runners: (bases) => (bases.length === 1 ? `runner on ${BASES[bases[0] - 1]}` : `runners on ${bases.map((b) => BASES[b - 1]).join(" & ")}`),
    score: (rs, ra) => `${rs > ra ? "W" : rs < ra ? "L" : "T"} ${rs}-${ra}`,
    removed: "Removed mid-PA",
    lead: (x) => (x > 0 ? `, up ${x}` : x < 0 ? `, down ${-x}` : ", tied"),
    situation: (inn, o, runners, sc) => `${ord(inn)}, ${o ?? "-"} out, ${runners}${sc}`,
    innOuts: (inn, o) => `${ord(inn)}, ${o ?? "-"} out`,
  },

  explain: {
    titles: { explain: "Breakdown", "explain/pitch-types": "Breakdown · By pitch", "explain/bands": "Breakdown · By grade", "explain/pitch": "Breakdown · Single pitch" },
    info: (season) => `${season}`,
    idle: "",
    loading: (name) => `Loading ${name}…`,
    sub: {
      "pitch-types": "Factor contributions by pitch type vs. league",
      bands: "60+ vs. sub-40 pitches, factor by factor",
      pitch: "Baseline → final grade, step by step",
    },
    overviewNote: "Pitch and band filters carry over to the other breakdown pages",
    byFactor: "Contribution by factor",
    byFactorSub: (avg, base, sum, x) => `Avg Stuff ${avg} = baseline ${base} + factors ${sum} · ${n(x)} pitches · dashed = league avg for the same mix`,
    reasons: "Key factors",
    reasonsSub: "Largest contributions · raw values vs. league avg for the pitch type",
    ptNote: "Band filter applies to the table",
    ptMatrix: "Factor contributions by pitch",
    ptMatrixSub: "Cell = avg contribution (pts)",
    ptDetail: (pt, name) => `${pt} ${name} by factor`,
    ptDetailSub: (avg, base, sum, pt) => `Avg Stuff ${avg} = baseline ${base} + factors ${sum} · dashed = league ${pt} avg`,
    ptReasons: (pt) => `${pt} key factors`,
    vsLeagueSub: "Raw values vs. league avg for the pitch type",
    ptEmpty: "No pitch type selected",
    bandMatrix: "Factor contributions by grade",
    bandMatrixSub: "Pitch filter applies",
    bandDetail: (b) => `Stuff ${b} by factor`,
    bandDetailSub: (x, avg, base, sum) => `${n(x)} pitches · Avg Stuff ${avg} = baseline ${base} + ${sum} · dashed = league avg for the same mix`,
    bandReasons: (b) => `Stuff ${b} key factors`,
    bandEmpty: "No band selected",
    pitchNote: "Pitch and band filters apply to the list",
    list: "Pitches",
    listSub: "",
    process: "No pitch selected",
    pickPitch: "",
    context: "Situation",
    prev: "Previous",
    next: "Next",
    ctxLine: (pn, b, k, pitch, v) => `Pitch ${pn} of the PA · ${b}-${k} · ${pitch} ${v} mph · `,
    paResult: (res, wpa) => ` · PA result ${res} (WPA ${wpa})`,
    samePa: "This PA",
    chipTitle: (pn, pt, res) => `#${pn} ${pt} ${res}`,
    openPa: "Open PA",
    noContext: "No game context",
    processSub: (date, inn, b, k, pitch, res) => `${date} · ${ord(inn)} · ${b}-${k} · ${pitch} · ${res}`,
    unscored: "Waste ball · not graded",
    noneStandout: "No factor beyond ±0.3 pts",
    up: "Raised",
    down: "Lowered",
    rawHead: ["Raw value (RHP view)", "This pitch", "", "Diff", "Factor"],
    lgAvg: (pt) => `League ${pt} avg`,
    detailRef: (label, v, d) => `${label} ${v} (${d} vs. league avg)`,
    ptSelf: (pt) => `${pt} pitch-type effect`,
    ptMix: "pitch-mix effect",
    handSelf: "throwing-hand effect",
    oneLinerNone: "about average",
    matrixHead: ["", "Pitches", "Stuff"],
    scoreTitle: (base, sum) => `Baseline ${base} + factors ${sum}`,
    cellTitle: (g, v, ref, d) => `${g} ${v} pts · league ${ref} (diff ${d})`,
    cellTitleNoRef: (g, v) => `${g} ${v} pts`,
    barsAria: "Stuff contribution by factor (points)",
    refTitle: (v) => `League avg for the pitch: ${v} pts`,
    orders: { best: "Highest Stuff", worst: "Lowest Stuff", date: "Date" },
    sortAria: "Sort",
    more: (x) => `${x} more`,
    base: "Baseline",
    final: "Stuff",
    waterfallAria: (s) => `How a ${s} Stuff grade was built`,
    native: {
      pathTitle: "Whiff path vs contact path",
      pathSub: (w: string, c: string) => `Points moved through whiff probability ${w} · through contact quality ${c} · the two bars sum to the factor contribution`,
      whiff: "Whiff path",
      contact: "Contact path",
      mainTitle: "Single-factor vs combination effects",
      mainSub: (m: string, i: string) => `Effect of the factor alone ${m} · combination effects ${i} (split evenly among the factors involved)`,
      main: "Single",
      inter: "Combination",
      interTitle: "Factor combinations that moved the grade",
      interSub: "2–3-factor combination effects learned by the model · top 3 per pitch · dashed = league average for the same pitch mix",
      interPitchSub: "The three largest combinations on this pitch",
      interNone: "No combination moved the grade by more than 0.1",
      within: (g: string) => `within ${g}`,
      rest: "Other combinations",
      legendAria: "Legend",
      barsAria: (a: string, b: string) => `${a} and ${b} contribution by factor (points)`,
    },
    caveats: {
      summary: "Notes",
      c1a: "Contribution = Stuff points the model (LightGBM) credits to each factor. Method: ",
      shap: "SHAP (TreeSHAP, exact)",
      saabas: "Saabas (tree-path approximation)",
      saabasNote: " Replaced by exact SHAP once computed; factor-group correlation with SHAP 0.83–0.98.",
      c1aHof: "Contribution = Stuff points the model (HOF-Net-R) credits to each factor. Method: ",
      shapley: "factor-group Shapley (all 256 combinations of 8 factors, 8 league background pitches, exact)",
      shapleySampled: "sampled Shapley (4 factor orderings)",
      shapleyMixed: "factor-group Shapley (some recently refreshed pitches sampled)",
      shapleyNote: " A neural net can't split its prediction like a tree, so each factor gets the average change from swapping league background values for this pitch's value.",
      c1dHof: ", exactly. Baseline = average predicted grade of the 8 background pitches.",
      c1aChin: "Contribution = the model's (CHIN) own single-factor and combination terms, split by factor and converted to Stuff points. Method: ",
      lfc: "native decomposition (CHIN-XAI LFC, exact)",
      lfcNote: " CHIN predicts as a sum of factor and factor-combination terms, so the terms are split directly with no approximation; combination terms are shared evenly among their factors.",
      c1dChin: ", exactly. Baseline = average predicted grade of 64 training-period league pitches (stratified by prediction).",
      chin: [
        "Whiff path = points moved through the probability of a whiff (zero score); contact path = points moved through contact quality when the ball is put in play. The two paths sum to the factor contribution.",
        "Single = the factor's effect on its own; combination = effects that exist only together with other factors. Each pitch keeps its 3 largest combinations; the rest are summed as 'other' (league averages use all combinations).",
        "Combination effects are patterns the model learned, not physical causes, and they change if the baseline (training background average) changes.",
      ] as string[],
      c1b: " For every pitch, ",
      c1c: "baseline + factor contributions = the pitch's grade",
      c1d: ", exactly. Baseline = grade with every factor at league average.",
      c2: "Red (+) raised the grade, blue (−) lowered it. Groups of pitches show per-pitch averages.",
      c3: "Correlated inputs (e.g. IVB, vertical acceleration, IVB gap to the fastball) share credit, so they're grouped into eight factors.",
      c4: "Explains the model's grade, not causation: changing a trait won't necessarily move results by the same amount.",
      c5: "Approach angle = HAVAA: flatter (+) or steeper (−) than the average pitch of its type at the same height (Alex Chamberlain's VAA Above Average, FanGraphs). Left-handers' horizontal components mirrored to RHP view.",
      c6: "Waste balls and HBPs have no grade and no breakdown.",
    },
    guide: {
      summary: "Variable guide",
      intro: [
        "Left-handers' horizontal components (horizontal break, release side, spin axis, horizontal gap to the fastball) mirrored to RHP view. Horizontal break + = glove side, − = arm side.",
        "League average = 2025 average for the same pitch type. Notes below are general tendencies the model learned; a single pitch's sign can flip depending on how its traits combine.",
        "Excluded: initial trajectory terms and accelerations (vx0, vz0, ax, az, etc.) and raw VAA/HAA — with release point they reconstruct plate location almost exactly (R² 0.99998). Pitch type also dropped in v4: same flight, same grade, whatever the label.",
      ],
      groups: [
        {
          vars: [
            {
              name: "Velocity (release_speed)",
              def: "Speed at release, mph. League avg FF 94.5 · SI 93.8 · FC 89.7 · SL 86.1 · CH 85.8 · CU 79.6",
              read: [
                "Relative to the pitch type. Weighed with movement and release, so a hard pitch with ordinary shape gains less than velocity alone suggests.",
                "Breaking balls trade velocity for movement; hard sliders and cutter-types often split + velocity / − movement. Read the two together.",
                "Release velocity, not perceived velocity — that lands under extension.",
              ],
            },
            {
              name: "Velo gap to primary fastball (velo_diff)",
              def: "This pitch's velocity − primary fastball average (most-thrown of FF/SI/FC, same regular season), mph. ~0 for the fastball itself",
              read: [
                "Timing disruption on offspeed. Too small: hit on fastball timing. Too large: velocity gives the pitch away. Pair with movement separation (IVB and horizontal gaps).",
                "Anchored to the pitcher's own fastball: an 86 mph changeup grades differently off a 97 mph arm than off a 92 mph arm.",
                "In a season in progress, a shifting fastball average changes this value retroactively.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "Induced vertical break, IVB (pfx_z)",
              def: "Vertical movement from spin, gravity removed, in. + = less drop. League avg FF 15.8 · SI 7.4 · CH 4.6 · SL 1.9 · CU −9.9",
              read: [
                "Read against arm angle. High IVB comes easier from higher slots, so high IVB from a lower slot is rarer.",
                "Four-seamers: more IVB leans toward whiffs and fly balls, but overlaps with approach angle — high release and short extension still bring it in steep.",
                "Sinkers, changeups, splitters, curveballs: usually less IVB (more drop) is better. Direction flips by pitch type.",
              ],
            },
            {
              name: "IVB gap to primary fastball (ivb_diff)",
              def: "This pitch's IVB − primary fastball average IVB, in",
              read: [
                "Vertical separation. For splitters and curveballs that start on a fastball line and break down, a better read than raw IVB.",
                "More four-seam IVB means more separation for the same changeup — graded in the context of the repertoire.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "Horizontal break (pfx_x)",
              def: "Horizontal movement from spin, in. + = glove side, − = arm side (RHP view). League avg FF −7.8 · SI −15.2 · CH −14.3 · FC +2.1 · SL +4.5 · ST +13.7",
              read: [
                "Good direction depends on the pitch: arm side (−) for sinkers and changeups, glove side (+) for sweepers and sliders. Four-seamers lean on IVB; too much arm-side run drifts toward a sinker shape.",
                "Lower slots produce more arm-side run, so the same run from over the top is more unusual.",
              ],
            },
            {
              name: "Horizontal gap to primary fastball (hb_diff)",
              def: "This pitch's horizontal break − primary fastball average horizontal break, in",
              read: [
                "Horizontal separation. Larger is better for sweepers and sliders; changeups work best staying with the fastball horizontally and splitting vertically. Read with the IVB gap in 2-D.",
                "Sinker-primary pitchers' reference sits far to the arm side, so their sliders get a larger gap automatically.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "HAVAA, height-adjusted VAA (vaa_aa)",
              def: "Residual of VAA − (a + b·plate_z) by pitch type, °. + = flatter than average for the type at that height, − = steeper. Raw VAA league avg FF −4.8 · SI −5.9 · SL −7.5 · CU −9.5. Height used only for the adjustment, not as an input",
              read: [
                "The key read for four-seamers: flatter fastballs up in the zone ride over the bat path. Raw VAA flattens just from throwing higher, so the adjusted value isolates the pitcher's own flatness.",
                "A product of low release, long extension, high IVB and velocity, so it shares credit with the vertical movement and release factors. A large + here alone may be credit pooled from those.",
                "Breaking and offspeed pitches can learn a different direction — check the sign on the By pitch page.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "Release height (release_pos_z)",
              def: "Height above the ground at release, ft. League avg FF 5.8",
              read: [
                "At the same IVB, lower release = flatter approach; part of that is carried by HAVAA.",
                "Depends on height and delivery; read with arm angle. Low for the pitcher's size is the signal.",
              ],
            },
            {
              name: "Release side (release_pos_x)",
              def: "Horizontal position at release, ft. + = 1B side (RHP view). RHPs usually negative (3B side); larger magnitude = wider release",
              read: [
                "Wider release creates angle, especially sweepers to same-handed hitters. Batter hand isn't an input, so it shows only as an average over both sides.",
              ],
            },
            {
              name: "Arm angle (arm_angle)",
              def: "Savant arm angle, °. 0 = flat sidearm, 90 = straight over the top. League avg FF 39.8 · SI 32.5",
              read: [
                "Mostly a reference point: does this movement come from this slot? Movement beyond what the slot implies (high IVB from a low slot, big arm-side run from a high slot) is a high-grade pattern.",
                "Extreme slots have small samples; contributions can be unstable.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "Extension (release_extension)",
              def: "Distance from the rubber to release, ft. League avg FF 6.5",
              read: [
                "Longer = closer release, less reaction time (higher perceived velo), flatter approach. Velocity only sees release speed, so perceived-velo differences land here.",
                "Small contribution league-wide; large values usually mean extension near the tails.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "Spin rate (release_spin_rate)",
              def: "Revolutions per minute. League avg FF 2,323 · SL 2,432 · ST 2,595 · CU 2,594 · CH 1,790 · FS 1,344",
              read: [
                "No spin-efficiency input, and most of spin's effect is already in movement. What's left is closer to how much spin it took to make that movement.",
                "Rises with velocity; spin per mph (Bauer Units) is the better view.",
                "Splitters and changeups: low spin ties to drop, so higher isn't better.",
              ],
            },
            {
              name: "Spin axis (spin_axis)",
              def: "Savant spin axis, °. LHP mirrored as 360 − value. 180 = pure backspin, 0/360 = pure topspin, ~90 = glove-side sidespin. League avg FF 215 · SI 226 · CH 241 · SL 117 · ST 64 · CU 43",
              read: [
                "Observed (Hawk-Eye) axis. No separate seam-shifted-wake input, but with axis and actual movement both in, the model can pick up the mismatch indirectly.",
                "Four-seamers: nearer 180 = more IVB, toward 240 = more arm-side run. Overlaps with movement; read together.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "Throwing hand (p_throws)",
              def: "L / R. Horizontal components mirrored to RHP view before input",
              read: [
                "Only the average L/R difference left after mirroring. No batter hand input, so no platoon effect.",
                "Pitch type dropped in v4: graded by flight, not label. Read borderline pitches (cutter/slider, slider/sweeper) by their physics.",
              ],
            },
          ],
        },
      ],
    },
  },
};
