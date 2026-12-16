Research

Two Ways to Win: Separating Whiff Stuff from Contact Stuff with an Interpretable Neural Network

Stuff models grade the ball, not the location. This one also tells you how a pitch wins, by missing bats or by keeping contact weak, split exactly for every pitch thrown since 2024.

Yongwon Choi · Published December 17, 2026 · Stuff Lab live since October 3, 2026

Key findings
In 2026, a season the model never saw, CHIN's average grade by pitcher and pitch type ranks pitches by whiff rate better (Spearman ρ 0.768) than the two other models running on this site, LightGBM (0.748) and HOF-Net-R (0.732). The gap holds when pitchers are resampled.
The same pitch keeps nearly the same grade from one season to the next (r = 0.95 from 2024 to 2025), and it predicts next season's whiff rate about as well as this season's whiff rate does (0.816 vs. 0.805; 0.791 vs. 0.803).
Every grade splits exactly, with no approximation, into a whiff path and a weak-contact path. The whiff path tracks actual whiff rate closely (ρ 0.86); the contact path tracks xwOBA on contact more loosely (ρ -0.34).
Sinkers grade lowest (39.7 on average). They lose 9.7 points on the whiff path and earn almost nothing back on the contact path. That is the model's biggest weakness.
The question

Stuff models such as Stuff+ and tjStuff+ grade a pitch from its physical traits alone: velocity, movement, release and extension. Location, count and the hitter are left out on purpose, so the grade measures the ball rather than how it was used. Stuff Lab uses the same definition.

A single number hides something pitchers and coaches care about. Two sliders can both grade 65, one because hitters miss it and the other because they hit it weakly. Most stuff models are gradient-boosted trees or neural networks, and their explanations are approximations added afterward, such as SHAP values.

This piece asks a simple question. Can a stuff model be as accurate as a black box and still say exactly why a pitch grades the way it does, including whether it wins with whiffs or with weak contact?

Data

Pitch-level Statcast data from Baseball Savant (via pybaseball), regular season only: 626,000 graded pitches in 2024, 630,717 in 2025 and 613,643 in 2026. The model was trained on the 2025 regular season through August 28 and checked on the final month. The 2024 and 2026 seasons were never used in training, so every 2024 and 2026 number below is out of sample. Pitches far outside the zone ("waste" pitches) and hit-by-pitches are not graded.

Method in four steps
1
Batted-ball value. A random forest turns exit velocity, launch angle, spray angle and attack angle into the probability of an out, single, double or triple, or home run.
2
Contact-quality score. Expected bases are mapped to a 0–1 score. A whiff scores 0. Called strikes are dropped from training because they depend on location.
3
Stuff model (CHIN). Predicts that score from pitch physics only: velocity, movement, release point, extension, spin, arm angle, approach angle adjusted for release height, and differences from the pitcher's primary fastball. Left-handers' horizontal values are mirrored.
4
20–80 scale. Predictions are flipped (lower contact quality is better), converted to normal quantiles of the training distribution and reported as 50 + 10z. 50 is a league-average pitch and 10 points is one standard deviation.
CHIN in plain words

CHIN (Contextual Higher-order Interaction Network) is built like a scoring sheet. Each factor group, such as velocity or vertical movement, gets its own learned curve. On top of that, a short list of two- and three-factor combinations gets curves of their own, so the model can learn that the same velocity is worth more when it comes with ride.

It has two heads. One predicts the chance of a whiff; the other predicts how hard the ball is hit when it is put in play. The prediction is the product of the two. Because each head is a plain sum of curves, any grade can be split back into its parts with no approximation: by factor, by combination and by path (whiff versus weak contact). In tests the parts add back up to the prediction within 1e-8.

Prediction = (1 − P(whiff)) × E[contact quality | ball in play]

Both parts are sums of single-factor and factor-combination curves, so every grade splits exactly by factor and by path.
Validation

The three models below all run on Stuff Lab and share the same inputs, training window and 20–80 scale: CHIN (the default since December 2026), a LightGBM model (the reference model) and HOF-Net-R, an attention-based neural network. The first test is the standard one for stuff models. Do pitch types with better grades get more whiffs and weaker contact?

Model	ρ with whiff%	ρ with xwOBAcon
CHIN (default)	0.768	-0.150
LightGBM	0.748	-0.184
HOF-Net-R	0.732	-0.193
2026 regular season, out of sample. 1,991 pitcher-pitch types with 100+ pitches; Spearman rank correlation of the average grade with whiff% (whiffs per swing) and with xwOBA on contact (negative is good). Difference in whiff% ρ: CHIN − LightGBM = +0.020 (95% interval 0.006 to 0.032); CHIN − HOF-Net-R = +0.035 (0.021 to 0.049). Intervals come from 1,000 bootstrap resamples of pitchers.

A useful stuff grade should also be stable, and it should tell you something about next season. For each pitcher-pitch type with 100+ pitches in both seasons, we compare the grade with the same pitch's whiff rate.

	Grade r, 24→25	Grade r, 25→26	ρ with next whiff%, 24→25	ρ with next whiff%, 25→26
CHIN (default)	0.952	0.942	0.816	0.791
LightGBM	0.940	0.933	0.760	0.772
HOF-Net-R	0.937	0.931	0.741	0.758
Whiff% itself	0.794	0.801	0.805	0.803
1,181 and 1,230 pitcher-pitch types. "Grade r" is the Pearson correlation of the same pitch's average grade (or whiff%) in consecutive seasons. "Next whiff%" is the Spearman correlation with the following season's whiff%. The 2025 grades come from the training season, so the 2025→2026 test uses in-sample inputs to predict an out-of-sample outcome.

Split the 2026 season in half by alternating each pitcher's appearances and the two halves agree almost perfectly on stuff (r = 0.97 after removing pitch-type averages, 1,864 pitcher-pitch types). Stuff reaches a reliability of 0.5 after about 5 pitches; whiff rate needs about 89 swings (r = 0.48 on the same basis). A stuff grade can judge a pitch long before the results do.

2026 findings: two ways to win

Splitting each grade into its two paths gives a scouting read that a single number cannot. Across 655 pitcher-pitch types with 300+ pitches in 2026, the whiff path lines up closely with actual whiff rate (ρ 0.86). The weak-contact path lines up with xwOBA on contact (ρ -0.34), but less tightly. Contact quality is noisier and depends more on location, which the model leaves out by design.

Best whiff path, 2026

Pitcher-pitch types with 300+ graded pitches. Path values are Stuff points above or below the baseline grade.

Pitch	Stuff	Whiff path	Contact path	Whiff%
Nolan McLean · Curveball	71.0	+26.3	−4.7	34.8%
Max Meyer · Slider	70.5	+24.8	−3.7	36.6%
Max Meyer · Sweeper	69.5	+22.9	−2.8	34.1%
Logan Gilbert · Splitter	73.9	+21.4	+3.1	41.1%
Erik Miller · Slider	71.7	+21.3	+0.9	52.2%
Andrew Alvarez · Slider	70.1	+20.8	−0.1	35.4%
Mason Miller · Slider	72.9	+19.9	+3.5	55.1%
Jeff Hoffman · Slider	68.4	+18.8	+0.1	47.5%
Dustin May · Sweeper	64.1	+17.0	−2.4	27.2%
José Soriano · Knuckle curve	67.5	+16.7	+1.4	40.4%
Best weak-contact path, 2026

Pitcher-pitch types with 300+ graded pitches. Path values are Stuff points above or below the baseline grade.

Pitch	Stuff	Whiff path	Contact path	xwOBAcon
Chris Bassitt · Curveball	68.9	+11.2	+8.3	.311
Trey Yesavage · Splitter	73.8	+16.4	+8.0	.309
Trevor Rogers · Sweeper	63.9	+7.4	+7.1	.295
Matthew Liberatore · Curveball	69.7	+13.4	+6.8	.450
Tanner Bibee · Sinker	47.5	−8.5	+6.6	.379
Michael Wacha · Changeup	63.6	+7.7	+6.5	.271
Landen Roupp · Curveball	64.7	+9.2	+6.0	.319
Freddy Peralta · Changeup	60.5	+5.2	+5.9	.306
Taylor Rogers · Sweeper	61.0	+6.3	+5.3	.296
Sean Newcomb · Slurve	68.4	+13.8	+5.1	.340

The whiff list is mostly sliders, sweepers and curveballs, as expected. The contact list is more mixed and includes pitches with only ordinary whiff rates. That is the point of the split: these pitches win by staying off the barrel rather than by missing the bat.

Which combinations matter

CHIN learns only the combination curves it needs. Ranked by their average absolute effect on a 2026 grade, the biggest is velocity with vertical movement: the same velocity is worth more or less depending on how much the pitch rides or sinks.

Factor combination	Avg |effect| (Stuff pts)
Velocity × Vertical break	2.048
Vertical break × Release point	1.490
Velocity × Horizontal break	1.122
Vertical break × Horizontal break	1.100
Horizontal break × Release point	0.775
Within velocity	0.618
Vertical break × Approach angle	0.547
Velocity × Vertical break × Release point	0.536
2026 regular season, graded pitches. A group listed on its own is the interaction inside that group (for example, velocity with the velocity gap from the primary fastball).
Limitations
Pitch-type bias. Under CHIN, curveballs average 58.4 and sinkers 39.7, compared with 55.2 and 43.2 under LightGBM. Sinkers lose 9.7 points on the whiff path and get almost nothing back on the contact path, so ground-ball sinkers are probably underrated.
Contact quality is the weak side. CHIN's correlation with xwOBA on contact (-0.150) is weaker than LightGBM's (-0.184).
Stuff is not pitch value. Location, sequencing, deception and the count are left out on purpose, so a pitch can grade well and still be used badly.
Measurement changes. In 2026 Statcast moved the reference point for pitch location from the front of home plate to its center, and the top and bottom of the strike zone switched to the fixed, hitter-specific zone used by the automated ball-strike (ABS) system. The grades do not use location as an input, but approach angles and the waste-pitch filter are computed near the plate, so 2026 values may have shifted slightly. A full check is in progress, and the model has not been retrained on 2026 data.
One training season, one seed. The model was trained on a single season (2025) with one random seed. Results for other seasons are out of sample but have not been independently replicated.
Reproduce it

The code is public on GitHub: the four-step pipeline, the CHIN model, the export scripts and the validation script behind every number on this page (experiments/sabr_validation.py). A free GitHub Actions job pulls new Statcast data every day, grades the new pitches and redeploys the site.

Stuff Lab home
Why each pitch grades the way it does
Code on GitHub
Validation script

Cite as

Choi, Yongwon. "Two Ways to Win: Separating Whiff Stuff from Contact Stuff with an Interpretable Neural Network." Stuff Lab, December 17, 2026. https://stuff-lab.vercel.app/research