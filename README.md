# Can You Spot a Loaded Die?

MATH UN2015, Fall 2026. CourseWorks Group 35, Direction 4.

## Reproduce the final experiment

Use Python 3.10 or newer. No third-party Python packages or external datasets are required. Run these commands in a directory containing `simulate.py`:

```sh
python3 simulate.py --check-only
python3 simulate.py --games 10 --rolls 30 --batches 2
python3 simulate.py > results.json
```

The first command runs known-answer checks. The second is a small smoke test (some rates may be unavailable in such short games). The last command reproduces the default experiment: 1,000 independent games of 1,000 rolls at each true switching scale (0.5, 1, 2), split into five separately seeded batches per scale. The true states are retained for scoring, not supplied to the classifier. Matched and fixed rules are evaluated on identical games.

Starting from base seed `20261203`, the batch seed is the base seed plus `1000 * int(10 * true_scale)` plus the batch index (0 through 4). The final threshold experiment scores the matched posterior on the same slow-switching games at cutoffs 0.30, 0.50, and 0.70; the cutoff does not affect the generated faces or posterior itself.

### Output

`results.json` contains:

- `experiment`: seed and simulation dimensions.
- `settings`: pooled roll and episode statistics for each switching scale and rule. `baseline` means the fixed-assumption rule; `roll_only` is the six-only rule. `threshold_sensitivity` in the slow setting contains the three matched-threshold results.
- `miss_by_length`: counts of completed episodes and the fraction missed in the 1–3, 4–7, and 8+ roll bands.
- `paired_accuracy_95_interval`: matched-minus-fixed accuracy differences estimated using complete games as independent units, not individual rolls. All five batch differences are also included.
- `timeline`: the first 80 rolls of the first fast-switching game; Figure 2 uses rolls 17–71 of this preselected game.
- `fast_misses_at_slow_lengths`: fast matched miss rates reweighted by the slow-game proportions in each of the three duration bands.

Rates are fractions, not percentages; delay is measured in additional rolls and excludes missed episodes. Missing denominators are represented by JSON null. The episode definition counts a flag already active at onset as zero delay and excludes episodes touching the first or last roll. Roll-level metrics include all rolls.

For an additional check of the default output, run `python3 verify_results.py` after generating `results.json`. It reuses the seeded games but calculates the posterior as a scalar and independently tallies confusion counts and episode runs; it checks all reported rules, episode-length bands, and paired accuracy intervals against the stored JSON.

The deterministic checks cover valid probabilities, hand-calculated posteriors, direct path enumeration, equal likelihoods, episode boundaries, and threshold scoring. The full simulation additionally checks agreement of matched and fixed posteriors at scale 1 and nested flag/episode counts across thresholds.

## Rebuild the report (full source folder)

If you have the full LaTeX source folder, run:

```sh
make check
make data
make pdf
```

Use a TeX Live installation with pdfLaTeX, latexmk, PGFPlots, and the article packages listed in `Group35_Final_Report.tex`. `make data` regenerates the JSON, table, and chart inputs with the default experiment. `make pdf` builds the PDF from those files. For Overleaf, upload the source folder, choose pdfLaTeX, and set `Group35_Final_Report.tex` as the main file. The supplied generated inputs are sufficient to compile without running Python.

## Extract supporting materials from the PDF

The final PDF embeds `simulate.py`, this README, `results.json`, `report_data.py`, and `verify_results.py`. Save them using a PDF reader's attachments panel or run:

```sh
pdfdetach -saveall Group35_Final_Report.pdf
```

The attachments contain the exact simulation, instructions, and numeric results for this report. The three main Python commands above reproduce the experiment without the LaTeX source folder; `verify_results.py` provides a separate check.
