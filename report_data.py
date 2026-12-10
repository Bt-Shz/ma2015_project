"""Turn the default experiment's JSON output into LaTeX table and plot data."""

from itertools import groupby
import json
from pathlib import Path
import sys

from simulate import LENGTH_BANDS


def write_report_data(experiment, directory):
    settings = experiment["settings"]
    rows = []
    for setting in settings:
        scale = setting["true_scale"]
        for rule, label in (("matched", "Matched"), ("baseline", "Fixed")):
            if scale == 1 and rule == "baseline":
                continue
            scores = setting[rule]
            rates = [
                f"{100 * scores[key]:.2f}"
                for key in ("accuracy", "loaded_recall", "fair_false_alarm", "miss_rate")
            ]
            label = "Matched and fixed" if scale == 1 else label
            fields = [f"{scale:g}", label, *rates, f'{scores["delay_detected"]:.2f}']
            rows.append(" & ".join(fields) + r" \\")
        if scale == 1:
            accuracy = setting["always_fair"]["accuracy"]
            rows.append(rf"1 & Always fair & {100 * accuracy:.2f} & 0.00 & 0.00 & 100.00 & -- \\")
        if scale != settings[-1]["true_scale"]:
            rows.append(r"\addlinespace[3pt]")

    timeline = experiment["timeline"]
    start, stop = 17, 71
    samples = ["roll matched fixed six"]
    for index in range(start - 1, stop):
        six = "0.995" if timeline["faces"][index] == 6 else "nan"
        samples.append(f'{index + 1} {timeline["matched"][index]:.6f} {timeline["baseline"][index]:.6f} {six}')
    (directory / "timeline.dat").write_text("\n".join(samples) + "\n", encoding="ascii")

    bands = []
    for state, group in groupby(range(start, stop + 1), lambda roll: timeline["states"][roll - 1]):
        rolls = list(group)
        if state == 1:
            bands.append(rf"\fill[statebg] (axis cs:{rolls[0] - .5},0) rectangle (axis cs:{rolls[-1] + .5},1.045);")
    threshold_rows = []
    for scores in settings[0]["threshold_sensitivity"]:
        rates = [
            f"{100 * scores[key]:.2f}"
            for key in ("accuracy", "loaded_recall", "fair_false_alarm", "miss_rate")
        ]
        fields = [f'{scores["threshold"]:.2f}', *rates, f'{scores["delay_detected"]:.2f}']
        threshold_rows.append(" & ".join(fields) + r" \\")
    definitions = [
        r"\def\resultMainRows{", *rows, "}",
        r"\def\resultThresholdRows{", *threshold_rows, "}",
        r"\def\resultLoadedBands{", *bands, "}",
    ]
    (directory / "results.tex").write_text("\n".join(definitions) + "\n", encoding="ascii")

    length_rows = ["band slow baseline fast"]
    for index, band in enumerate(LENGTH_BANDS, 1):
        rates = [100 * setting["matched"]["miss_by_length"][band]["miss_rate"] for setting in settings]
        length_rows.append(f"{index} " + " ".join(f"{rate:.4f}" for rate in rates))
    (directory / "episode_lengths.dat").write_text("\n".join(length_rows) + "\n", encoding="ascii")


if __name__ == "__main__":
    write_report_data(json.load(sys.stdin), Path(__file__).resolve().parent)
