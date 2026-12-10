"""Simulate and check the two-die classification experiment (Python 3.10+)."""

import argparse
from fractions import Fraction
from itertools import product
import json
from math import isclose, sqrt
from random import Random
from statistics import mean, stdev


FAIR, LOADED = 0, 1
PRIOR = (2 / 3, 1 / 3)
SCALES = (0.5, 1.0, 2.0)
EMISSIONS = {
    face: (1 / 6, 1 / 2 if face == 6 else 1 / 10) for face in range(1, 7)
}
DEFAULT_SEED = 20261203
LENGTH_BANDS = ("1–3", "4–7", "8+")
THRESHOLD_SCALE = 0.5
THRESHOLDS = (0.3, 0.5, 0.7)


def transition(scale):
    a = 0.05 * scale
    b = 0.10 * scale
    return ((1 - a, a), (b, 1 - b))


def generate_game(rng, scale, rolls):
    """Return states and faces. Each face uses the state before any next switch."""
    states, faces = [], []
    matrix = transition(scale)
    state = LOADED if rng.random() < PRIOR[LOADED] else FAIR
    for index in range(rolls):
        states.append(state)
        if state == LOADED:
            faces.append(6 if rng.random() < 0.5 else rng.randint(1, 5))
        else:
            faces.append(rng.randint(1, 6))
        if index + 1 < rolls:
            state = LOADED if rng.random() < matrix[state][LOADED] else FAIR
    return states, faces


def infer_loaded(faces, scale, emissions=EMISSIONS):
    """Return P(loaded at t | faces through t) for each roll."""
    matrix = transition(scale)
    fair, loaded = PRIOR
    posteriors = []
    for index, face in enumerate(faces):
        if index > 0:
            fair, loaded = (
                matrix[FAIR][FAIR] * fair + matrix[LOADED][FAIR] * loaded,
                matrix[FAIR][LOADED] * fair + matrix[LOADED][LOADED] * loaded,
            )
        likelihood_fair, likelihood_loaded = emissions[face]
        fair *= likelihood_fair
        loaded *= likelihood_loaded
        total = fair + loaded
        fair /= total
        loaded /= total
        assert fair >= 0 and loaded >= 0 and isclose(fair + loaded, 1, rel_tol=1e-12)
        posteriors.append(loaded)
    return posteriors


def full_episodes(states):
    """Yield [start, stop) for loaded episodes bounded by fair rolls."""
    start = 0 if states[0] == LOADED else None
    for index in range(1, len(states)):
        if states[index] == LOADED:
            if start is None:
                start = index
        elif start is not None:
            if start > 0:
                yield start, index
            start = None


def classify(posteriors, threshold=0.5):
    """Flag loaded only when the posterior strictly exceeds the cutoff."""
    return [probability > threshold for probability in posteriors]


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def reweight_misses(reference, measured):
    """Apply the measured miss rates to the reference episode-length mix."""
    total = reference["complete_episodes"]
    weighted_misses = 0
    for band, entry in reference["miss_by_length"].items():
        if not entry["episodes"]:
            continue
        rate = measured["miss_by_length"][band]["miss_rate"]
        if rate is None:
            return None
        weighted_misses += entry["episodes"] * rate
    return divide(weighted_misses, total)


class Scores:
    def __init__(self):
        self.true_loaded = 0
        self.true_fair = 0
        self.detected_rolls = 0
        self.false_alarms = 0
        self.delay_sum = 0
        self.detected_episodes = 0
        self.episodes = 0
        self.length_counts = {band: [0, 0] for band in LENGTH_BANDS}

    def record_game(self, states, predictions, episodes):
        correct = 0
        for state, prediction in zip(states, predictions):
            self.true_loaded += state == LOADED
            self.true_fair += state == FAIR
            self.detected_rolls += state == LOADED and prediction
            self.false_alarms += state == FAIR and prediction
            correct += state == prediction
        for start, stop in episodes:
            length = stop - start
            band = "1–3" if length <= 3 else "4–7" if length <= 7 else "8+"
            self.episodes += 1
            self.length_counts[band][0] += 1
            for index in range(start, stop):
                if predictions[index]:
                    self.detected_episodes += 1
                    self.delay_sum += index - start
                    break
            else:
                self.length_counts[band][1] += 1
        return correct / len(states)

    def summary(self):
        return {
            "accuracy": divide(
                self.true_fair - self.false_alarms + self.detected_rolls,
                self.true_fair + self.true_loaded,
            ),
            "loaded_recall": divide(self.detected_rolls, self.true_loaded),
            "fair_false_alarm": divide(self.false_alarms, self.true_fair),
            "delay_detected": divide(self.delay_sum, self.detected_episodes),
            "miss_rate": divide(self.episodes - self.detected_episodes, self.episodes),
            "detected_episodes": self.detected_episodes,
            "complete_episodes": self.episodes,
            "loaded_fraction": divide(self.true_loaded, self.true_fair + self.true_loaded),
            "miss_by_length": {
                band: {
                    "episodes": count,
                    "miss_rate": divide(missed, count),
                }
                for band, (count, missed) in self.length_counts.items()
            },
        }


def direct_posterior(faces, scale):
    """Check by summing exact likelihoods over all possible short state paths."""
    a = Fraction(1, 20) * scale
    b = Fraction(1, 10) * scale
    probabilities = ((1 - a, a), (b, 1 - b))
    prior = (Fraction(2, 3), Fraction(1, 3))
    path_masses = [Fraction(0), Fraction(0)]
    for path in product((FAIR, LOADED), repeat=len(faces)):
        mass = prior[path[0]]
        for index, (face, state) in enumerate(zip(faces, path)):
            if index > 0:
                mass *= probabilities[path[index - 1]][state]
            if state == FAIR:
                mass *= Fraction(1, 6)
            else:
                mass *= Fraction(1, 2) if face == 6 else Fraction(1, 10)
        path_masses[path[-1]] += mass
    return path_masses[LOADED] / sum(path_masses)


def run_checks():
    assert isclose(sum(PRIOR), 1)
    for state in (FAIR, LOADED):
        likelihoods = [pair[state] for pair in EMISSIONS.values()]
        assert all(0 <= value <= 1 for value in likelihoods)
        assert isclose(sum(likelihoods), 1)
    assert isclose(infer_loaded([6], 1)[-1], 3 / 5)
    assert isclose(infer_loaded([6, 6], 1)[-1], 42 / 53)
    assert isclose(infer_loaded([6, 2], 1)[-1], 42 / 97)
    for threshold in THRESHOLDS:
        assert classify([threshold - 0.01, threshold, threshold + 0.01],
                        threshold) == [False, False, True]

    equal_emissions = {face: (1 / 6, 1 / 6) for face in EMISSIONS}
    for scale in SCALES:
        matrix = transition(scale)
        assert all(isclose(sum(row), 1) for row in matrix)
        assert all(0 <= value <= 1 for row in matrix for value in row)
        unchanged = infer_loaded([6, 2, 5, 6, 6], scale, equal_emissions)
        assert all(isclose(value, 1 / 3) for value in unchanged)
        for count in range(1, 5):
            for faces in product((2, 6), repeat=count):
                posterior = infer_loaded(faces, scale)[-1]
                exact = direct_posterior(faces, Fraction(scale))
                assert 0 <= posterior <= 1
                assert isclose(posterior, exact, rel_tol=1e-12)

    # A concrete history in which the mismatched rule flags a short
    # episode while the matched slow rule does not.
    example = [2] * 6 + [6] * 2
    for scale, expected in ((0.5, [False, False]), (1, [False, True])):
        beliefs = infer_loaded(example, scale)
        assert classify(beliefs[-2:]) == expected
        assert isclose(beliefs[-1], direct_posterior(example, Fraction(scale)))

    states = [LOADED, FAIR, LOADED, LOADED, FAIR, LOADED, FAIR, LOADED]
    episodes = list(full_episodes(states))
    assert episodes == [(2, 4), (5, 6)]
    scores = Scores()
    predictions = [True, True, False, True, False, False, False, True]
    assert scores.record_game(states, predictions, episodes) == 5 / 8
    assert scores.summary()["miss_rate"] == 1 / 2
    assert scores.summary()["delay_detected"] == 1
    assert scores.summary()["fair_false_alarm"] == 1 / 3
    assert scores.summary()["loaded_recall"] == 3 / 5
    immediate = Scores()
    immediate.record_game(
        [FAIR, LOADED, FAIR], [True, True, False], [(1, 2)]
    )
    assert immediate.summary()["delay_detected"] == 0
    # A higher cutoff can turn immediate hits into later hits or misses,
    # without changing the underlying posterior sequence.
    states = [FAIR, LOADED, LOADED, FAIR, LOADED, FAIR]
    posteriors = [0.4, 0.6, 0.8, 0.2, 0.4, 0.2]
    episodes = list(full_episodes(states))
    expected = [(0, 0, 1 / 3), (1 / 2, 0, 0), (1 / 2, 1, 0)]
    for threshold, (miss, delay, false_alarm) in zip(THRESHOLDS, expected):
        scores = Scores()
        scores.record_game(states, classify(posteriors, threshold), episodes)
        summary = scores.summary()
        assert summary["miss_rate"] == miss
        assert summary["delay_detected"] == delay
        assert summary["fair_false_alarm"] == false_alarm


def run_experiment(games, rolls, batches, seed):
    results = []
    timeline = None
    for scale in SCALES:
        matched, baseline, roll_only = Scores(), Scores(), Scores()
        # Reuse the slow matched posterior and its 0.5 scores. No new games
        # or changes to the filter are needed for the threshold comparison.
        threshold_scores = (
            {tau: matched if tau == 0.5 else Scores() for tau in THRESHOLDS}
            if scale == THRESHOLD_SCALE else {}
        )
        paired_differences, batch_differences = [], []
        for batch in range(batches):
            batch_seed = seed + int(10 * scale) * 1000 + batch
            rng = Random(batch_seed)
            differences = []
            for game in range(games // batches):
                states, faces = generate_game(rng, scale, rolls)
                episodes = list(full_episodes(states))
                matched_prob = infer_loaded(faces, scale)
                baseline_prob = infer_loaded(faces, 1)
                if scale == 1:
                    assert matched_prob == baseline_prob
                matched_acc = matched.record_game(
                    states, classify(matched_prob), episodes
                )
                baseline_acc = baseline.record_game(
                    states, classify(baseline_prob), episodes
                )
                for tau, scores in threshold_scores.items():
                    if tau != 0.5:
                        scores.record_game(states, classify(matched_prob, tau), episodes)
                roll_only.record_game(states, [face == 6 for face in faces], episodes)
                differences.append(matched_acc - baseline_acc)

                if scale == 2 and batch == 0 and game == 0:
                    # This game is fixed by its position, with no search for favorable rolls.
                    timeline = {
                        "true_scale": scale,
                        "batch_seed": batch_seed,
                        "states": states[:80],
                        "faces": faces[:80],
                        "matched": matched_prob[:80],
                        "baseline": baseline_prob[:80],
                    }
            paired_differences.extend(differences)
            batch_differences.append(mean(differences))

        difference = mean(paired_differences)
        se = stdev(paired_differences) / sqrt(games) if games > 1 else None
        roll_only_scores = roll_only.summary()
        results.append(
            {
                "true_scale": scale,
                "matched": matched.summary(),
                "baseline": baseline.summary(),
                "roll_only": roll_only_scores,
                "always_fair": {
                    "accuracy": matched.true_fair / (matched.true_loaded + matched.true_fair),
                    "loaded_recall": divide(0, matched.true_loaded),
                    "fair_false_alarm": divide(0, matched.true_fair),
                    "delay_detected": None,
                    "miss_rate": divide(matched.episodes, matched.episodes),
                },
                "six_fraction_by_state": [
                    roll_only_scores["fair_false_alarm"], roll_only_scores["loaded_recall"]
                ],
                "paired_accuracy_difference": difference,
                "paired_accuracy_se": se,
                "paired_accuracy_95_interval": (
                    [difference - 1.96 * se, difference + 1.96 * se]
                    if se is not None else None
                ),
                "paired_accuracy_by_batch": batch_differences,
            }
        )
        if threshold_scores:
            low, middle, high = threshold_scores.values()
            assert low.false_alarms >= middle.false_alarms >= high.false_alarms
            assert low.detected_rolls >= middle.detected_rolls >= high.detected_rolls
            assert low.detected_episodes >= middle.detected_episodes >= high.detected_episodes
            assert low.episodes == middle.episodes == high.episodes
            results[-1]["threshold_sensitivity"] = [
                {"threshold": tau, **scores.summary()}
                for tau, scores in threshold_scores.items()
            ]
    return {
        "settings": results,
        "timeline": timeline,
        "fast_misses_at_slow_lengths": reweight_misses(
            results[0]["matched"], results[-1]["matched"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1000, help="games per true scale")
    parser.add_argument("--rolls", type=int, default=1000, help="rolls per game")
    parser.add_argument("--batches", type=int, default=5, help="batches per true scale")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="base random seed")
    parser.add_argument("--check-only", action="store_true", help="skip simulation")
    args = parser.parse_args()
    if args.games < 1 or args.rolls < 1 or args.batches < 1 or args.games % args.batches:
        parser.error("use positive counts and a number of games divisible by batches")
    run_checks()
    if args.check_only:
        print("All known-answer checks passed.")
        return
    output = run_experiment(args.games, args.rolls, args.batches, args.seed)
    output["experiment"] = {
        "games_per_scale": args.games,
        "rolls_per_game": args.rolls,
        "batches_per_scale": args.batches,
        "seed": args.seed,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
