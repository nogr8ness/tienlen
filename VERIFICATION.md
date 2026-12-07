# Verification

## Terminal human-player add-on (December 6, 2026)

`python -m unittest discover -v` passed all **74 tests**, including five new
human-interface tests. These cover invalid input, private-hand isolation,
bomb declines versus passes, quitting/EOF/interrupts, complete CLI games, and
identical automated results with and without the public-event display wrapper.
The existing rules, simulation, neural evaluation, and checkpoint-resume tests
also passed. A scripted human-versus-neural CLI game using the existing
`runs/mc_seed42/latest.pt` checkpoint completed with invariants enabled.

The add-on changes CLI dispatch and adds `tienlen/human.py`; the game rules,
automated runner, baseline strategies, neural encoder, and training code are
unchanged by this addition. Human games support one human seat and reject
privileged `--show-hands`; automated evaluation does not accept human players.

Verified December 1, 2026 using Python 3.12.16. The project requires Python
3.10+ but was not separately executed on every supported interpreter version.

## Automated suite

```bash
python -m unittest discover -v
```

**61 tests passed.** Full output: `verification/test_output.txt`.

Coverage includes:

- All 52 card encodings and parsing round trips, invalid/duplicate cards,
  rank/suit ordering, and invalid configurations.
- All six combination types, suit tie-breaking, equal-length comparison,
  illegal sequences, every bomb threshold, and ordinary comparison after bombs.
- An independent exhaustive subset oracle against the structural combination
  generator: 64 hands, including a 17-card consecutive-pair hand and all suit
  choices in three complete adjacent ranks. No missing/extra combinations.
- First-hand singleton opening, subsequent-hand leader/dealer, reproducible
  deals, undealt-card handling, passing, returning around the table, and piles
  won by players who have already finished.
- Clockwise interrupts, passed players bombing and rejoining the same pile,
  preserving pass status on a declined window, cancelling remaining windows,
  renewed windows after higher 2s, and final-card elimination.
- Immutable observations, hidden-card isolation, no eligibility leak from
  skipping players without bombs, and atomic rejection of illegal moves.
- Agent decisions, terminal rewards, continuing from manual steps, evaluation
  seat mapping/accounting, CLI output, and JSON output.
- **240 seeded full-game integration cases**, with invariants after every
  decision. These cover 2/3/4 players, 13- and 17-card standard deals, custom
  1- and 26-card deals, and alternate interrupt/pass settings.

Also executed:

```bash
python -m compileall -q tienlen tests examples
python -m examples.play_game
python -m tienlen play --players 4 --seed 42 --trace --check
```

The public trace is included as `verification/example_trace.txt`.

## Additional 5,000-hand check

One thousand independent hands per row, seed 42, cyclic seat rotation, and
invariants enabled after every decision. The heuristic identity faced random
opponents in the first four rows. These are measured baseline results, not
training results or a proof of strategic strength.

| Players | Cards each | First agent | First-place rate | Avoid-last rate |
| --- | --- | --- | --- | --- |
| 2 | 13 | Heuristic | 84.0% | 84.0% |
| 3 | 13 | Heuristic | 68.5% | 88.6% |
| 3 | 17 | Heuristic | 68.7% | 88.0% |
| 4 | 13 | Heuristic | 59.1% | 91.6% |
| 4 | 13 | Random (all-random lineup) | 26.1% | 76.3% |

In the all-random check, each identity avoided last in 73.7%–76.3% of hands,
consistent with the 75% symmetry reference. No failures of card conservation,
turn consistency, elimination, or payoff accounting occurred in these runs.

Machine-readable results: `verification/baseline_results.json`.

To reproduce the same evaluation settings:

```bash
python -m examples.verify_baselines --games 1000 --seed 42 --output baseline_results.json
```

The stored timings are machine-dependent. Empirical win/avoid-last rates are
not enforced as unit-test thresholds. Future ML comparisons should use fresh
deals, multiple training/evaluation seeds, and uncertainty estimates.

## Limits

Tests exercise specified rules and the conventions in `RULES.md`; they cannot
prove that every imaginable history is correct. No graphical interface,
doubled-deck game, or alternate VC rules were implemented or tested.
The RL implementation below is functional, but a completed empirical RL study
still requires substantial training and held-out comparisons.

## Optional neural / Monte Carlo layer

Verified December 1, 2026 with Python 3.13 and CPU PyTorch 2.15.0+cpu.
The original game, rules, observations, and baseline implementations were not
modified. `python -m unittest discover -v` passed **64 tests**, comprising the
original 61 and three optional RL tests. The RL tests skip when PyTorch is absent.

New checks cover legal policy actions across complete games and bomb interrupts,
feature dimensions, actual parameter updates, checkpoint loading, exact equality
between four uninterrupted episodes and two episodes plus two resumed episodes,
and evaluation placement/payoff/interval accounting across all nine matchups.
`python -m compileall -q tienlen tests examples` also passed.

Executed end-to-end commands:

```bash
python -m tienlen.rl train --episodes 8 --checkpoint-every 4 --output runs/smoke --check
python -m tienlen.rl evaluate runs/smoke/latest.pt --games 4 --seed 1000000 --json verification/rl_smoke_evaluation.json --check
```

The run produced checkpoints at episodes 4 and 8 and a `latest.pt`, plus training
logs. Evaluation completed 36 hands (four per matchup), with invariants enabled.
Results are in `verification/rl_smoke_evaluation.json`. Eight training episodes
are a functionality check only; these results do not establish improvement over
either baseline. No long training experiment or hyperparameter search has been
performed as part of this verification.
