# Tiến Lên simulator and baseline opponents

A dependency-free Python simulator for your reinforcement learning project.
It implements the **core single-deck rules** of the linked Wikipedia article,
with the explicitly documented interrupt conventions in [RULES.md](RULES.md).
The simulator has no third-party dependencies. Optional PyTorch modules add a
legal-action-scoring neural policy and Monte Carlo reinforcement learning.

## Quick start

Use **Python 3.10 or newer**. No pip installs are needed. Extract the archive,
open a terminal in the folder containing this README, and run:

```bash
python -m tienlen play --players 2 --seed 42 --check
python -m tienlen play --players 4 --seed 42 --trace
python -m tienlen evaluate --players 2 --games 1000 --seed 42
python -m unittest discover -v
```

On systems where Python is named `python3`, substitute `python3` throughout.
In PowerShell these commands work as written if `python` is on PATH.

The default lineup is one heuristic player and random players in the other
seats. To specify the lineup explicitly:

```bash
python -m tienlen play --players 3 --agents heuristic random heuristic --seed 7
python -m tienlen play --players 3 --cards-per-player 17 --seed 7
python -m tienlen evaluate --players 4 --agents heuristic random random random --games 1000 --json results.json
python -m examples.play_game
python -m examples.verify_baselines --games 1000 --output baseline_results.json
```

Use `--show-hands` with `play` only for privileged debugging. `--trace` prints
public events, including bomb declines, pile clears, and players finishing.
Use `--check` to check card conservation and state consistency after every
decision. Keep Python assertions enabled when doing so (do not use `-O`).

## What is implemented

- Configurable 2-, 3-, and 4-player games and hand size; 13 cards is the default.
- All core combination types, exhaustive legal moves, passing, and bombs.
- Explicit out-of-turn response windows with clockwise priority.
- Finishing order, continuing play after players finish, and terminal payoffs.
- Repeatable deals and separately seeded random opponents.
- Immutable observations containing only a player's own hand and public facts.
- A uniform-random agent and a deterministic heuristic agent.
- Game runner, seat-rotated evaluation, command line interface, and tests.

## Files

| File | Responsibility |
| --- | --- |
| `tienlen/cards.py` | Card IDs, ranking, parsing, immutable card values |
| `tienlen/rules.py` | Combination recognition/generation and comparisons |
| `tienlen/models.py` | Configuration, actions, observations, and events |
| `tienlen/game.py` | Dealing, state transitions, interrupt windows, invariants |
| `tienlen/agents.py` | Random and heuristic baseline opponents |
| `tienlen/simulation.py` | Complete games and reproducible evaluation |
| `tienlen/__main__.py` | Command line interface |
| `examples/play_game.py` | Minimal example including a subsequent hand |
| `tests/` | Rule, transition, agent, CLI, and randomized integration tests |
| `RULES.md` | Exact rule scope and ambiguity resolutions |
| `VERIFICATION.md` | Executed checks and measured example results |

## Python API

```python
from tienlen import Game, GameConfig, HeuristicAgent, RandomAgent, run_game

game = Game(GameConfig(num_players=4, check_invariants=True), seed=42)
agents = [HeuristicAgent(), RandomAgent(1), RandomAgent(2), RandomAgent(3)]
result = run_game(game, agents)
print(result.finish_order)  # Seat IDs, from first out to last.
print(result.payoffs)       # Payoffs in seat order, not placement order.
```

For a custom policy, replace the automatic runner with:

```python
game = Game(seed=42)
agents = [HeuristicAgent(), RandomAgent(1)]
while not game.is_terminal():
    observation = game.observe()
    action = agents[observation.player_id].act(observation)
    transition = game.step(action, player_id=observation.player_id)
    # transition.observation belongs to the NEXT decision maker, not
    # necessarily to the same player. It is None at termination.
    # transition.rewards is indexed by seat and is nonzero only at termination.
```

| Method/property | Meaning |
| --- | --- |
| `Game(config, seed=...)` | Create a game and deal its first hand |
| `game.reset(seed=...)` | Start an independent first hand; no previous results carry over |
| `game.next_hand(seed=...)` | After termination, deal a subsequent hand using prior results |
| `game.observe(player_id=None)` | Immutable observation; defaults to the acting seat |
| `game.legal_actions(player_id=None)` | Actions for the acting seat; `()` for other seats or after termination |
| `game.step(action, player_id=None)` | Validate and apply one decision; optional acting-seat check |
| `game.done` / `game.is_terminal()` | Whether only the loser remains |
| `game.finish_order` | Eliminated seats so far; includes the loser at termination |
| `game.winner` / `game.loser` | First-out seat, and terminal last-place seat |
| `game.payoffs()` | Zeros until termination; then +1 per non-loser, -(n-1) for loser |
| `game.history` | Immutable public event sequence for this hand |
| `game.snapshot()` | **Privileged** immutable debug state including all hands and undealt cards |
| `game.assert_invariants()` | Explicit consistency check |

At termination `observe()` needs an explicit seat, e.g. `game.observe(0)`.
`Game.reset(hands=[...])` supports crafted nonempty hands for test scenarios;
it deliberately allows unequal sizes. Normal deals use the configured size.
For an explicit subsequent scenario, supply both `previous_winner` and
`previous_loser` to `reset`; the previous loser is necessarily the dealer.

### Cards and actions

```python
from tienlen import Action, Card, PASS, DECLINE_BOMB, parse_cards

card = Card.parse("10H")           # Also accepts "10♥" or "TH".
assert Card.from_id(card.id) == card
action = Action.play(parse_cards("3S 4C 5H"))
```

Ranks are indexed in ascending game order: 0=3, ..., 11=A, 12=2.
Suits are 0=spades, 1=clubs, 2=diamonds, 3=hearts. IDs are `rank * 4 + suit`.
Hands and combination cards are sorted tuples; duplicate physical cards are
rejected. Always choose from `observation.legal_actions` when writing an agent.

`PASS` is an ordinary-turn action; `DECLINE_BOMB` only declines an interrupt
opportunity. They are intentionally different. An ordinary play can also
bomb when legal. There is no arbitrary fixed action-ID vocabulary: an action
contains the exact cards, which supports a future network scoring legal moves.

Illegal steps raise `IllegalActionError` without changing the game state.
Malformed cards/configurations/combinations raise `ValueError`.

### Opponents

`FirstLegalAgent()` (`first` in the CLI) always selects the first legal action,
exactly like entering `1` at every human prompt, including bomb windows. It does
not score moves or guarantee the strategically worst choice. It follows the
existing legal-action ordering without changing any rules.

```bash
python -m tienlen play --players 2 --agents human first
python -m tienlen evaluate --players 4 --agents neural first first first --checkpoint runs/mc_seed42/latest.pt --games 1000 --seed 1000000
python -m tienlen.rl train --opponents first --episodes 10000 --seed 60000 --output runs/first_seed60000
```

Training with `--opponents first` creates a new model facing three first-action
opponents. Use a new output directory; resume preserves the checkpoint's original
opponent setting. The default training lineup and the nine-matchup RL evaluation
suite are unchanged. Evaluate the new model against the other baselines as well:
success against one predictable strategy does not guarantee general strength.

`RandomAgent(seed)` samples uniformly over its legal actions. Its private RNG
does not alter the simulator's dealing RNG or Python's global RNG.

`HeuristicAgent()` first chooses an immediate finish. Otherwise it scores
remaining hands using card count, same-rank group preservation, and rank
adjacency. It tends to shed groups and use weaker cards when scores tie.
It uses stronger small-group responses against a table owner with one or two
cards left, and usually saves interrupt bombs unless the owner is nearly out
or the bomb leaves at most two cards. This is a transparent baseline, not an
optimal solver or learned policy. The numeric scoring is in `agents.py`.

### Baseline evaluation

`evaluate(["heuristic", "random"], num_games=1000, seed=42)` runs independent
hands. Identities rotate seats on successive hands; full n-hand blocks give
each identity every seat. Identical types have distinct identity labels.
Starting seat is still determined by the lowest dealt card. Rotation balances
physical seats, not the number of times each identity happens to open.

The main multiplayer metric is **avoid-last rate**. First-place rate and mean
placement are also reported. For equally strong players the symmetry reference
is 1/n first-place rate and (n-1)/n avoid-last rate. Evaluation output is a point
estimate; use multiple seeds and uncertainty estimates for your ML report.

This is a sequential multi-agent API, not a Gym/RLCard training wrapper. Bomb
windows are decision points too. A future learner needs to aggregate transitions
between its own decisions, or explicitly handle the other agents' decisions.
Observations do not expose opponents' cards, the undealt cards, or private RNG
state. Do not give `snapshot()` or the Game object to your learning agent.

## Neural policy and Monte Carlo training

### Training to finish first

The default objective remains `--objective avoid-last` (+1 for avoiding last,
-3 for last in four-player games). To instead maximize first-place probability,
use `--objective first`: new learners receive +1 for first and -0.33 otherwise.
First-objective evaluation scores every candidate with these rewards, so
`mean_payoff = 1.33 * first_place_rate - 0.33`. The ordinary evaluation CLI
automatically uses this scoring if any checkpoint targets first, and supports
`--payoff-objective first` or `--payoff-objective avoid-last` to override it.
The selected convention is recorded as `payoff_objective` in evaluation JSON.
The simulator's underlying payoffs and `play` payoff output are unchanged.
Exactly -0.33 is used, not -1/3: four-player rewards sum to +0.01.

```bash
python -m tienlen.rl train --objective first --opponents pool --opponent-checkpoint runs/mc_seed10000/latest.pt --episodes 10000 --seed 100000 --output runs/first_place_model
python -m tienlen.rl evaluate runs/first_place_model/latest.pt --games 1000 --seed 2000000 --json runs/first_place_model/evaluation.json
```

Checkpoints save the objective, and logs record both first-place and last-place
outcomes. Resume always restores the saved objective (old checkpoints default to
avoid-last), regardless of the command-line objective. Start a new run in a new
directory to compare objectives; changing `--objective` on resume does not switch it.
Older first-objective checkpoints without a saved `nonfirst_reward` retain their
original +1/0 training reward on resume. New runs save -0.33 explicitly. Both can
be evaluated with the new +1/-0.33 scoring without modifying their learned weights.

```bash
python -m tienlen.rl train --resume runs/first_place_model/latest.pt --episodes 10000 --output runs/first_place_model
```

### Randomized opponent pools and lineups

Use `pool` to independently sample each of three opponent seats from random,
heuristic, and first-action strategies each game. The learner rotates seats;
opponent types and their clockwise order vary reproducibly. Repeated types are
allowed, so games can have either mixed or homogeneous opponents. This is random
sampling, not an exactly balanced schedule.

```bash
python -m tienlen.rl train --opponents pool --episodes 10000 --seed 80000 --output runs/pool_seed80000
```

To include an existing neural policy as a fourth equally likely opponent type:

```bash
python -m tienlen.rl train --opponents pool --opponent-checkpoint runs/mc_seed10000/latest.pt --episodes 10000 --seed 80000 --output runs/pool_neural_seed80000
```

The opponent uses greedy actions and frozen weights; only the new learner trains.
Each opponent slot has a 25% chance of selecting it, so a game can have zero to
three neural opponents. Its weights are embedded in the new training checkpoints,
making resume independent of changes to or removal of the source file. Pool runs
record the actual seat lineup in each `training.jsonl` entry.

```bash
python -m tienlen.rl train --resume runs/pool_neural_seed80000/latest.pt --episodes 10000 --output runs/pool_neural_seed80000
```

Resume restores the saved pool; do not pass `--opponent-checkpoint` on resume.
Existing `mixed` behavior (two heuristic opponents and one random), old checkpoints,
and the nine-matchup evaluation suite are unchanged. Evaluate new models using
the existing evaluation commands on held-out deals. When a pretrained opponent
is included, choose test seeds outside both models' training ranges; the existing
evaluation overlap check checks the candidate's range, not its opponent's history.
 
### Play against the agents in your terminal

Use `human` in one seat to choose moves yourself:

```bash
python -m tienlen play --players 2 --agents human heuristic --check
python -m tienlen play --players 2 --agents human random --check
python -m tienlen play --players 2 --agents human neural --checkpoint runs/mc_seed42/latest.pt --check
python -m tienlen play --players 4 --agents human neural heuristic random --checkpoint runs/mc_seed42/latest.pt --check
```

The terminal shows your hand, the table, public card counts, and numbered legal
actions. Enter a move number and press Enter. Invalid entries prompt again.
Enter `q` (or press Ctrl+C) to cancel without recording a completed result.
Bomb windows prompt separately: declining a bomb is different from passing.
All public events print as play proceeds, including after you finish your hand;
`--trace` is unnecessary and does not duplicate the event log in human mode.

One human is supported per terminal; opponents' hands remain hidden.
`--show-hands` is rejected for human games. `human` is available only in `play`,
not automated `evaluate`. Existing automated commands, training, and simulation
APIs continue to work as before. For a different deal, supply a different `--seed`.

### Using saved neural policies

The original `play` and `evaluate` commands also accept `neural` in `--agents`:

```bash
python -m tienlen play --players 4 --agents neural heuristic random random --checkpoint runs/mc_seed42/latest.pt --seed 1000000 --trace --check
python -m tienlen evaluate --players 4 --agents neural heuristic random random --checkpoint runs/mc_seed42/latest.pt --games 1000 --seed 1000000 --json neural_results.json
```

These commands load the checkpoint once and choose the highest-scoring legal
action, without training. Neural agents support two to four players and require
the optional PyTorch dependency. All `neural` seats share the supplied checkpoint. Existing
options such as `--show-hands`, `--check`, and evaluation's `--no-rotate` still
work. `--trace` prints the complete public event history after the game finishes.
Evaluation rejects deal seeds overlapping training; use a fresh seed range.
The original `evaluate` command evaluates your specified lineup and reports each
agent's results; `tienlen.rl evaluate` runs the nine-matchup comparison suite.
Baseline-only commands still work without PyTorch or a checkpoint.

You can also use an existing four-player checkpoint in a two-player duel:

```bash
python -m tienlen play --players 2 --agents neural heuristic --checkpoint runs/mc_seed42/latest.pt --seed 400000 --trace
python -m tienlen evaluate --players 2 --agents neural heuristic --checkpoint runs/mc_seed42/latest.pt --games 1500 --seed 400000 --json duel_results.json
```

For two/three-player games, the encoder fills unused player slots with zeros,
keeping the same network dimensions and checkpoint format. Four-player features
are unchanged. This transfers the existing policy to a different player count;
it does not retrain it or guarantee comparable strength. In a duel, first-place
and avoid-last rates are identical, with winner/loser rewards of +1/-1.
`tienlen.rl train` and its nine-matchup evaluation remain four-player workflows.

To compare separately trained models, use `--checkpoints` with one path for each
`neural` entry in `--agents`, in the same order (omit paths for baseline agents):

```bash
python -m tienlen play --players 4 --agents neural neural neural heuristic --checkpoints runs/mc_seed42/latest.pt runs/mc_seed20000/latest.pt runs/mc_seed40000/latest.pt --seed 1000000 --trace
python -m tienlen evaluate --players 4 --agents neural neural neural heuristic --checkpoints runs/mc_seed42/latest.pt runs/mc_seed20000/latest.pt runs/mc_seed40000/latest.pt --games 1000 --seed 1000000 --json model_comparison.json
```

Use either `--checkpoint` (shared model) or `--checkpoints` (per-agent models).
Results identify these models as `neural_0`, `neural_1`, and `neural_2`.
The console and JSON record the checkpoint-to-identity mapping. During evaluation,
each identity keeps its model as it rotates through seats; deal seeds are checked
against every model's training range. No model learns during these games.

The objective is to minimize **last-place probability in four-player games**.
Expected simulator payoff is `1 - 4 * P(last)`, so maximizing its undiscounted
terminal return optimizes that objective without changing any game rules.

Install the optional dependency (CPU is sufficient):

```bash
python -m pip install -r requirements-rl.txt --index-url https://download.pytorch.org/whl/cpu
python -m tienlen.rl train --episodes 10000 --seed 42 --opponents mixed --output runs/mc_seed42
python -m tienlen.rl train --resume runs/mc_seed42/latest.pt --episodes 10000 --output runs/mc_seed42
python -m tienlen.rl evaluate runs/mc_seed42/latest.pt --games 1000 --seed 1000000 --json runs/evaluation.json
```

`--episodes` means additional episodes, including on resume. Resume restores
the original training settings, optimizer, episode counter, moving baseline,
and PyTorch RNG. Checkpoints are written atomically every 500 episodes and at
the end (`--checkpoint-every` changes this). `latest.pt` and numbered checkpoints
are accompanied by per-episode `training.jsonl` logs. Use a new output directory
for each independent run. To branch from an older checkpoint, use a new directory
so the original log and checkpoints remain unambiguous. Exact resume is tested
on the same CPU/software environment; it is not a cross-version guarantee.

`tienlen/neural.py` encodes own hand, publicly played cards, current table cards,
relative-seat hand counts/active/passed/owner flags, and interrupt phase. Each
candidate adds its cards, action kind, combination kind, and size. A shared
two-hidden-layer MLP (128 units each, tanh) outputs one score per legal action.
There is no fixed action vocabulary, and PASS and DECLINE_BOMB are distinct.
Features never read private snapshots or opponents' cards. This compact policy
uses public-state summaries rather than a recurrent encoding of full history.

`tienlen/rl.py` implements episodic REINFORCE: sample from softmax scores, collect
only the learner's log probabilities (including interrupt decisions), finish the
whole hand even if the learner finishes early, and apply the terminal payoff to
every learner decision with discount factor 1. The loss sums log probabilities
per episode, subtracts a moving reward baseline from previous episodes, and adds
entropy regularization (default 0.01). Adam and gradient clipping stabilize updates.
No value network, bootstrapping, imitation learning, or self-play is used.

The learner rotates seats every hand. Training opponents can be `random`,
`heuristic`, or `mixed` (two heuristics and one random). Evaluation compares the
greedy neural policy, random baseline, and heuristic baseline against each of
those three lineups on the same held-out deals, rotating the candidate's seat.
`--games` is games **per matchup** (nine matchups total). JSON includes last-place
rate with a 95% Wilson interval, avoid-last rate, first-place rate, mean placement,
payoff, and placement counts. The CLI rejects evaluation deal seeds overlapping
the checkpoint's training range. Choose separate validation and final-test seed
ranges if selecting checkpoints, and report multiple independent training seeds.
Intervals describe each matchup's outcomes, not a paired significance test.

For a short end-to-end check, use `--episodes 8 --checkpoint-every 4 --check`
and evaluate with `--games 4 --check`. These tiny runs establish functionality,
not strategic strength. Training success against the heuristic is an empirical
question; compare held-out results before claiming improvement.
