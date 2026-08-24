# Snake GA — Evolving a Neural Network to Play Snake

Machine Learning 1 final project. A genetic algorithm evolves the weights and
biases of a feed-forward neural network that plays Snake. There is no gradient
descent and no training labels anywhere in this project — the only feedback
signal is how well a network actually plays the game.

## How it works

**The network** (`learning_snake.py`)

A plain feed-forward net with sigmoid activations, 10 inputs and 5 outputs.
The architecture is configurable: `NeuralNetwork(layers=[10, 7, 11, 5])`, or
random hidden layers if you don't pass `layers`.

The 10 inputs, read fresh every frame:

| Input | Meaning |
| --- | --- |
| `head_x`, `head_y` | snake head position, in grid cells |
| `fruit_x`, `fruit_y` | fruit position, in grid cells |
| `length` | current snake length |
| 5× direction | one-hot encoding of the current heading |

The 5 outputs are scored by `argmax` to pick the next move.

**The evolution loop** (`main_final.py`)

Each generation, every network in the population plays a full game and gets a
fitness score. Parents are chosen by n-ary tournament (`n = 20`), children are
produced by crossover, then mutated.

- **Crossover** — `onePointCross` (flatten both parents into vectors, splice at
  a random index, reshape back) or `uniformCross` (coin-flip each weight
  independently). Applied with probability `CR = 0.7`.
- **Mutation** — `mutateSome` perturbs each weight and bias independently with
  probability `MR = 0.1` and Gaussian noise `σ = 0.1`; `mutateOne` perturbs
  exactly one weight and one bias with `σ = 0.3`.

**Fitness** is deliberately stepped rather than linear, because a smooth
`score × 1000 + steps` reward left early populations stuck circling forever
without ever reaching a fruit:

| Score | Fitness |
| --- | --- |
| 0 fruit | `steps × 0.1` — a small reward for merely staying alive |
| 1 fruit | `5000 + (1000 − steps)` — rewards getting there efficiently |
| 2 fruit | `15000 + 2000/steps` |
| 3 fruit | `30000 + 3000/steps` |
| 4+ fruit | `score³ × 1000 + 10000/(steps/score)` |

Each generation's games are evaluated on parallel threads (`thread_function`
plus a `queue.Queue`), since the games are independent and the game loop is the
bottleneck.

## Files

| File | What it is |
| --- | --- |
| `learning_snake.py` | The neural network — architecture, forward pass, I/O setters |
| `snake_game_final_project_starter_game.py` | Pygame Snake, adapted to be driven by a network instead of a keyboard. `run_game(net, show=False)` returns `(score, steps)` |
| `main_final.py` | Main GA driver. Sweeps hidden-layer sizes, then replays the best network with `show=True` |
| `main_threads.py` | The full parameter sweep (hidden layers 7–12 × 7–12), no visual replay — this is the version used for the long runs |
| `main.py` | Earlier single-threaded version, kept for reference |
| `main_threads_copy.py` | Working copy of the threaded driver |
| `best_params_results.txt` | Per-combination results and the top-5 networks from the sweep |
| `results.txt`, `results_1000.txt` | Raw output from earlier runs |

## Running it

```bash
pip install -r requirements.txt
python main_final.py
```

Defaults are `popsize = 200` over `gens = 300` generations, which takes a while.
Drop both near the top of `main_final.py` for a quick smoke test. When the run
finishes, `main_final.py` waits on an `input()` prompt and then replays five
games from the best network in a Pygame window.

To run the full architecture sweep headless, use `main_threads.py` instead.

## Notes

The Snake implementation started from the GeeksforGeeks Pygame Snake tutorial
and was modified to be network-driven, headless-capable, and to expose the
step/score signals the GA needs.
