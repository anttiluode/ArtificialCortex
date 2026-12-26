# The Spiral Memory

### A wave pinned around a hole keeps a taught rhythm as *angle*, repeats it every turn without a cue, and plays it backwards when the wave turns the other way

**PerceptionLab / Antti Luode, with Claude (Opus 5.5). Helsinki, 26 December 2026.** Follows [`the_whorl/`](../the_whorl/) (a no-flux hole pins a spiral to its rim) and [Return2Deerskin](https://github.com/anttiluode/Return2Deerskin) (timing stored as *where to listen* on expanding waves).

> Do not hype. Do not lie. Just show.

![spiral memory](spiral_memory.png)

## The idea
Return2Deerskin's sheets store time as **distance**: a beat launches a ring, and a listener placed r cells out hears it r ticks later. That is a delay code, like the songbird's chain, and the ring dies at the edge. A wave turning around a hole stores time as **angle**: a listener at angle phi hears the wave at phi / omega, and again every rotation. That is a phase code, the hippocampal kind. Ye, Steinmetz et al. (bioRxiv 2023.12.07.570517, v3 2025) found cortical spirals with the same angular speed at every radius, pinned near a poorly layered patch of somatosensory cortex.

## Setup
An excitable lattice (rest, excited, refractory 12 updates; a resting cell fires if at least 2 cells within radius 2 are excited), 121 x 121, no-flux edges, a no-flux hole of radius 10. One broken wave on one side of the hole turns around it, period 64 ticks; blocking the other side reverses it. Teaching: a rhythm of four onsets, gaps 8, 16, 10, is written in one turn as four snapshots of the excited cells inside a listening band ("masks", as in Return2Deerskin). A listener fires when more than half its mask fired within the last 2 updates. No loops, no learning rule beyond the snapshot, no fixed latency. Predictions were written before building: [PREDICTIONS.md](PREDICTIONS.md).

## Results (`python spiral_memory.py`, 20 seconds, [results.json](results.json))

| Test | Prediction | Result |
|---|---|---|
| 1. Repeats every turn, no cue | gaps 8, 16, 10 each turn | **8, 16, 10 in every full turn (11 of 11)**, then the wrap gap 30 |
| 2. Reversed spiral, same masks, band 2 cells from the hole | D C B A, gaps 10, 16, 8 | **D C B A, gaps 11, 16, 7**: order reversed and the middle gap exact; the outer gaps off by one tick |
| 2b. Same, band 6 cells wide | (the prediction said "near the hole") | **fails**: B and C never fire (best overlap 43%) |
| 3. Reversal from an outer band (radius 40-46) | fails, while forward works | **as predicted**: forward 8, 16, 10; reversed, A and D never fire |
| 4. Cold teaching, s = 1.5 and 2 | gaps / s, same fraction of the turn | s = 2: **4, 8, 5** exact; s = 1.5: 5, 11, 6 (gap/s = 5.3, 10.7, 6.7, each within a tick). As a fraction of the turn: 8/128 = 4/64 exactly at s = 2 |
| 5. Controls | rhythm gone; nothing fires | masks rotated to random angles give unrelated gaps (5 seeds); sheet at rest: 0 fires |

How well a reversed front covers a forward-taught mask, by radius (2-cell bands, best overlap of the 4 masks; firing needs more than 50%):

| radius | 10 | 13 | 16 | 19 | 22 | 25 | 28 | 31 | 34 | 37 | 40 | 43 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| worst mask | 1.00 | 1.00 | 0.25 | 0.50 | 0.67 | 0.57 | 0.67 | 0.67 | 0.83 | 0.50 | 0.50 | 0.67 |

## What it shows
- **A rotating wave is a self-renewing memory of a rhythm.** Taught once, replayed every turn with exact gaps, no cue and no decay. Expanding rings cannot do that.
- **The same masks replay the rhythm backwards when the wave turns the other way, but only right at the core.** A snapshot of a front records its tilt, and a front turning the other way has the mirrored tilt. At the hole's rim the front is nearly radial, so both directions fit; a few cells out they no longer do. Reverse replay from the same weights is possible here, and it is confined to listeners at the core.
- **Cold teaching compresses, and the position in the cycle is kept.** At s = 2 the replay is twice as fast and each beat sits at the same fraction of the turn. With no fixed latency in this build, the law is the pure 1/s one.

## What it does not show
- The 2-cell band was chosen after the 6-cell band failed the reversal test. The radius sweep above is the fair summary: reversal is reliable only within about 3 cells of the hole.
- The lattice fronts are square, not round, so the per-radius numbers carry lattice effects; the off-by-one in the reversed outer gaps is probably one of them.
- The direction of the wave was set by hand at the start. Nothing here switches it, and nothing is learned beyond one snapshot per listener. There are no GeometricNeuron loops, so the fixed latency L of the other builds is absent.

## Related work (in the folder Antti collected)
- **Reich, Cook, Obermayer & Aceituno (arXiv 2608.21814, 2026)**: a delay-coupled neural field of CA3 in which activity travels as a wave around a ring. After one exposure it replays forwards at about twice the taught speed, and a brief time-reversed cue sends it backwards at about three times. Their reversal comes from the delayed recurrent dynamics and runs at a different speed; here it comes from the direction of a wave in the medium and the gaps keep their size. Which of the two matches real reverse replay (same speed as forward or not) would separate them.
- **Petersen, Vöröslakos & Buzsáki (bioRxiv 2022.01.21.477285)**: cooling CA1 locally slows the ripple frequency, while ripple rate and duration change little, which the authors take as set upstream. In this repository's language: the medium's speed cools, the events that start it do not, the mixed clock (T - L)/s + L of the other builds.

```sh
pip install numpy matplotlib
python spiral_memory.py   # all tests, 20 s, writes results.json
python figure.py          # spiral_memory.png
```
