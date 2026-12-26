# The spiral memory sheet: predictions (written 26 December 2026, before building)

## Question
Return2Deerskin stores a taught rhythm as *where to listen* on expanding rings: time = distance from the source, a delay code, gone when the ring leaves the sheet. A wave pinned around a hole (The Whorl showed a no-flux hole anchors the core to its rim) stores time differently: time = *angle* around the core, a phase code that repeats every rotation. Does a pinned rotating wave work as a memory, and what does it do that rings cannot?

## Sheet
Excitable lattice (rest / excited / refractory for R ticks; a resting cell fires if a 4-neighbour is excited), 101 x 101, no-flux outer edge, a central no-flux hole. One broken wave started on one side of the hole rotates around it; which side is blocked sets the direction (CCW or CW). The arm winds outward into a spiral. Rotation period P is set by the path around the hole. "Cold" = the sheet updates on fewer ticks (fractional, accumulator rule).

## Memory
Taught rhythm: four onsets at offsets 0, 8, 24, 34 within one rotation (gaps 8, 16, 10). Each listener's mask = the excited cells inside a listening annulus at its taught moment (a one-shot snapshot, as in Return2Deerskin). A listener fires when more than half its mask is excited. No GeometricNeuron loops in this first build, so there is no fixed latency (L = 0).

## Predictions
1. **The rhythm repeats every rotation without a cue.** Gaps 8, 16, 10 exactly, then the wrap gap P - 34, for at least 10 rotations.
2. **Reversing the spiral replays the same memory backwards from the same masks**, if the masks sit near the hole, where the front is close to radial: order D, C, B, A with gaps 10, 16, 8 (reversed, not just reordered).
3. **Far from the core the reversal fails.** Masks taught in an outer annulus lie on the curved arm; the mirrored arm misses them, so reverse replay from outer masks scores well below the inner ones, while forward replay from outer masks still works.
4. **Cold teaching compresses, and phase survives.** Taught at slowness s = 2 and 1.5 (the wave goes round s times slower, so each taught moment sits at a smaller angle), replayed warm: gaps become gap/s (rounded on the lattice), and each gap as a fraction of the rotation period is unchanged from teaching. This is the phase-code signature: intervals rescale with the clock, positions in the cycle do not.
5. **Controls.** Masks rotated to random angles: the taught gaps vanish. No spiral (a sheet at rest): nothing fires.

Any of these failing is reported as a failure.
