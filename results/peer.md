# PEER / compositional-hash probes (CPU)

## Probe A: full-key collisions at FIXED MEMORY (8192 rows total)
(more heads = exponentially larger joint key space, same storage;
collisions should collapse toward zero)

| heads x rows/head (memory = 8192 rows) | joint-key capacity | colliding facts |
|---|---|---|
| 1 x 8192 | 8.19e+03 | 4545 |
| 2 x 4096 | 1.68e+07 | 44 |
| 4 x 2048 | 1.76e+13 | 0 |

single-head 4545 collisions -> four-head 0 collisions

## Probe B: train-then-inject (zero-forgetting readout)
(Phase B writes ONLY sparse table rows; any regression must be
attributable to slot collisions with the injected facts)

| metric | value |
|---|---|
| Phase A: accuracy on 64 trained facts | 93.8% |
| Phase A: accuracy on 64 UNSEEN facts (pure hash lookup) | 4.7% |
| Phase B: accuracy on 16 injected facts | 100.0% |
| Phase B: accuracy on original facts, NO slot collision | 95.1% |
| Phase B: accuracy on original facts WITH collision | 65.2% |
| original facts sharing a slot with injected facts | 23 / 64 |
| distinct table slots written by 64 facts (top-4 each) | 216 |

verdict: PASS
