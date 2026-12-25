# E010: raising Facts, fixing the rival methods, first look at ours #2

- Date: 2026-12-19. Code: `experiments/dictionary/{encode_fresh,refine_avg,final_avg,ngma,ngma_fair,hga2,hga_big,neighbour_refit,neighbour_final}.py`. Raw: `results/e010/`.
- "ours #2 (epoch 4)" is the checkpoint after 4 of 10 epochs. The epoch-10 test is E012.

> **Read this first.** These runs split PushT by *episode*. The dataset is 185 original demonstrations, each replayed 101 times with noise, so different episodes are often near-copies ("twins"). The zero-match scores here are therefore too kind to every method. **[E011](E011-twin-free.md) repeats the key tests without twins and replaces them.**

## Averaging and refining (zero matches, 1000 never-used windows; Facts / Future)
| Pair | Step | forward | reverse |
|---|---|---|---|
| ours #1 → released | one start (mean of 10) | 72 / 94 | 66 / 86 |
| | average of 5 (two groups) | 82 / 95, 82 / 94 | 74 / 87, 79 / 87 |
| | then refined | 83 / 94, 82 / 94 | 78 / 86, 81 / 86 |
| ours #2 (epoch 4) → released | average of 5, refined | 91 / 96 | 81 / 90 |
| ours #1 → ours #2 (epoch 4) | average of 5, refined | 78 / 95 | 90 / 92 |
| zero-actions control | average of 5 | −2 / −58 | −5 / −54 |

## Neighbour refit
Take frames that are each other's nearest neighbour after translation, treat them as guessed matches, refit a free linear map. With twins: 98 / 96 and 95 / 88, from any start. The guessed matches differed by only 4 px and 2°, which is what exposed the twins.

## Rival methods
| Method | Known answer, same points | Known answer, different points | Real pair, same frames shuffled | Real pair, different episodes |
|---|---|---|---|---|
| HGA (our re-implementation) | pass (R² 1.00) | fail (−0.59 at best, 3000 points) | 9 / 77 and 35 / 72 | −214 / −136 and −225 / −157 |
| NGMA (port of the authors' matching step) | pass (1.00) | pass (0.99, 3000 points) | 64 / 92 and 78 / 87 | 65 / 95 and 76 / 85 **with twins**; fails without (E011) |

- The earlier HGA failure on easy toy data was our implementation (wrong learning rate, batches instead of a fixed set, few restarts). We used 8–20 restarts; the paper uses 50.
- NGMA needs a final entropy of 3e-4 here (the paper uses 1e-3). Chosen by its own label-free score. We use Euclidean distances and omit its residual network.
