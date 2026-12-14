# Final project results

Mean over 3 training seeds, each tested on the same 20 unseen passenger streams.
Waits in ticks (1 tick ~ 2 s). '% vs ETA' > 0 means a shorter mean wait than ETA.

## F1: learning methods

| Scenario | Method | Mean wait | % vs ETA | p95 | Max | > 30 ticks | Jain |
|---|---|---|---|---|---|---|---|
| Up-peak | ETA | 6.70 +/- 0.00 | +0% | 19.6 | 34.0 | 1.4% | 0.590 |
| Up-peak | Nearest car | 151.86 +/- 0.00 | -2167% | 295.0 | 317.9 | 83.3% | 0.720 |
| Up-peak | MC | 6.07 +/- 0.06 | +9% | 15.7 | 32.0 | 0.2% | 0.652 |
| Up-peak | SARSA | 5.71 +/- 0.13 | +15% | 15.3 | 31.1 | 0.2% | 0.636 |
| Up-peak | Q-learning | 5.88 +/- 0.12 | +12% | 16.2 | 31.9 | 0.5% | 0.625 |
| Up-peak | DQN | 4.44 +/- 0.17 | +34% | 12.2 | 30.5 | 0.2% | 0.596 |
| Up-peak | A2C | 5.76 +/- 0.09 | +14% | 17.1 | 33.7 | 1.0% | 0.595 |
| Down-peak | ETA | 6.71 +/- 0.00 | +0% | 19.2 | 34.0 | 0.5% | 0.598 |
| Down-peak | Nearest car | 32.08 +/- 0.00 | -378% | 142.0 | 259.9 | 22.8% | 0.342 |
| Down-peak | MC | 7.41 +/- 0.23 | -11% | 20.3 | 35.0 | 0.4% | 0.622 |
| Down-peak | SARSA | 8.88 +/- 0.41 | -32% | 24.5 | 52.5 | 1.9% | 0.583 |
| Down-peak | Q-learning | 9.50 +/- 1.40 | -42% | 27.3 | 57.6 | 2.2% | 0.582 |
| Down-peak | DQN | 6.84 +/- 0.17 | -2% | 20.2 | 34.4 | 0.4% | 0.588 |
| Down-peak | A2C | 7.13 +/- 0.10 | -6% | 21.0 | 35.0 | 0.5% | 0.583 |
| Interfloor | ETA | 8.41 +/- 0.00 | +0% | 25.0 | 45.2 | 2.0% | 0.568 |
| Interfloor | Nearest car | 11.71 +/- 0.00 | -39% | 34.8 | 60.2 | 9.3% | 0.538 |
| Interfloor | MC | 9.56 +/- 0.26 | -14% | 27.3 | 44.7 | 3.0% | 0.594 |
| Interfloor | SARSA | 11.70 +/- 0.50 | -39% | 32.3 | 53.0 | 6.8% | 0.592 |
| Interfloor | Q-learning | 11.59 +/- 0.50 | -38% | 31.7 | 51.5 | 6.3% | 0.596 |
| Interfloor | DQN | 8.94 +/- 0.32 | -6% | 26.3 | 42.0 | 2.5% | 0.574 |
| Interfloor | A2C | 7.31 +/- 0.40 | +13% | 23.3 | 44.2 | 2.0% | 0.531 |
| Whole day (uncertain) | ETA | 24.06 +/- 0.00 | +0% | 95.3 | 145.7 | 20.4% | 0.438 |
| Whole day (uncertain) | Nearest car | 107.64 +/- 0.00 | -347% | 439.7 | 495.9 | 49.3% | 0.351 |
| Whole day (uncertain) | MC | 15.92 +/- 0.03 | +34% | 42.4 | 79.4 | 13.3% | 0.613 |
| Whole day (uncertain) | SARSA | 27.76 +/- 2.84 | -15% | 90.7 | 177.5 | 27.6% | 0.494 |
| Whole day (uncertain) | Q-learning | 25.51 +/- 1.00 | -6% | 81.7 | 177.1 | 26.9% | 0.492 |
| Whole day (uncertain) | DQN | 13.33 +/- 1.24 | +45% | 38.5 | 67.5 | 12.0% | 0.559 |
| Whole day (uncertain) | A2C | 13.17 +/- 0.49 | +45% | 42.3 | 74.8 | 10.8% | 0.531 |

## F2: fairness on the whole-day scenario

| Controller | Reward | Shield | Mean | p95 | Max | > 30 ticks | Jain | Reassigned / day |
|---|---|---|---|---|---|---|---|---|
| ETA | (no reward) | off | 24.06 | 95.3 | 145.7 | 20.4% | 0.438 | 0.0 |
| ETA | (no reward) | 30 ticks | 18.13 | 68.0 | 108.5 | 14.8% | 0.495 | 20.4 |
| A2C | linear | off | 13.17 | 42.3 | 74.8 | 10.8% | 0.531 | 0.0 |
| A2C | squared (lambda=1) | off | 11.64 | 34.1 | 65.2 | 8.2% | 0.557 | 0.0 |
| A2C | linear | 30 ticks | 11.73 | 35.7 | 69.6 | 7.6% | 0.556 | 15.0 |
| A2C | squared (lambda=1) | 30 ticks | 12.78 | 40.1 | 75.0 | 9.3% | 0.547 | 14.6 |

## F3: robustness (trained on the whole-day scenario, 4 cars, traffic level 0.7 to 1.3)

| Test condition | ETA | Q-learning | MC | DQN | A2C |
|---|---|---|---|---|---|
| normal day (x1.0) | 18.26 | 19.60 | 13.57 | 11.56 | 9.81 |
| busy day (x1.3) | 33.87 | 38.88 | 21.88 | 17.53 | 19.59 |
| never-seen rush (x1.5) | 49.79 | 57.52 | 42.18 | 27.28 | 35.38 |
| 3 cars, no retraining | 16.89 | n/a (table tied to 4 cars) | n/a (table tied to 4 cars) | 13.78 | 14.05 |
| 5 cars, no retraining | 28.62 | n/a (table tied to 4 cars) | n/a (table tied to 4 cars) | 15.23 | 11.46 |
| 6 cars, no retraining | 25.95 | n/a (table tied to 4 cars) | n/a (table tied to 4 cars) | 23.82 | 10.95 |

## Decision time (median, one call, plain numpy, one CPU core)

- ETA: 0.017 ms
- A2C: 0.123 ms
- DQN: 0.122 ms
