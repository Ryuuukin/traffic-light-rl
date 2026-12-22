# Benchmark v2: average waiting time per vehicle (s), lower is better

Mean over 10 test seeds; RL = mean ± sd over training runs; baselines = mean ± sd over seeds.
★ = significantly better than Actuated (paired t-test p<0.05), ✗ = significantly worse.

| Case | Fixed-time (Webster) | Longest queue | Actuated | Q-learning (queue) | DQN (queue, old) | DQN (wait reward) | Adaptive DQN (queue) | Adaptive DQN (wait) | Adaptive DQN (avg wait) | Adaptive DQN (avg wait), trained without random traffic / incidents |
|---|---|---|---|---|---|---|---|---|---|---|
| Off-peak | 20.4 ± 0.4 ✗ | 13.9 ± 0.4 ★ | 16.2 ± 1.0 | 25.5 ± 0.0 ✗ | 32.3 ± 3.3 ✗ | 32.7 ± 2.4 ✗ | 19.2 ± 3.8 ✗ | 27.3 ± 2.1 ✗ | 15.0 ± 0.5 ★ | 14.6 ± 0.4 ★ |
| Medium | 26.1 ± 0.5 ✗ | 17.6 ± 0.5 ★ | 21.9 ± 0.6 | 28.4 ± 0.0 ✗ | 28.3 ± 2.6 ✗ | 30.1 ± 5.8 ✗ | 18.8 ± 1.4 ★ | 22.6 ± 0.6 ✗ | 18.5 ± 0.7 ★ | 17.7 ± 0.3 ★ |
| Peak | 48.8 ± 0.9 ✗ | 88.3 ± 13.5 ✗ | 36.2 ± 1.6 | 57.8 ± 0.0 ✗ | 36.2 ± 4.9 | 49.9 ± 12.9 ✗ | 36.0 ± 3.7 | 34.6 ± 1.4 ★ | 33.8 ± 1.0 ★ | 33.4 ± 0.8 ★ |
| Unbalanced | 30.7 ± 0.8 ✗ | 23.4 ± 1.4 ★ | 25.2 ± 0.9 | 37.2 ± 0.0 ✗ | 32.2 ± 10.0 ✗ | 34.9 ± 10.0 ✗ | 40.3 ± 31.3 | 26.3 ± 1.7 ✗ | 22.8 ± 1.1 ★ | 21.0 ± 0.2 ★ |
| Shifting rush (held-out) | 34.1 ± 1.4 ✗ | 22.6 ± 2.0 ★ | 24.8 ± 1.2 | 34.1 ± 0.0 ✗ | 29.7 ± 4.3 ✗ | 34.9 ± 4.3 ✗ | 22.3 ± 1.3 ★ | 24.6 ± 1.8 | 21.1 ± 0.7 ★ | 20.3 ± 0.3 ★ |
| Sudden surge | 36.0 ± 5.5 ✗ | 30.5 ± 3.0 ✗ | 25.4 ± 1.4 | 36.3 ± 0.0 ✗ | 31.5 ± 2.9 ✗ | 37.3 ± 3.9 ✗ | 24.3 ± 2.5 ★ | 27.7 ± 0.4 ✗ | 23.0 ± 0.2 ★ | 22.8 ± 0.6 ★ |
| Build-up to rush | 29.4 ± 1.0 ✗ | 26.9 ± 3.2 | 25.8 ± 1.2 | 33.1 ± 0.0 ✗ | 30.6 ± 3.1 ✗ | 33.3 ± 4.5 ✗ | 23.1 ± 1.7 ★ | 26.9 ± 0.9 ✗ | 22.6 ± 0.3 ★ | 22.0 ± 0.2 ★ |
| Accident at stop line | 30.5 ± 4.1 ★ | 20.7 ± 2.1 ★ | 50.2 ± 10.0 | 41.7 ± 0.0 ★ | 41.7 ± 8.1 ★ | 36.5 ± 9.1 ★ | 49.2 ± 32.8 | 52.9 ± 18.7 | 56.6 ± 47.0 | 37.9 ± 11.6 ★ |
| Left lane dug up (peak) | 60.4 ± 9.9 ★ | 102.1 ± 13.5 ★ | 148.1 ± 30.0 | 64.7 ± 0.0 ★ | 39.0 ± 5.6 ★ | 48.2 ± 9.1 ★ | 84.1 ± 32.0 ★ | 53.6 ± 12.5 ★ | 48.0 ± 15.5 ★ | 62.0 ± 6.9 ★ |
| Accident 60 m out | 30.7 ± 0.9 ✗ | 23.6 ± 2.0 ★ | 25.2 ± 1.0 | 49.3 ± 0.0 ✗ | 33.4 ± 11.4 ✗ | 36.8 ± 12.7 ✗ | 38.8 ± 28.7 | 26.7 ± 1.6 ✗ | 22.9 ± 1.5 ★ | 21.5 ± 0.5 ★ |
| Two incidents | 68.1 ± 8.3 ✗ | 79.5 ± 15.2 ✗ | 43.6 ± 4.8 | 59.4 ± 0.0 ✗ | 46.5 ± 6.6 | 52.7 ± 7.7 ✗ | 49.8 ± 4.3 ✗ | 49.3 ± 10.5 ✗ | 53.6 ± 7.2 ✗ | 46.8 ± 6.9 |
| **Average: normal** | **32.0** | **33.2** | **24.8** | **36.6** | **31.7** | **36.5** | **27.3** | **27.1** | **22.2** | **21.4** |
| **Average: tempo** | **32.7** | **28.7** | **25.6** | **34.7** | **31.0** | **35.3** | **23.7** | **27.3** | **22.8** | **22.4** |
| **Average: incidents** | **47.4** | **56.5** | **66.8** | **53.8** | **40.2** | **43.6** | **55.5** | **45.6** | **45.3** | **42.1** |
| **Average: all** | **37.7** | **40.8** | **40.2** | **42.5** | **34.7** | **38.8** | **36.9** | **33.9** | **30.7** | **29.1** |

## 95th percentile waiting time (s) - the unlucky drivers

| Case | Fixed-time (Webster) | Longest queue | Actuated | Q-learning (queue) | DQN (queue, old) | DQN (wait reward) | Adaptive DQN (queue) | Adaptive DQN (wait) | Adaptive DQN (avg wait) | Adaptive DQN (avg wait), trained without random traffic / incidents |
|---|---|---|---|---|---|---|---|---|---|---|
| Off-peak | 49 | 44 | 43 | 72 | 95 | 92 | 67 | 89 | 44 | 43 |
| Medium | 64 | 51 | 55 | 73 | 81 | 79 | 62 | 64 | 51 | 49 |
| Peak | 112 | 246 | 90 | 142 | 92 | 153 | 142 | 91 | 84 | 82 |
| Unbalanced | 80 | 66 | 63 | 88 | 80 | 107 | 175 | 73 | 58 | 55 |
| Shifting rush (held-out) | 80 | 64 | 63 | 82 | 80 | 102 | 81 | 69 | 56 | 56 |
| Sudden surge | 96 | 100 | 73 | 100 | 89 | 102 | 87 | 81 | 65 | 64 |
| Build-up to rush | 70 | 82 | 72 | 87 | 85 | 86 | 82 | 77 | 62 | 60 |
| Accident at stop line | 78 | 62 | 160 | 131 | 124 | 99 | 178 | 171 | 197 | 135 |
| Left lane dug up (peak) | 146 | 330 | 535 | 148 | 103 | 117 | 369 | 170 | 131 | 175 |
| Accident 60 m out | 80 | 66 | 65 | 140 | 83 | 117 | 166 | 74 | 59 | 57 |
| Two incidents | 253 | 348 | 133 | 185 | 141 | 174 | 186 | 166 | 180 | 158 |

## Throughput (veh/h), teleports, collisions

| Controller | throughput (avg over cases) | teleports | collisions | conservation |
|---|---|---|---|---|
| Fixed-time (Webster) | 2983 | 0 | 4 | True |
| Longest queue | 2954 | 102 | 83 | True |
| Actuated | 2977 | 0 | 12 | True |
| Q-learning (queue) | 2990 | 0 | 50 | True |
| DQN (queue, old) | 2999 | 0 | 124 | True |
| DQN (wait reward) | 2990 | 2 | 80 | True |
| Adaptive DQN (queue) | 2981 | 1184 | 141 | True |
| Adaptive DQN (wait) | 3001 | 190 | 114 | True |
| Adaptive DQN (avg wait) | 2998 | 128 | 126 | True |
| Adaptive DQN (avg wait), trained without random traffic / incidents | 3000 | 116 | 68 | True |
