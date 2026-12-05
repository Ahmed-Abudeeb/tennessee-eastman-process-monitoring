## Fault detection (test set: 500 fault-free runs, 50 runs x 20 faults, 99 % limits)

| Method | Needs fault labels? | FAR (%) | Mean FDR, all 20 faults (%) | Mean FDR, 17 detectable (%) | Mean detection delay* (min) |
|---|---|---|---|---|---|
| PCA T² | no | 1.00 | 53.7 | 63.0 | 57 |
| PCA SPE | no | 1.07 | 63.0 | 74.0 | 50 |
| Autoencoder | no | 1.02 | 60.7 | 71.2 | 51 |
| Autoencoder (window 10) | no | 1.03 | 59.6 | 69.9 | 54 |
| 1D-CNN classifier | yes | 0.02 | 83.1 | 97.7 | 56 |
| LSTM classifier | yes | 0.15 | 83.1 | 97.7 | 52 |

*FAR = false alarm rate on fault-free test runs; FDR = fraction of post-onset samples flagged. Delay = median over runs of the time to the first alarm confirmed by 3 consecutive samples, averaged over the faults every method detects (FDR >= 75 %): IDV[1, 2, 6, 7, 8, 12, 13, 14, 18].

### Detection rate per fault (%)

| Fault | Description | PCA T² | PCA SPE | Autoencoder | Autoencoder (window 10) | 1D-CNN classifier | LSTM classifier |
|---|---|---|---|---|---|---|---|
| IDV(1) | A/C feed ratio, B composition constant (step) | 99 | **100** | 100 | 100 | 99 | 99 |
| IDV(2) | B composition, A/C ratio constant (step) | **99** | 98 | 99 | 98 | 98 | 98 |
| IDV(3) | D feed temperature (step) | 1 | 1 | 1 | 1 | 0 | **1** |
| IDV(4) | Reactor cooling water inlet temperature (step) | 29 | **100** | 100 | 97 | 100 | 100 |
| IDV(5) | Condenser cooling water inlet temperature (step) | 23 | 15 | 17 | 11 | 100 | **100** |
| IDV(6) | A feed loss (step) | 99 | **100** | **100** | **100** | 99 | 99 |
| IDV(7) | C header pressure loss - reduced availability (step) | **100** | **100** | **100** | **100** | 99 | 99 |
| IDV(8) | A, B, C feed composition (random variation) | 97 | 90 | 96 | 94 | 97 | **97** |
| IDV(9) | D feed temperature (random variation) | 1 | **1** | 1 | 1 | 0 | 1 |
| IDV(10) | C feed temperature (random variation) | 18 | 30 | 17 | 4 | **96** | 95 |
| IDV(11) | Reactor cooling water inlet temperature (random variation) | 27 | 68 | 58 | 53 | 98 | **99** |
| IDV(12) | Condenser cooling water inlet temperature (random variation) | 98 | 95 | 97 | 97 | 99 | **99** |
| IDV(13) | Reaction kinetics (slow drift) | 94 | 94 | 94 | 93 | 95 | **95** |
| IDV(14) | Reactor cooling water valve (sticking) | 95 | **100** | 100 | 100 | 99 | 99 |
| IDV(15) | Condenser cooling water valve (sticking) | 1 | **1** | 1 | 1 | 0 | 0 |
| IDV(16) | Unknown | 6 | 26 | 10 | 4 | **98** | 97 |
| IDV(17) | Unknown | 61 | 82 | 78 | 88 | **96** | 96 |
| IDV(18) | Unknown | 93 | 94 | 93 | 93 | **94** | 94 |
| IDV(19) | Unknown | 8 | 14 | 7 | 11 | 98 | **99** |
| IDV(20) | Unknown | 25 | 53 | 44 | 46 | **95** | 95 |

## Fault classification (windows fully after onset + all fault-free test windows)

| Model | Accuracy (%) | Macro-F1 (%) | Normal-class recall (%) | Faults 3/9/15 classified as normal (%) |
|---|---|---|---|---|
| 1D-CNN (1-h window) | 99.1 | 99.0 | 100.0 | 100 |
| LSTM (1-h window) | 98.7 | 98.4 | 99.8 | 99 |

1D-CNN per-class recall (%): N 100, IDV(1) 100, IDV(2) 100, IDV(4) 100, IDV(5) 100, IDV(6) 100, IDV(7) 100, IDV(8) 99, IDV(10) 98, IDV(11) 99, IDV(12) 92, IDV(13) 96, IDV(14) 100, IDV(16) 99, IDV(17) 98, IDV(18) 96, IDV(19) 99, IDV(20) 98

LSTM per-class recall (%): N 100, IDV(1) 100, IDV(2) 100, IDV(4) 100, IDV(5) 100, IDV(6) 99, IDV(7) 100, IDV(8) 98, IDV(10) 97, IDV(11) 100, IDV(12) 87, IDV(13) 95, IDV(14) 100, IDV(16) 98, IDV(17) 98, IDV(18) 95, IDV(19) 100, IDV(20) 97

## Soft sensor - xmeas_38 (E in product, mol %) from 33 cheap measurements (no analyzers)

| Model | RMSE normal (mol %) | R² normal | RMSE during faults (mol %) | R² during faults |
|---|---|---|---|---|
| PLS (static) | 0.0151 | 0.381 | 0.0312 | 0.896 |
| Dynamic PLS | 0.0120 | 0.609 | 0.0177 | 0.967 |
| 1D-CNN | 0.0108 | 0.680 | 0.0140 | 0.979 |

Std. dev. of the analyzer signal in normal test runs: 0.0190 mol %.
