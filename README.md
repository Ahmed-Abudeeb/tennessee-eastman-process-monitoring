# Fault detection & soft sensing on the Tennessee Eastman Process

[![tests](https://github.com/Ahmed-Abudeeb/tennessee-eastman-process-monitoring/actions/workflows/tests.yml/badge.svg)](https://github.com/Ahmed-Abudeeb/tennessee-eastman-process-monitoring/actions/workflows/tests.yml)

Process-monitoring project on the **extended Tennessee Eastman Process (TEP) dataset**
(Rieth et al., 2017): 21 scenarios × 500 independent simulation runs, 52 process variables sampled every 3 min.

It compares the classical **multivariate statistical process control** baseline (PCA with Hotelling T² and SPE limits)
against **deep-learning detectors** (autoencoders) and **supervised fault classifiers** (1D-CNN, LSTM). It also adds a
**soft sensor** that estimates a product-quality composition from cheap measurements, and a **Streamlit dashboard**
that replays plant data and raises alarms in real time.

![Dashboard replaying fault IDV(1)](results/figures/dashboard.png)

<details>
<summary><b>Key terms</b> (click to expand)</summary>

| Term | Meaning |
|---|---|
| **IDV(k)** | Fault number *k* of the TEP benchmark (1 to 20), e.g. IDV(1) = A/C feed ratio step. Full list in [section 1](#the-20-faults) |
| **PCA** | Principal component analysis: compresses 52 correlated variables into a few components learned from normal operation |
| **T²** (Hotelling) | How far the process has moved *inside* the normal correlation pattern (unusually large but consistent moves) |
| **SPE** (Q statistic) | How badly the process *breaks* the normal correlation pattern (variables no longer move together as usual) |
| **FAR** | False alarm rate: share of normal samples wrongly flagged (lower is better) |
| **FDR** | Fault detection rate: share of samples after a fault starts that are correctly flagged (higher is better) |
| **Soft sensor** | A model that estimates a hard-to-measure variable (here a product composition) from easy, fast measurements |
| **Macro-F1** | Classification score averaged equally over all classes, so rare classes count as much as common ones |

</details>

## Headline results (unseen test runs)

| | Result |
|---|---|
| Best unsupervised detector (PCA SPE) | **74 %** mean detection rate on the 17 detectable faults at **1.1 %** false-alarm rate |
| Autoencoders vs PCA | **No gain** once all methods are put at the same 1 % false-alarm rate (71 % / 70 % vs 74 %) |
| 1D-CNN fault classifier | **99.1 %** accuracy, **0.990** macro-F1 over 18 classes; detects the 17 faults at **97.7 %** with **0.02 %** false alarms |
| Soft sensor for E impurity in product (1D-CNN) | R² **0.98** during process upsets, RMSE **0.014 mol %**: 55 % lower error than static PLS |
| Dashboard alarm on IDV(1) | confirmed **12 min** after the fault, correctly diagnosed (p = 0.97), top contributor = A/C feed flow |

---

## 1. Problem

Chemical plants run on distributed control systems that keep controlled variables at set-point and, in doing so,
**hide faults**. When the reactor cooling-water inlet temperature steps up (fault IDV(4)), reactor temperature moves
**0.0 σ**: the controller compensates, and the fault only shows up as a **7 σ** move in the cooling-water valve.
Univariate alarm limits miss this. Multivariate monitoring catches it because the *correlation structure* between
variables changes.

### The plant

The Tennessee Eastman Process (Downs & Vogel, 1993) is a realistic simulation of an industrial chemical plant,
built by Eastman Chemical as a public benchmark for process control and monitoring. Gaseous reactants A, C, D
and E react to the liquid products G and H (plus by-product F) in five main units:

```mermaid
flowchart LR
    A["A feed (1)"] --> R
    D["D feed (2)"] --> R
    E["E feed (3)"] --> R
    R[Reactor] -->|"(7)"| CD[Condenser] --> S[Vapour/liquid separator]
    S -->|vapour| K[Compressor] -->|"recycle (8)"| R
    S -->|"purge (9)"| P((Purge))
    S -->|"liquid (10)"| ST[Stripper]
    AC["A + C feed (4)"] --> ST
    ST -->|"overhead (5)"| R
    ST -->|"product G, H (11)"| PR((Product))
```

Numbers in brackets are stream numbers. 22 continuous measurements (flows, temperatures, pressures, levels),
19 composition analyzers and 11 valve positions are recorded every 3 minutes.

Two practical questions are addressed:

1. **Detection and diagnosis:** how early and how reliably can an abnormal situation be flagged, and can its root
   cause be named?
2. **Soft sensing:** product composition is measured by an on-line gas chromatograph that reports only every
   15 min with a 15 min dead time. Can cheap, fast measurements (flows, temperatures, pressures, levels, valve
   positions) estimate it every 3 min?

### Data

[Rieth, C. A., Amsel, B. D., Tran, R., & Cook, M. B. (2017). *Additional Tennessee Eastman Process Simulation Data
for Anomaly Detection Evaluation*. Harvard Dataverse, doi:10.7910/DVN/6C3JR1](https://doi.org/10.7910/DVN/6C3JR1)
(public-domain dedication).

| File | Content | Used here |
|---|---|---|
| FaultFree_Training | 500 runs × 25 h | 400 runs fit, 100 runs validation / thresholds |
| Faulty_Training | 20 faults × 500 runs × 25 h, fault at 1 h | 100 runs per fault (80 train / 20 val) |
| FaultFree_Testing | 500 runs × 48 h | all 500 (false-alarm rate) |
| Faulty_Testing | 20 faults × 500 runs × 48 h, fault at 8 h | 50 runs per fault (detection rate) |

### The 20 faults

| IDV | Disturbance | IDV | Disturbance |
|---|---|---|---|
| 1 | A/C feed ratio, B composition constant (step) | 11 | Reactor cooling water inlet temperature (random) |
| 2 | B composition, A/C ratio constant (step) | 12 | Condenser cooling water inlet temperature (random) |
| 3 | D feed temperature (step) | 13 | Reaction kinetics (slow drift) |
| 4 | Reactor cooling water inlet temperature (step) | 14 | Reactor cooling water valve (sticking) |
| 5 | Condenser cooling water inlet temperature (step) | 15 | Condenser cooling water valve (sticking) |
| 6 | A feed loss (step) | 16 | Unknown |
| 7 | C header pressure loss, reduced availability (step) | 17 | Unknown |
| 8 | A, B, C feed composition (random) | 18 | Unknown |
| 9 | D feed temperature (random) | 19 | Unknown |
| 10 | C feed temperature (random) | 20 | Unknown |

"Unknown" faults were left unspecified by the benchmark authors on purpose, to test monitoring without process knowledge.

The original Braatz TEP data has a single run per fault. The extended set has hundreds of independently seeded runs,
so the metrics below are averages over many simulations rather than single anecdotes.

---

## 2. Method and key design choices

### Fair evaluation protocol
* **Train/test separation by simulation run**, never by sample. Overlapping windows from the same run would
  otherwise leak between train and test. Test data come from the separate *Testing* files.
* **Scaling is fitted on fault-free data only**, as it would be in a plant before any fault is known.
* **Every unsupervised detector operates at the same 1 % false-alarm rate.** Thresholds are the 99th percentile of
  the statistic on 100 held-out normal runs. The textbook theoretical limits (F-distribution for T²,
  Jackson–Mudholkar for SPE) assume independent Gaussian samples. TEP data are autocorrelated, and the theoretical
  SPE limit gives **1.9 %** false alarms instead of 1 %, which would flatter SPE in a comparison.
* **Metrics:** false alarm rate (FAR) on 480 000 fault-free test samples; fault detection rate (FDR) = fraction of
  post-onset samples flagged; detection delay = time until the first alarm *confirmed by 3 consecutive samples*
  (6 min, a standard anti-chattering rule).
* **Faults 3, 9 and 15 are reported but excluded from classifier training and the "17 detectable" averages.**
  It is a consistent finding in the TEP literature that they leave no statistically observable signature at this
  sampling rate. Every method here detects them at ≈ the false-alarm rate (1 %), and the classifiers label 99.9 % of
  their windows as normal. Training a classifier on them only teaches it to call random normal noise a fault.

### Models
| Component | Choice | Why |
|---|---|---|
| PCA baseline | 31 PCs (90 % variance) on 52 standardized variables; T² and SPE | Industrial standard for MSPC; T² = abnormal *size* of correlated moves, SPE = *broken correlation* |
| Autoencoder | Dense 52-128-64-16-64-128-52 (GELU), trained on normal data; alarm on reconstruction error | Non-linear analogue of PCA (bottleneck ≈ scores, error ≈ SPE) |
| Windowed autoencoder | Same idea on 10-sample (30 min) windows, latent 32 | Tests whether adding dynamics (as in dynamic PCA) helps |
| 1D-CNN classifier | 3 conv layers over 1-h windows (20 × 52), mean + max pooling, 18 classes | Convolutions along time capture transients; fast on CPU |
| LSTM classifier | 2-layer LSTM (128) on the same windows | Recurrent alternative; similar accuracy, ~2.5× slower to train |
| Soft sensor | Static PLS, dynamic PLS (30 min of lags), small 1D-CNN (1 h window) | PLS is the chemometrics workhorse; lags handle analyzer dead time |

### Soft-sensor target: why E-in-product and not G?
The obvious target is the main product G (`xmeas_40`). Under normal operation, though, successive G analyzer readings
have a lag-1 autocorrelation of **−0.02**: what varies is analyzer noise, and no model can predict noise (static PLS
R² ≈ 0). The **E impurity in the product** (`xmeas_38`) has real process dynamics (lag-1 autocorrelation 0.64), so it
is a meaningful soft-sensor target. Inputs are only `xmeas_1–22` and `xmv_1–11`; no analyzer channel is used.
Training data mix normal and faulty runs, as a plant historian would.

### Engineering detail: memory-lean data loading
`TEP_Faulty_Testing.RData` holds a 9.6 M × 55 table. Generic readers (`pyreadr`) materialise it whole and were killed
by the 15 GB memory limit. [`src/tep/rdata_stream.py`](src/tep/rdata_stream.py) parses R's XDR serialization
directly: a data.frame is stored column by column, so the file can be streamed and filtered one column at a time.
It is bit-for-bit identical to `pyreadr` on the files `pyreadr` could load.

---

## 3. Results

### Fault detection

| Method | Needs fault labels? | FAR (%) | Mean FDR, all 20 faults (%) | Mean FDR, 17 detectable (%) | Mean detection delay* (min) |
|---|---|---|---|---|---|
| PCA T² | no | 1.00 | 53.7 | 63.0 | 57 |
| PCA SPE | no | 1.07 | 63.0 | **74.0** | **50** |
| Autoencoder | no | 1.02 | 60.7 | 71.2 | 51 |
| Autoencoder (window 10) | no | 1.03 | 59.6 | 69.9 | 54 |
| 1D-CNN classifier | yes | **0.02** | **83.1** | **97.7** | 56 |
| LSTM classifier | yes | 0.15 | **83.1** | **97.7** | 52 |

\*Median over runs of the time to the first confirmed alarm, averaged over the 9 faults every method detects with
FDR ≥ 75 % (IDV 1, 2, 6, 7, 8, 12, 13, 14, 18). Per-fault numbers: [`results/results_tables.md`](results/results_tables.md).

![Detection rate per fault and method](results/figures/detection_rate_heatmap.png)

**Reading the results as a process engineer**
* **SPE beats T²** (74 % vs 63 %). Many faults are absorbed by the control system and appear as broken correlations
  rather than large moves. IDV(4) is the clearest case: T² 29 %, SPE 100 %.
* **Autoencoders don't beat PCA** here at a matched false-alarm rate. Normal TEP operation around one steady state is
  close to linear, so non-linearity buys little; 30 minutes of context didn't help either. Claims that deep
  detectors beat PCA on TEP often come from comparing at different false-alarm rates.
* **Supervised classifiers dominate where unsupervised methods are blind**: IDV(5, 10, 16, 19, 20) go from 4–53 % to
  95–100 %. IDV(5) is a good example. PCA SPE flags 94 % of samples in the first 2 h after the condenser cooling-water
  step, but only 4 % after 10 h: the control loop has compensated and the plant is in a new, internally consistent
  steady state. The fault persists as a 1.9 σ shift in the condenser valve (`xmv_11`), a pattern the classifier
  learned to recognise.
  The price: classifiers need **labelled historical faults**, and they can only recognise faults they were trained on.
  That's why the dashboard runs both. Unsupervised statistics raise the alarm (and catch faults never seen before);
  the classifier names the fault, and raises a warning on its own when a known fault hides from the statistics.

![T², SPE and autoencoder error for a step fault and a random-variation fault](results/figures/monitoring_charts.png)

### Fault classification

| Model | Accuracy (%) | Macro-F1 (%) | Normal-class recall (%) | Faults 3/9/15 classified as normal (%) |
|---|---|---|---|---|
| 1D-CNN (1-h window) | **99.1** | **99.0** | 100.0 | 100 |
| LSTM (1-h window) | 98.7 | 98.4 | 99.8 | 99 |

Evaluated on windows lying fully after the fault onset, plus all fault-free test windows (≈ 470 k + 660 k windows).
The weakest classes are IDV(12) at 92 % (confused with IDV(18)) and IDV(13) at 96 % (a slow kinetics drift that
initially looks normal).

<img src="results/figures/confusion_clf_cnn.png" width="560" alt="1D-CNN confusion matrix">

### Soft sensor: E impurity in product (`xmeas_38`, mol %)

| Model | RMSE normal (mol %) | R² normal | RMSE during faults (mol %) | R² during faults |
|---|---|---|---|---|
| PLS (static) | 0.0151 | 0.381 | 0.0312 | 0.896 |
| Dynamic PLS (30 min lags) | 0.0120 | 0.609 | 0.0177 | 0.967 |
| 1D-CNN (1 h window) | **0.0108** | **0.680** | **0.0140** | **0.979** |

Standard deviation of the analyzer in normal operation: 0.019 mol %. The large step from static to dynamic PLS is the
analyzer's sampling + dead time being modelled explicitly. The CNN adds a further 10–20 %. Normal-operation R² is
capped well below 1 because part of the analyzer signal is measurement noise.

![Soft sensor vs. analyzer](results/figures/soft_sensor.png)

---

## 4. Dashboard

`app/dashboard.py` replays any test run at the plant's 3-minute cadence:
* PCA T², SPE and autoencoder error with their 99 % limits;
* a **two-tier alarm**, each confirmed after 3 consecutive samples (6 min):
  * 🚨 **alarm**: PCA T², SPE or autoencoder error above its 99 % limit. Needs no fault history, so it also catches
    faults never seen before;
  * ⚠️ **warning**: statistics are within limits, but the 1D-CNN recognises a known fault pattern. This catches faults
    the control system masks from the statistics, e.g. IDV(5) once the controller has compensated;
* **fault diagnosis** from the 1D-CNN and its confidence, plus an alarm & warning event log;
* **SPE contribution plot** pointing to the variables that broke the correlation structure (where to look first);
* soft-sensor estimate vs. the 15-min analyzer.

Every score at time *t* uses only data up to *t* (causal windows), so the replay matches what would run live.
A 2.6 MB demo slice (one test run per scenario) is committed, so the dashboard works right after cloning.
With the full data prepared, it can replay any of the 1 500 test runs.

---

## 5. How to run

Requires Python ≥ 3.10. No GPU needed.

```bash
git clone https://github.com/Ahmed-Abudeeb/tennessee-eastman-process-monitoring.git
cd tennessee-eastman-process-monitoring

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, ~200 MB instead of several GB
pip install -r requirements.txt

# Dashboard only (committed models + demo slice, no download needed) -> http://localhost:8501
streamlit run app/dashboard.py

# Tests (metrics, PCA limits, RData reader, dashboard smoke test on all 21 scenarios)
python -m pytest tests

# Full pipeline (~1.4 GB download, ~1 h on a 4-core CPU)
bash scripts/run_all.sh
```

**Anaconda users:** replace the `venv` lines with `conda create -n tep python=3.11 -y && conda activate tep`
(in Anaconda Prompt on Windows), then run the same `pip install` lines inside that environment.
On Windows, run `scripts/run_all.sh` from Git Bash, or run its `python scripts/...` lines one by one.

Or step by step:

```bash
python scripts/download_data.py      # 4 .RData files from Harvard Dataverse -> data/raw/ (not in git)
python scripts/prepare_data.py       # streaming conversion -> data/processed/*.npy (float32) + demo slice
python scripts/train_pca.py
python scripts/train_autoencoder.py --window 1  --latent 16
python scripts/train_autoencoder.py --window 10 --latent 32
python scripts/train_classifier.py --arch cnn   # or --arch lstm
python scripts/train_soft_sensor.py
python scripts/make_report.py        # figures + results/results_tables.md
```

`notebooks/01_walkthrough.ipynb` explores the data and walks through the results (regenerate with
`python scripts/build_notebook.py`, then run it with `jupyter nbconvert --execute`).

## 6. Repository layout

```
data/
  raw/           downloaded .RData files (git-ignored)
  processed/     float32 arrays (git-ignored, regenerated by prepare_data.py)
  demo/          2.6 MB demo slice for the dashboard (committed)
src/tep/
  config.py        constants, variable & fault descriptions
  rdata_stream.py  streaming .RData reader
  data.py          raw -> arrays, scaler
  pca_monitor.py   PCA with T² / SPE, theoretical & empirical limits, contributions
  nets.py          autoencoder, 1D-CNN, LSTM, CNN regressor, training loop
  metrics.py       FAR, FDR, alarm persistence, detection delay
  inference.py     loads all models and scores a run (used by the app)
scripts/         download, preprocessing, training, reporting
notebooks/       walkthrough notebook
results/
  figures/       PNG figures used in this README
  metrics/       JSON metrics for every model
  models/        trained weights (2.2 MB total)
  results_tables.md
app/dashboard.py Streamlit dashboard
tests/           pytest suite (also run by GitHub Actions on every push)
```

## 7. Limitations and next steps
* Simulated data. A real plant adds sensor drift, missing data and changing operating modes; the PCA model would
  need adaptive (recursive / moving-window) updating.
* The classifier assumes the fault library is complete. A natural extension is open-set recognition, i.e. returning
  "unknown fault" when the classifier is not confident.
* Detection delay could be improved with EWMA- or CUSUM-filtered statistics, and slow faults with dynamic PCA
  (lagged variables).

## References
* Downs, J. J., & Vogel, E. F. (1993). A plant-wide industrial process control problem. *Computers & Chemical
  Engineering*, 17(3), 245–255.
* Rieth, C. A., Amsel, B. D., Tran, R., & Cook, M. B. (2017). Additional Tennessee Eastman Process simulation data
  for anomaly detection evaluation. Harvard Dataverse, [doi:10.7910/DVN/6C3JR1](https://doi.org/10.7910/DVN/6C3JR1).
* Chiang, L. H., Russell, E. L., & Braatz, R. D. (2001). *Fault Detection and Diagnosis in Industrial Systems*.
  Springer.
* Jackson, J. E., & Mudholkar, G. S. (1979). Control procedures for residuals associated with principal component
  analysis. *Technometrics*, 21(3), 341–349.

## License
Code: [MIT](LICENSE). Data: the TEP dataset by Rieth et al. (2017) is distributed by Harvard Dataverse under a
public-domain dedication; only a 2.6 MB demo slice is redistributed here.
