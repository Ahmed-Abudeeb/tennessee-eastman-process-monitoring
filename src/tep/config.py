"""Project-wide constants and paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
DEMO_DIR = ROOT / "data" / "demo"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = RESULTS_DIR / "models"

# 41 measured variables + 11 manipulated variables (XMV_12, agitator speed, is constant and absent).
XMEAS = [f"xmeas_{i}" for i in range(1, 42)]
XMV = [f"xmv_{i}" for i in range(1, 12)]
VARIABLES = XMEAS + XMV  # 52 columns, in this order everywhere in the project

SAMPLE_MIN = 3  # one sample every 3 minutes
# Fault onset (0-based sample index): after 1 h in the training files, after 8 h in the testing files.
ONSET_TRAIN = 20
ONSET_TEST = 160
N_FAULTS = 20

# Faults 3, 9 and 15 have no statistically detectable signature at this sampling rate
# (consistent finding across the TEP literature); they are reported but not used to
# train the supervised classifier.
UNDETECTABLE_FAULTS = (3, 9, 15)
CLASSIFIER_FAULTS = tuple(f for f in range(1, N_FAULTS + 1) if f not in UNDETECTABLE_FAULTS)

# Fault-free training runs: first 400 for fitting, last 100 for validation / thresholds.
N_FIT_RUNS = 400

# Number of runs per fault kept in data/processed (keeps arrays ~ a few hundred MB).
N_FAULTY_TRAIN_RUNS = 100
N_FAULTY_TEST_RUNS = 50
N_FF_TEST_RUNS = 500

FAULT_DESCRIPTIONS = {
    0: "Normal operation",
    1: "A/C feed ratio, B composition constant (step)",
    2: "B composition, A/C ratio constant (step)",
    3: "D feed temperature (step)",
    4: "Reactor cooling water inlet temperature (step)",
    5: "Condenser cooling water inlet temperature (step)",
    6: "A feed loss (step)",
    7: "C header pressure loss - reduced availability (step)",
    8: "A, B, C feed composition (random variation)",
    9: "D feed temperature (random variation)",
    10: "C feed temperature (random variation)",
    11: "Reactor cooling water inlet temperature (random variation)",
    12: "Condenser cooling water inlet temperature (random variation)",
    13: "Reaction kinetics (slow drift)",
    14: "Reactor cooling water valve (sticking)",
    15: "Condenser cooling water valve (sticking)",
    16: "Unknown",
    17: "Unknown",
    18: "Unknown",
    19: "Unknown",
    20: "Unknown",
}

VARIABLE_DESCRIPTIONS = {
    "xmeas_1": "A feed (stream 1)", "xmeas_2": "D feed (stream 2)", "xmeas_3": "E feed (stream 3)",
    "xmeas_4": "A and C feed (stream 4)", "xmeas_5": "Recycle flow (stream 8)",
    "xmeas_6": "Reactor feed rate (stream 6)", "xmeas_7": "Reactor pressure", "xmeas_8": "Reactor level",
    "xmeas_9": "Reactor temperature", "xmeas_10": "Purge rate (stream 9)",
    "xmeas_11": "Separator temperature", "xmeas_12": "Separator level", "xmeas_13": "Separator pressure",
    "xmeas_14": "Separator underflow (stream 10)", "xmeas_15": "Stripper level",
    "xmeas_16": "Stripper pressure", "xmeas_17": "Stripper underflow (stream 11)",
    "xmeas_18": "Stripper temperature", "xmeas_19": "Stripper steam flow",
    "xmeas_20": "Compressor work", "xmeas_21": "Reactor cooling water outlet temp",
    "xmeas_22": "Condenser cooling water outlet temp",
    **{f"xmeas_{i}": f"Reactor feed analysis, comp. {c}" for i, c in zip(range(23, 29), "ABCDEF")},
    **{f"xmeas_{i}": f"Purge gas analysis, comp. {c}" for i, c in zip(range(29, 37), "ABCDEFGH")},
    **{f"xmeas_{i}": f"Product analysis, comp. {c}" for i, c in zip(range(37, 42), "DEFGH")},
    "xmv_1": "D feed flow valve", "xmv_2": "E feed flow valve", "xmv_3": "A feed flow valve",
    "xmv_4": "A and C feed flow valve", "xmv_5": "Compressor recycle valve", "xmv_6": "Purge valve",
    "xmv_7": "Separator pot liquid flow valve", "xmv_8": "Stripper liquid product flow valve",
    "xmv_9": "Stripper steam valve", "xmv_10": "Reactor cooling water flow valve",
    "xmv_11": "Condenser cooling water flow valve",
}
