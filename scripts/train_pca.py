"""PCA baseline: fit on fault-free data, evaluate T^2 / SPE alarms on the test files."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tep import config as C  # noqa: E402
from tep.common import get_scaler, save_json, save_scores  # noqa: E402
from tep.data import load  # noqa: E402
from tep.metrics import summarize  # noqa: E402
from tep.pca_monitor import PCAMonitor  # noqa: E402

sc = get_scaler()
ff_train = sc.transform(np.asarray(load("ff_train")))
x_fit = ff_train[: C.N_FIT_RUNS].reshape(-1, 52)
x_val = ff_train[C.N_FIT_RUNS:].reshape(-1, 52)

pca = PCAMonitor(var_explained=0.90, alpha=0.99).fit(x_fit)
print(f"PCA: {pca.n_components} components explain 90 % of variance")
print(f"theoretical limits  T2={pca.t2_lim_theory:.1f}  SPE={pca.spe_lim_theory:.2f}")
pca.set_empirical_limits(x_val)
print(f"empirical 99 % limits T2={pca.t2_lim:.1f}  SPE={pca.spe_lim:.2f}")

ff_test = sc.transform(np.asarray(load("ff_test")))
faulty_test = sc.transform(np.asarray(load("faulty_test")))
t2_ff, spe_ff = pca.statistics(ff_test)
t2_f, spe_f = pca.statistics(faulty_test)

results = [
    summarize("PCA T²", t2_ff > pca.t2_lim, t2_f > pca.t2_lim, C.ONSET_TEST),
    summarize("PCA SPE", spe_ff > pca.spe_lim, spe_f > pca.spe_lim, C.ONSET_TEST),
    summarize("PCA T² (theoretical limit)", t2_ff > pca.t2_lim_theory, t2_f > pca.t2_lim_theory, C.ONSET_TEST),
    summarize("PCA SPE (theoretical limit)", spe_ff > pca.spe_lim_theory, spe_f > pca.spe_lim_theory, C.ONSET_TEST),
]
for r in results:
    print(f"{r['method']:30s} FAR={r['far']:.3f}  mean FDR={np.mean(list(r['fdr'].values())):.3f}")

save_json({"n_components": pca.n_components, "results": results,
           "eigval": pca.eigval_all.tolist()}, "pca")
save_scores("pca", t2_ff=t2_ff.astype(np.float32), spe_ff=spe_ff.astype(np.float32),
            t2_f=t2_f.astype(np.float32), spe_f=spe_f.astype(np.float32),
            t2_lim=pca.t2_lim, spe_lim=pca.spe_lim)
np.savez(C.MODEL_DIR / "pca.npz", **pca.state())
