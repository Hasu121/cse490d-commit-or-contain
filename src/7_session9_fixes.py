"""Session 9: Clean 2x2 ablation (Cover x Decomposition) + paired match-block bootstrap.

Fast & surgical: does NOT rebuild data or retrain the 10-model suite.
Reuses src/3_train_models.py functions verbatim (feature lists, IPW, Model H2 recipe).
Only NEW model trained: 4-Outcome Decomposed on the 30 no-cover (BASE) columns.
Other test predictions are read from data/processed/test_predictions.parquet (Session 6).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SEED = 42
N_BOOT = 1000

spec = importlib.util.spec_from_file_location("tm", Path("src/3_train_models.py"))
tm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tm)  # type: ignore[union-attr]


def paired_boot(y, a, pa, pb, mids, n_boot=N_BOOT, seed=SEED):
    """Paired match-block bootstrap: A vs B on identical resampled matches."""
    rng = np.random.default_rng(seed)
    ya = np.where(a == 1, pa[0], pa[1])
    yb = np.where(a == 1, pb[0], pb[1])
    uniq = np.unique(mids)
    groups = [np.nonzero(mids == m)[0] for m in uniq]
    d_rmse, d_r = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        sel = np.concatenate([groups[i] for i in rng.integers(0, len(uniq), len(uniq))])
        yt = y[sel]
        ra = np.sqrt(np.mean((yt - ya[sel]) ** 2))
        rb = np.sqrt(np.mean((yt - yb[sel]) ** 2))
        d_rmse[b] = rb - ra  # positive = A has lower RMSE
        d_r[b] = np.corrcoef(yt, ya[sel])[0, 1] - np.corrcoef(yt, yb[sel])[0, 1]
    full_a = tm.eval_two_head(y, a, *pa)
    full_b = tm.eval_two_head(y, a, *pb)
    return {
        "dRMSE_point": full_b["overall_rmse"] - full_a["overall_rmse"],
        "dRMSE_ci95": [float(np.percentile(d_rmse, 2.5)), float(np.percentile(d_rmse, 97.5))],
        "dRMSE_p_one_sided": float(np.mean(d_rmse <= 0)),
        "dr_point": full_a["pearson_r"] - full_b["pearson_r"],
        "dr_ci95": [float(np.percentile(d_r, 2.5)), float(np.percentile(d_r, 97.5))],
        "dr_p_one_sided": float(np.mean(d_r <= 0)),
    }


def main() -> int:
    df = pd.read_parquet("data/processed/engagements.parquet")
    tp = pd.read_parquet("data/processed/test_predictions.parquet")
    metrics = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))

    X_base, X_full, base_cols, full_cols = tm.build_feature_matrices(df)
    tr = (df["split"] == "train").to_numpy()
    va = (df["split"] == "val").to_numpy()
    te = (df["split"] == "test").to_numpy()
    assert len(base_cols) == 30 and len(full_cols) == 52
    assert (df.loc[te, "event_id"].to_numpy() == tp["event_id"].to_numpy()).all()

    _, w_all, _ = tm.train_propensity_and_balance(df, X_full, tr, va, te)
    print(f"Split rows: train={tr.sum():,} val={va.sum():,} test={te.sum():,} | test matches={df.loc[te,'match_id'].nunique()}")
    print(f"BASE cols={len(base_cols)} | FULL cols={len(full_cols)} | seed={SEED} | bootstrap={N_BOOT}")

    # Only new model: 4-Outcome Decomposed on 30 no-cover columns (exact H2 recipe)
    _, _, d4n_c, d4n_h = tm.train_4outcome_decomposed(df, X_base, tr, va, te, w_all)

    y = df.loc[te, "delta_epv_6s"].to_numpy(dtype=np.float64)
    a = df.loc[te, "action"].to_numpy(dtype=np.int64)
    mids = df.loc[te, "match_id"].to_numpy()

    preds = {
        "XGB No-Cover": (tp["nocover_ev_commit"].to_numpy(), tp["nocover_ev_hold"].to_numpy()),
        "XGB Full": (tp["xgb_ev_commit"].to_numpy(), tp["xgb_ev_hold"].to_numpy()),
        "4-Outcome No-Cover": (d4n_c, d4n_h),
        "4-Outcome Full": (tp["decomp_4out_ev_commit"].to_numpy(), tp["decomp_4out_ev_hold"].to_numpy()),
        "Val-Weighted Ensemble": (tp["ev_commit"].to_numpy(), tp["ev_hold"].to_numpy()),
    }

    print("\n2x2 ABLATION (35 unseen test matches, 9,056 rows, delta_epv_6s)")
    print(f"  {'Model':<24} {'Cover':>6} {'Decomp':>7} {'RMSE':>9} {'R2':>8} {'r':>8}")
    flags = {"XGB No-Cover": ("no", "no"), "XGB Full": ("yes", "no"), "4-Outcome No-Cover": ("no", "yes"),
             "4-Outcome Full": ("yes", "yes"), "Val-Weighted Ensemble": ("yes", "mix")}
    table = {}
    for k, (pc, ph) in preds.items():
        m = tm.eval_two_head(y, a, pc, ph)
        if k == "4-Outcome No-Cover":
            b_ci = tm.match_block_bootstrap_metrics(y, np.where(a == 1, pc, ph), mids, n_boot=N_BOOT, seed=SEED)
            m["rmse_ci95"] = b_ci["rmse_ci95"]
            m["r2_ci95"] = b_ci["r2_ci95"]
            m["r_ci95"] = b_ci["r_ci95"]
        table[k] = m
        print(f"  {k:<24} {flags[k][0]:>6} {flags[k][1]:>7} {m['overall_rmse']:>9.5f} {m['r2']:>8.4f} {m['pearson_r']:>8.4f}")

    comps = [
        ("a", "XGB Full", "XGB No-Cover", "isolated cover lift (GBDT)"),
        ("b", "4-Outcome Full", "4-Outcome No-Cover", "isolated cover lift (4-Outcome)"),
        ("c", "4-Outcome No-Cover", "XGB No-Cover", "isolated decomposition lift (no cover)"),
        ("d", "4-Outcome Full", "XGB Full", "isolated decomposition lift (with cover)"),
        ("e", "Val-Weighted Ensemble", "XGB No-Cover", "combined architecture+cover (NOT cover alone)"),
        ("f", "4-Outcome Full", "XGB No-Cover", "combined 4-Outcome decomp+cover (NOT cover alone)"),
    ]
    print(f"\nPAIRED MATCH-BLOCK BOOTSTRAP ({N_BOOT} resamples over 35 test match_ids, seed={SEED}); positive = A better")
    boot = {}
    for tag, A, B, desc in comps:
        r = paired_boot(y, a, preds[A], preds[B], mids)
        boot[tag] = {"A": A, "B": B, "meaning": desc, **r}
        print(f"  ({tag}) {A} vs {B}  [{desc}]")
        print(f"      dRMSE={r['dRMSE_point']:+.6f} CI[{r['dRMSE_ci95'][0]:+.6f},{r['dRMSE_ci95'][1]:+.6f}] p={r['dRMSE_p_one_sided']:.4f}"
              f" | dr={r['dr_point']:+.4f} CI[{r['dr_ci95'][0]:+.4f},{r['dr_ci95'][1]:+.4f}] p={r['dr_p_one_sided']:.4f}")

    op = metrics["offpolicy_aipw_test"]
    aipw_keys = ["Observed Defender Policy", "Always Hold", "Always Commit", "Our Policy (Val-P80 Calibrated)"]
    print("\nAIPW OFF-POLICY TABLE (Session 6, test; lower = better)")
    aipw = {}
    for k in aipw_keys:
        v = op[k]
        aipw[k] = v
        print(f"  {k:<34} commit={v['commit_rate']*100:6.2f}%  EPV={v['mean']:+.5f}  CI[{v['ci_low']:+.5f},{v['ci_high']:+.5f}]")
    warning = ("Always Commit (+0.00013) scores LOWER than Val-P80 (+0.00173). Since blanket tackling is not a plausible "
               "optimal policy, this signals residual unobserved confounding (missing 25 Hz closing speed / heavy-touch "
               "kinematics in static 360 frames) and propensity extrapolation. AIPW results are therefore EXPLORATORY, "
               "not a proven real-world threat reduction.")
    print(f"  WARNING: {warning}")

    out = {"seed": SEED, "n_boot": N_BOOT, "n_test_rows": int(te.sum()), "n_test_matches": int(df.loc[te, "match_id"].nunique()),
           "two_by_two": table, "paired_bootstrap": boot, "aipw_test": aipw, "aipw_warning": warning,
           "logo_note_session7": "Dropping Core Teammate Cover group changed XGB Full r 0.1582 -> 0.1652 (overlap with local superiority & momentum/closing)."}
    Path("results/session9_ablation_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results/session9_ablation_metrics.json")

    # Refresh fig6_scientific_validation.png labels from saved Session 7 metrics (no retraining needed)
    fv_path = Path("results/final_validation_metrics.json")
    if fv_path.exists():
        spec5 = importlib.util.spec_from_file_location("fv5", Path("src/5_final_validation.py"))
        fv5 = importlib.util.module_from_spec(spec5)
        spec5.loader.exec_module(fv5)  # type: ignore[union-attr]
        fv_data = json.loads(fv_path.read_text(encoding="utf-8"))
        fv5.plot_fig6_scientific_validation(
            fv_data["loto_4_tournaments_zero_leakage"],
            fv_data["confounding_sensitivity"],
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
