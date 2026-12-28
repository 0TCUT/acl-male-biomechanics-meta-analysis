#!/usr/bin/env python3
"""Reproducible Meta-Analysis Script for:
"The Effect of Injury Prevention Methods on the Biomechanical Metrics Related to
Anterior Cruciate Ligament Injuries in Males: A Systematic Review and Meta-analysis"
PROSPERO registration: CRD42024628613

Reads directly from `ACL_Male_Meta_Analysis_Data.xlsx` (or `ACL_Male_Meta_Analysis_Data.xlsx`,
sheet `Extracted_Source_Data`) and reproduces:
1. Comparison-level standardised mean differences (Hedges' g primary; Cohen's d robustness)
2. Independent cohort-level synthesis (1 effect per cohort per outcome; 8 cohorts, 194 men):
   - Multi-arm shared-control parallel RCTs (Benjaminse et al., 2017; Welling et al., 2017):
     Cochrane Handbook Section 23.3.2 exact combined intervention group vs. control group.
   - Within-subject crossover trials (Shimokochi et al., 2013; Dai et al., 2015; Peel et al., 2020;
     Zhou et al., 2021): paired sampling variance V_d(r_pair) = 2*(1 - r_pair)/n + d^2/(2*(n - 1))
     on the pooled between-condition SD scale (Borenstein et al., 2009, Ch. 4).
   - Multi-condition or multi-task cohorts (Peel et al., 2020; Dai et al., 2015; Yang et al., 2018):
     Borenstein et al. (2009, Ch. 24, eq. 24.4-24.5) composite effect across within-cohort rows.
3. DerSimonian-Laird (DL) random-effects and inverse-variance (IV) fixed-effect pooling (Table 2, Table S3)
4. Exploratory subgroup analyses by intervention modality, study design, and movement task (Figure 5, Table S4)
5. All 11 sensitivity analysis scenarios (Table S5) and leave-one-cohort-out analyses (Figure S1)
6. Active-comparator randomised trial summary for Sheikhi et al. (2024) (Table S7)
7. Publication-ready 300-dpi forest, subgroup, and leave-one-cohort-out plots.

Usage:
    python run_meta_analysis.py [--excel ACL_Male_Meta_Analysis_Data.xlsx] [--outdir output]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

Z975 = float(stats.norm.ppf(0.975))

OUTCOME_ORDER = [
    ("knee_flexion_angle", "KFA", "Knee flexion angle", True),
    ("knee_valgus_angle", "KVA", "Knee valgus angle", False),
    ("knee_flexion_moment", "KFM", "Knee sagittal extensor/anti-flexion moment", True),
    ("knee_valgus_moment", "KVM", "Knee valgus moment", True),
    ("vgrf", "vGRF", "Vertical ground reaction force", True),
    ("pgrf", "pGRF", "Posterior ground reaction force", True),
]
POOLED_KEYS = [k for k, _, _, elig in OUTCOME_ORDER if elig]


@dataclass
class PooledResult:
    model: str
    k: int
    es: float
    se: float
    lci: float
    uci: float
    z: float
    p: float
    Q: float
    Q_df: int
    Q_p: float
    I2: float
    tau2: float
    weights: np.ndarray


def pool_effects(es_vals, se_vals, model: str = "random") -> PooledResult:
    """Inverse-variance fixed-effect ('fixed') or DerSimonian-Laird ('random') meta-analysis."""
    es = np.asarray(es_vals, dtype=float)
    se = np.asarray(se_vals, dtype=float)
    k = len(es)
    w = 1.0 / (se ** 2)
    es_fe = float(np.sum(w * es) / np.sum(w))
    Q = float(np.sum(w * ((es - es_fe) ** 2)))
    q_df = k - 1
    q_p = float(stats.chi2.sf(Q, q_df)) if q_df > 0 else np.nan
    I2 = max(0.0, (Q - q_df) / Q) * 100.0 if (Q > 0 and q_df > 0) else 0.0
    c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - q_df) / c) if (c > 0 and q_df > 0) else 0.0

    wt = w if model == "fixed" else 1.0 / ((se ** 2) + tau2)
    est = float(np.sum(wt * es) / np.sum(wt))
    est_se = float(np.sqrt(1.0 / np.sum(wt)))
    z = est / est_se
    p = float(2.0 * stats.norm.sf(abs(z)))
    return PooledResult(
        model=model,
        k=k,
        es=est,
        se=est_se,
        lci=est - Z975 * est_se,
        uci=est + Z975 * est_se,
        z=z,
        p=p,
        Q=Q,
        Q_df=q_df,
        Q_p=q_p,
        I2=I2,
        tau2=tau2,
        weights=(wt / np.sum(wt)) * 100.0,
    )


def independent_smd(m1, sd1, n1, m2, sd2, n2, method: str = "hedges"):
    """Independent-groups SMD used for parallel trials and shared-control N-split sensitivity."""
    m1, sd1, n1, m2, sd2, n2 = map(lambda a: np.asarray(a, float), (m1, sd1, n1, m2, sd2, n2))
    df = n1 + n2 - 2.0
    s_pooled = np.sqrt(((n1 - 1.0) * (sd1 ** 2) + (n2 - 1.0) * (sd2 ** 2)) / df)
    d = (m1 - m2) / s_pooled
    if method == "cohen":
        se = np.sqrt((n1 + n2) / (n1 * n2) + (d ** 2) / (2.0 * df))
        return d, se
    j = 1.0 - 3.0 / (4.0 * df - 1.0)
    g = d * j
    se = np.sqrt((n1 + n2) / (n1 * n2) + (g ** 2) / (2.0 * (n1 + n2 - 3.94)))
    return g, se


def compute_comparison_smd(df: pd.DataFrame, smd_method: str = "hedges", r_pair: float = 0.5) -> pd.DataFrame:
    """Compute comparison-level Hedges' g or Cohen's d with design-appropriate sampling variance."""
    out = df.copy()
    es_list, se_list = [], []
    for _, row in out.iterrows():
        m1 = float(row["oriented_inter_mean"])
        s1 = float(row["reported_inter_sd"])
        n1 = float(row["inter_n_male"])
        m2 = float(row["oriented_control_mean"])
        s2 = float(row["reported_control_sd"])
        n2 = float(row["control_n_male"])
        if row["study_design"] == "Crossover":
            n = n1
            s_p = np.sqrt(((s1 ** 2) + (s2 ** 2)) / 2.0)
            d = (m1 - m2) / s_p
            df_deg = n - 1.0
            v_d = 2.0 * (1.0 - r_pair) / n + (d ** 2) / (2.0 * df_deg)
        else:
            df_deg = n1 + n2 - 2.0
            s_p = np.sqrt(((n1 - 1.0) * (s1 ** 2) + (n2 - 1.0) * (s2 ** 2)) / df_deg)
            d = (m1 - m2) / s_p
            v_d = (n1 + n2) / (n1 * n2) + (d ** 2) / (2.0 * df_deg)

        if smd_method == "cohen":
            es, se = d, np.sqrt(v_d)
        else:
            j = 1.0 - 3.0 / (4.0 * df_deg - 1.0)
            es, se = d * j, j * np.sqrt(v_d)
        es_list.append(float(es))
        se_list.append(float(se))

    out["es"] = es_list
    out["se"] = se_list
    out["lci"] = out["es"] - Z975 * out["se"]
    out["uci"] = out["es"] + Z975 * out["se"]
    return out


def combine_parallel_arms(arms_df: pd.DataFrame) -> tuple[float, float, int]:
    """Cochrane Handbook Section 23.3.2 exact pooled mean, SD, and sample size across M arms."""
    ns = arms_df["inter_n_male"].to_numpy(float)
    ms = arms_df["oriented_inter_mean"].to_numpy(float)
    sds = arms_df["reported_inter_sd"].to_numpy(float)
    n_tot = float(ns.sum())
    m_tot = float(np.sum(ns * ms) / n_tot)
    ss_within = float(np.sum((ns - 1.0) * (sds ** 2)))
    ss_between = float(np.sum(ns * ((ms - m_tot) ** 2)))
    sd_tot = float(np.sqrt((ss_within + ss_between) / (n_tot - 1.0)))
    return m_tot, sd_tot, int(round(n_tot))


def select_scenario_rows(
    raw_df: pd.DataFrame,
    mode: str = "primary",
    peel_subset: str = "all4",
    zhou_kfm_ext: bool = False,
    shimokochi_2016: bool = False,
) -> pd.DataFrame:
    """Filter `Extracted_Source_Data` rows corresponding to a specified analysis scenario."""
    df = raw_df[raw_df["in_primary"] == 1].copy()

    if shimokochi_2016:
        df = df[df["cohort_id"] != "SM13"]
        sm16 = raw_df[raw_df["scenario_tag"] == "shimokochi_2016"].copy()
        pos = raw_df.index.min()
        df = pd.concat([sm16, df], ignore_index=True)

    if mode == "retention":
        for cid in ("BE17", "WE17", "YA18"):
            ret_rows = raw_df[(raw_df["cohort_id"] == cid) & (raw_df["scenario_tag"] == "retention")].copy()
            df = df[df["cohort_id"] != cid]
            df = pd.concat([df, ret_rows], ignore_index=True)

    if mode == "vgrf_all_events":
        ev_rows = raw_df[raw_df["scenario_tag"] == "vgrf_event_frontal_moment"].copy()
        df = pd.concat([df, ev_rows], ignore_index=True)

    if peel_subset == "ti_only":
        df = df[~((df["cohort_id"] == "PE20") & (df["condition_code"].isin(["TO15", "TO30"])))].copy()
    elif peel_subset == "to_only":
        df = df[~((df["cohort_id"] == "PE20") & (df["condition_code"].isin(["TI15", "TI30"])))].copy()

    if zhou_kfm_ext:
        df = df[~((df["cohort_id"] == "ZH21") & (df["outcome_key"] == "knee_flexion_moment"))].copy()
        zh_ext = raw_df[raw_df["scenario_tag"] == "zhou_table3_extension"].copy()
        df = pd.concat([df, zh_ext], ignore_index=True)

    if mode == "with_sheikhi":
        sh_rows = raw_df[raw_df["scenario_tag"] == "active_comparator_sheikhi"].copy()
        df = pd.concat([df, sh_rows], ignore_index=True)

    # Preserve canonical cohort ordering matching manuscript forest plots
    cohort_rank = {"SM13": 1, "DA15": 2, "BE17": 3, "WE17": 4, "YA18": 5, "PE20": 6, "JE21": 7, "ZH21": 8, "SH24": 9}
    df["_rk"] = df["cohort_id"].map(cohort_rank)
    df["_orig"] = np.arange(len(df))
    df = df.sort_values(["_rk", "_orig"]).drop(columns=["_rk", "_orig"]).reset_index(drop=True)
    return df


def build_cohort_level(
    comp_df: pd.DataFrame,
    smd_method: str = "hedges",
    r_pair: float = 0.5,
    r_within: float = 0.5,
    by_task: bool = False,
) -> pd.DataFrame:
    """Aggregate comparison-level rows into 1 independent effect per cohort (or cohort x task)."""
    scored = compute_comparison_smd(comp_df, smd_method=smd_method, r_pair=r_pair)
    group_cols = ["outcome_key", "cohort_id", "task"] if by_task else ["outcome_key", "cohort_id"]
    rows = []

    for _, g in scored.groupby(group_cols, sort=False):
        first = g.iloc[0]
        cohort = first["cohort_id"]
        m_rows = len(g)
        shared_id = str(first["shared_control_id"] or "").strip()

        if shared_id and shared_id not in ("nan", "None") and g["shared_control_id"].nunique() == 1 and m_rows > 1:
            comb_m, comb_sd, comb_n = combine_parallel_arms(g)
            mc = float(first["oriented_control_mean"])
            sdc = float(first["reported_control_sd"])
            nc = int(first["control_n_male"])
            df_deg = comb_n + nc - 2.0
            s_p = float(np.sqrt(((comb_n - 1.0) * (comb_sd ** 2) + (nc - 1.0) * (sdc ** 2)) / df_deg))
            d = (comb_m - mc) / s_p
            v_d = (comb_n + nc) / (comb_n * nc) + (d ** 2) / (2.0 * df_deg)
            if smd_method == "cohen":
                es, se = float(d), float(np.sqrt(v_d))
            else:
                j = 1.0 - 3.0 / (4.0 * df_deg - 1.0)
                es, se = float(d * j), float(j * np.sqrt(v_d))
            synth_method = f"Cochrane 23.3.2 combined {m_rows} arms (n_I={comb_n} vs n_C={nc})"
            im_out, isd_out, ni_out = comb_m, comb_sd, comb_n
            cm_out, csd_out, nc_out = mc, sdc, nc
        elif m_rows == 1:
            es, se = float(first["es"]), float(first["se"])
            synth_method = (
                f"Single crossover pair (r_pair={r_pair:.1f})"
                if first["study_design"] == "Crossover"
                else "Single parallel RCT comparison"
            )
            im_out = float(first["oriented_inter_mean"])
            isd_out = float(first["reported_inter_sd"])
            ni_out = int(first["inter_n_male"])
            cm_out = float(first["oriented_control_mean"])
            csd_out = float(first["reported_control_sd"])
            nc_out = int(first["control_n_male"])
        else:
            es_arr = g["es"].to_numpy(float)
            v_arr = g["se"].to_numpy(float) ** 2
            cov = r_within * np.sqrt(np.outer(v_arr, v_arr))
            np.fill_diagonal(cov, v_arr)
            es = float(es_arr.mean())
            se = float(np.sqrt(cov.sum()) / m_rows)
            synth_method = f"Borenstein Ch.24 composite of {m_rows} conditions/tasks (r={r_within:.1f})"
            im_out = float(g["oriented_inter_mean"].mean())
            isd_out = float(np.sqrt(np.mean(g["reported_inter_sd"].to_numpy(float) ** 2)))
            ni_out = int(first["inter_n_male"])
            cm_out = float(g["oriented_control_mean"].mean())
            csd_out = float(np.sqrt(np.mean(g["reported_control_sd"].to_numpy(float) ** 2)))
            nc_out = int(first["control_n_male"])

        unique_tasks = list(dict.fromkeys(g["task"]))
        tasks_col = " / ".join(unique_tasks)
        tasks_disp = "Stop-jump & cutting" if len(unique_tasks) > 1 else unique_tasks[0]
        desc_map = {
            "BE17": f"{tasks_disp} (visual + verbal; n = 45)",
            "WE17": f"{tasks_disp} (EF + IF + video; n = 20)",
            "PE20": f"{tasks_disp} ({m_rows} FPA conditions; n = 10)",
            "DA15": f"{tasks_disp} (flexion + soft; n = 18)",
            "YA18": f"{tasks_disp} (4-wk training; n = 18)",
            "JE21": f"{tasks_disp} (10-wk core training; n = 48)",
            "SM13": f"{tasks_disp} (forward lean; n = 10)",
            "ZH21": f"{tasks_disp} (forefoot landing; n = 25)",
            "SH24": f"{tasks_disp} (global vs. hip; n = 24)",
        }

        rows.append({
            "outcome": first["outcome_key"],
            "outcome_code": first["outcome_code"],
            "outcome_label": first["outcome_label"],
            "cohort": cohort,
            "label": first["study_short_label"],
            "study": first["first_author"],
            "year": int(first["pub_year"]),
            "study_design": first["study_design"],
            "modality": first["modality"],
            "analyzed_n_male": int(first["cohort_unique_men_n"]),
            "task": tasks_col,
            "n_underlying_comparisons": m_rows,
            "condition_label": desc_map[cohort],
            "synthesis_method": synth_method,
            "inter_mean": im_out,
            "inter_sd": isd_out,
            "number_i": ni_out,
            "control_mean": cm_out,
            "control_sd": csd_out,
            "number_c": nc_out,
            "es": es,
            "se": se,
            "lci": es - Z975 * se,
            "uci": es + Z975 * se,
        })
    return pd.DataFrame(rows)


def run_subgroup_analysis(df: pd.DataFrame, group_col: str, order: list[str]) -> pd.DataFrame:
    """Fixed-effect and mixed-effects (random-effects within subgroups) Q_between tests."""
    groups = [g for g in order if g in set(df[group_col])]
    rows, re_es, re_se = [], [], []
    q_within_sum = 0.0
    for grp in groups:
        gd = df[df[group_col] == grp]
        r_fe = pool_effects(gd["es"], gd["se"], "fixed")
        r_re = pool_effects(gd["es"], gd["se"], "random")
        q_within_sum += r_fe.Q
        re_es.append(r_re.es)
        re_se.append(r_re.se)
        rows.append({
            "subgroup_var": group_col,
            "subgroup": grp,
            "n_studies": gd["label"].nunique(),
            "n_comparisons": len(gd),
            "fe_es": r_fe.es, "fe_lci": r_fe.lci, "fe_uci": r_fe.uci, "fe_z": r_fe.z, "fe_p": r_fe.p,
            "re_es": r_re.es, "re_lci": r_re.lci, "re_uci": r_re.uci, "re_z": r_re.z, "re_p": r_re.p,
            "I2": r_fe.I2, "Q_within": r_fe.Q, "Q_within_p": r_fe.Q_p, "tau2": r_re.tau2,
        })
    tot_fe = pool_effects(df["es"], df["se"], "fixed")
    df_bet = len(groups) - 1
    q_bet_fe = max(0.0, tot_fe.Q - q_within_sum)
    p_bet_fe = float(stats.chi2.sf(q_bet_fe, df_bet)) if df_bet > 0 else np.nan
    if df_bet > 0:
        bet_re = pool_effects(re_es, re_se, "fixed")
        q_bet_re, p_bet_re = bet_re.Q, bet_re.Q_p
    else:
        q_bet_re, p_bet_re = 0.0, np.nan
    out = pd.DataFrame(rows)
    out["Q_between_fe"] = q_bet_fe
    out["p_between_fe"] = p_bet_fe
    out["Q_between_re"] = q_bet_re
    out["p_between_re"] = p_bet_re
    out["df_between"] = df_bet
    return out


def run_leave_one_out(es_vals, se_vals, labels, model: str = "random") -> pd.DataFrame:
    """Leave-one-cohort-out sensitivity analysis."""
    es = np.asarray(es_vals, float)
    se = np.asarray(se_vals, float)
    rows = []
    for i in range(len(es)):
        mask = np.arange(len(es)) != i
        r = pool_effects(es[mask], se[mask], model)
        rows.append({"omitted": labels[i], "es": r.es, "lci": r.lci, "uci": r.uci, "p": r.p, "I2": r.I2})
    return pd.DataFrame(rows)


def plot_forest(cdf: pd.DataFrame, fe: PooledResult, re: PooledResult, title: str, out_png: Path) -> None:
    """Render clean 300-dpi cohort-level forest plot."""
    n = len(cdf)
    fig, ax = plt.subplots(figsize=(9.2, max(3.4, 0.48 * n + 2.1)), dpi=300)
    y_positions = np.arange(n, 0, -1) + 1.5
    ax.axvline(0.0, color="#666666", linestyle="--", linewidth=0.9)
    for y, (_, r) in zip(y_positions, cdf.iterrows()):
        ax.plot([r["lci"], r["uci"]], [y, y], color="#1f4e78", linewidth=1.4)
        sz = 25 + 1.4 * r["weight_dl"]
        ax.scatter([r["es"]], [y], s=sz, color="#1f4e78", marker="s", zorder=3)
    # Random-effects diamond
    dy = 0.7
    dx = [re.lci, re.es, re.uci, re.es, re.lci]
    dy_pts = [dy, dy + 0.25, dy, dy - 0.25, dy]
    ax.fill(dx, dy_pts, color="#b22222", alpha=0.88, zorder=4)
    ax.set_yticks(list(y_positions) + [dy])
    ax.set_yticklabels(
        [f"{r['label']} — {r['condition_label']}" for _, r in cdf.iterrows()]
        + [f"Random-effects (DL): g = {re.es:.2f} ({re.lci:.2f}, {re.uci:.2f}), I² = {fe.I2:.1f}%"],
        fontsize=8.5,
    )
    ax.set_xlabel("Standardised mean difference (Hedges' g)", fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def run_all(excel_path: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    """Execute complete primary, subgroup, sensitivity, and robustness analyses from Excel."""
    raw_df = pd.read_excel(excel_path, sheet_name="Extracted_Source_Data")
    out_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    tbl_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    primary_raw = select_scenario_rows(raw_df, mode="primary")
    comp_df = compute_comparison_smd(primary_raw, smd_method="hedges", r_pair=0.5)
    cohort_df = build_cohort_level(primary_raw, smd_method="hedges", r_pair=0.5, r_within=0.5, by_task=False)
    cohort_task_df = build_cohort_level(primary_raw, smd_method="hedges", r_pair=0.5, r_within=0.5, by_task=True)

    # Active-comparator RCT (Sheikhi et al., 2024)
    sh_raw = raw_df[raw_df["scenario_tag"] == "active_comparator_sheikhi"].copy()
    sh_df = compute_comparison_smd(sh_raw, smd_method="hedges", r_pair=0.5).reset_index(drop=True)

    # Cohen's d robustness check
    cohort_cohen = build_cohort_level(primary_raw, smd_method="cohen", r_pair=0.5, r_within=0.5, by_task=False)

    pooled_rows, cohen_rows, sub_frames, loo_frames = [], [], [], []
    for key, code, label, elig in OUTCOME_ORDER:
        cdf = cohort_df[cohort_df["outcome"] == key].reset_index(drop=True)
        udf = comp_df[comp_df["outcome_key"] == key].reset_index(drop=True)
        if not elig:
            pooled_rows.append({
                "outcome_key": key, "outcome_code": code, "outcome": label,
                "n_cohorts": len(cdf), "n_comparisons": len(udf),
                "analyzed_n_male": int(cdf["analyzed_n_male"].sum()),
                "re_es": np.nan, "re_lci": np.nan, "re_uci": np.nan, "re_z": np.nan, "re_p": np.nan,
                "fe_es": np.nan, "fe_lci": np.nan, "fe_uci": np.nan, "fe_z": np.nan, "fe_p": np.nan,
                "Q": np.nan, "Q_df": np.nan, "Q_p": np.nan, "I2": np.nan, "tau2": np.nan,
            })
            continue

        fe = pool_effects(cdf["es"], cdf["se"], "fixed")
        re = pool_effects(cdf["es"], cdf["se"], "random")
        cdf = cdf.copy()
        cdf["weight_iv"] = fe.weights
        cdf["weight_dl"] = re.weights
        pooled_rows.append({
            "outcome_key": key, "outcome_code": code, "outcome": label,
            "n_cohorts": len(cdf), "n_comparisons": len(udf),
            "analyzed_n_male": int(cdf["analyzed_n_male"].sum()),
            "re_es": re.es, "re_lci": re.lci, "re_uci": re.uci, "re_z": re.z, "re_p": re.p,
            "fe_es": fe.es, "fe_lci": fe.lci, "fe_uci": fe.uci, "fe_z": fe.z, "fe_p": fe.p,
            "Q": fe.Q, "Q_df": fe.Q_df, "Q_p": fe.Q_p, "I2": fe.I2, "tau2": re.tau2,
        })

        cdf_d = cohort_cohen[cohort_cohen["outcome"] == key]
        re_d = pool_effects(cdf_d["es"], cdf_d["se"], "random")
        fe_d = pool_effects(cdf_d["es"], cdf_d["se"], "fixed")
        cohen_rows.append({
            "outcome_key": key, "outcome_code": code, "outcome": label,
            "re_d": re_d.es, "re_lci": re_d.lci, "re_uci": re_d.uci, "re_p": re_d.p,
            "fe_d": fe_d.es, "fe_lci": fe_d.lci, "fe_uci": fe_d.uci, "fe_p": fe_d.p,
            "I2": fe_d.I2, "tau2": re_d.tau2,
        })

        for gcol, order, src in (
            ("modality", ["Multi-week training", "Acute instruction/feedback"], cdf),
            ("study_design", ["RCT", "Crossover"], cdf),
            ("task", ["Drop landing", "Stop-jump", "Side-cutting"],
             cohort_task_df[cohort_task_df["outcome"] == key].reset_index(drop=True)),
        ):
            stbl = run_subgroup_analysis(src, gcol, order)
            stbl.insert(0, "outcome", key)
            stbl.insert(1, "outcome_code", code)
            stbl.insert(2, "outcome_label", label)
            sub_frames.append(stbl)

        loo_re = run_leave_one_out(cdf["es"], cdf["se"], cdf["label"].tolist(), "random")
        loo_fe = run_leave_one_out(cdf["es"], cdf["se"], cdf["label"].tolist(), "fixed")
        loo_m = loo_re.rename(columns={"es": "re_es", "lci": "re_lci", "uci": "re_uci", "p": "re_p"})
        loo_m["fe_es"] = loo_fe["es"]
        loo_m["fe_lci"] = loo_fe["lci"]
        loo_m["fe_uci"] = loo_fe["uci"]
        loo_m["fe_p"] = loo_fe["p"]
        loo_m.insert(0, "outcome_key", key)
        loo_m.insert(1, "outcome", label)
        loo_frames.append(loo_m)

        plot_forest(cdf, fe, re, f"{label} ({code})", fig_dir / f"Forest_{code}.png")

    # 11 sensitivity analysis scenarios (Table S5)
    scenarios = [
        ("Primary: cohort-level (r = 0.5, immediate posttest, true peak)",
         lambda: build_cohort_level(select_scenario_rows(raw_df, "primary"), "hedges", 0.5, 0.5)),
        ("Correlation lower bound (r_pair = 0.0, r_within = 0.0)",
         lambda: build_cohort_level(select_scenario_rows(raw_df, "primary"), "hedges", 0.0, 0.0)),
        ("Correlation upper bound (r_pair = 0.8, r_within = 0.8)",
         lambda: build_cohort_level(select_scenario_rows(raw_df, "primary"), "hedges", 0.8, 0.8)),
        ("Include active-comparator RCT (Sheikhi 2024, +24 males)",
         lambda: build_cohort_level(select_scenario_rows(raw_df, "with_sheikhi"), "hedges", 0.5, 0.5)),
        ("Retention / longest follow-up (Yang W20, Benjaminse S3, Welling 1-wk)",
         lambda: build_cohort_level(select_scenario_rows(raw_df, "retention"), "hedges", 0.5, 0.5)),
        ("Shimokochi 2016 (at peak tibial axial force) replacing 2013",
         lambda: build_cohort_level(select_scenario_rows(raw_df, "primary", shimokochi_2016=True), "hedges", 0.5, 0.5)),
        ("vGRF including event-specific instants (Benjaminse S2 + Welling post)",
         lambda: build_cohort_level(select_scenario_rows(raw_df, "vgrf_all_events"), "hedges", 0.5, 0.5)),
        ("Peel 2020 restricted to toe-in only (TI15, TI30 vs. SS)",
         lambda: build_cohort_level(select_scenario_rows(raw_df, "primary", peel_subset="ti_only"), "hedges", 0.5, 0.5)),
        ("Peel 2020 restricted to toe-out only (TO15, TO30 vs. SS)",
         lambda: build_cohort_level(select_scenario_rows(raw_df, "primary", peel_subset="to_only"), "hedges", 0.5, 0.5)),
        ("Zhou 2021 Table 3 Knee Extension row (2.72 vs. 3.08 Nm/kg) for KFM",
         lambda: build_cohort_level(select_scenario_rows(raw_df, "primary", zhou_kfm_ext=True), "hedges", 0.5, 0.5)),
    ]
    sens_rows = []
    code_map = {k: (c, l) for k, c, l, _ in OUTCOME_ORDER}
    for sname, fn in scenarios:
        sdf = fn()
        for key in POOLED_KEYS:
            sub = sdf[sdf["outcome"] == key]
            sfe = pool_effects(sub["es"], sub["se"], "fixed")
            sre = pool_effects(sub["es"], sub["se"], "random")
            c_str, l_str = code_map[key]
            sens_rows.append({
                "outcome_key": key, "outcome_code": c_str, "outcome": l_str,
                "scenario": sname, "n_units": len(sub),
                "analyzed_n_male": int(sub["analyzed_n_male"].sum()),
                "re_es": sre.es, "re_lci": sre.lci, "re_uci": sre.uci, "re_p": sre.p,
                "fe_es": sfe.es, "fe_lci": sfe.lci, "fe_uci": sfe.uci, "fe_p": sfe.p,
                "I2": sfe.I2, "Q_p": sfe.Q_p, "tau2": sre.tau2,
            })

    # Scenario 11: Comparison-level shared-control sample-size splitting (Cochrane Section 23.3.4)
    sp = primary_raw.copy()
    grp_cnt = sp.groupby(
        ["study_short_label", "task", "oriented_control_mean", "reported_control_sd"]
    )["control_n_male"].transform("count")
    nc_split = np.maximum(2.0, sp["control_n_male"].to_numpy(float) / grp_cnt.to_numpy(float))
    sp["es"], sp["se"] = independent_smd(
        sp["oriented_inter_mean"], sp["reported_inter_sd"], sp["inter_n_male"],
        sp["oriented_control_mean"], sp["reported_control_sd"], nc_split,
        method="hedges",
    )
    for key in POOLED_KEYS:
        sub = sp[sp["outcome_key"] == key]
        sfe = pool_effects(sub["es"], sub["se"], "fixed")
        sre = pool_effects(sub["es"], sub["se"], "random")
        c_str, l_str = code_map[key]
        n_m = int(cohort_df[cohort_df["outcome"] == key]["analyzed_n_male"].sum())
        sens_rows.append({
            "outcome_key": key, "outcome_code": c_str, "outcome": l_str,
            "scenario": "Comparison-level shared-control N-split (uncollapsed tasks/conditions)",
            "n_units": len(sub), "analyzed_n_male": n_m,
            "re_es": sre.es, "re_lci": sre.lci, "re_uci": sre.uci, "re_p": sre.p,
            "fe_es": sfe.es, "fe_lci": sfe.lci, "fe_uci": sfe.uci, "fe_p": sfe.p,
            "I2": sfe.I2, "Q_p": sfe.Q_p, "tau2": sre.tau2,
        })

    results = {
        "cohort_effects": cohort_df,
        "comparison_effects": comp_df,
        "active_comparator_sheikhi2024": sh_df,
        "pooled_results": pd.DataFrame(pooled_rows),
        "cohen_d_robustness": pd.DataFrame(cohen_rows),
        "subgroup_results": pd.concat(sub_frames, ignore_index=True),
        "sensitivity_analyses": pd.DataFrame(sens_rows),
        "leave_one_out": pd.concat(loo_frames, ignore_index=True),
    }
    for name, frame in results.items():
        frame.to_csv(tbl_dir / f"{name}.csv", index=False, float_format="%.4f")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all meta-analysis tables and plots from Excel.")
    default_xlsx = Path(__file__).resolve().parent / "ACL_Male_Meta_Analysis_Data.xlsx"
    if not default_xlsx.exists():
        alt = Path(__file__).resolve().parent / "ACL_Male_Meta_Analysis_Data.xlsx"
        if alt.exists():
            default_xlsx = alt
    parser.add_argument("--excel", type=Path, default=default_xlsx, help="Path to Excel data workbook")
    parser.add_argument("--outdir", type=Path, default=Path("reproduced_output"), help="Output folder")
    args = parser.parse_args()

    res = run_all(args.excel, args.outdir)
    pooled = res["pooled_results"]
    print("Meta-analysis successfully reproduced from:", args.excel.name)
    for _, r in pooled.iterrows():
        if pd.isna(r["re_es"]):
            print(f"  {r['outcome_code']:4s} ({int(r['n_cohorts'])} cohorts, n={int(r['analyzed_n_male'])}): Not pooled (<3 cohorts)")
        else:
            print(
                f"  {r['outcome_code']:4s} ({int(r['n_cohorts'])} cohorts, n={int(r['analyzed_n_male'])}): "
                f"DL Hedges' g = {r['re_es']:.2f} ({r['re_lci']:.2f}, {r['re_uci']:.2f}), "
                f"p = {r['re_p']:.3f}, I² = {r['I2']:.1f}%"
            )


if __name__ == "__main__":
    main()
