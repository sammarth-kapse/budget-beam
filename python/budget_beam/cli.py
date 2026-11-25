"""Command line entry point.

    ./.venv/bin/python -m budget_beam.cli configs/smoke.yaml --steps offline timed pareto loaded
    ./.venv/bin/python -m budget_beam.cli configs/smoke.yaml --steps disk   # after ./.venv/bin/python -m budget_beam.ssd
    ./.venv/bin/python -m budget_beam.cli configs/smoke.yaml --steps cost   # cost of the method
    ./.venv/bin/python -m budget_beam.cli configs/smoke.yaml --steps diagnose   # M0, half A, no timing
    ./.venv/bin/python -m budget_beam.cli configs/smoke.yaml --steps variants   # V2a, half A, no timing
    ./.venv/bin/python -m budget_beam.cli configs/smoke.yaml --steps ablate     # E8, half A, no timing
    ./.venv/bin/python -m budget_beam.cli configs/smoke.yaml --steps ablate --ablate-rows bb_exact depth
    ./.venv/bin/python -m budget_beam.cli configs/smoke.yaml --steps ablate --ablate-rows q50 rival_choice
    ./.venv/bin/python -m budget_beam.cli configs/gist1m.yaml --steps baselines  # B1-B3, authors' code
    ./.venv/bin/python -m budget_beam.cli configs/gist1m.yaml --steps baselines --rows darth_plus
    ./.venv/bin/python -m budget_beam.cli configs/gist1m.yaml --steps tuned_pareto tuned_disk  # V3
    ./.venv/bin/python -m budget_beam.cli configs/gist1m.yaml --steps tuned_pairs tuned_caps  # T1, no timing
    ./.venv/bin/python -m budget_beam.cli configs/msmarco1m.yaml --steps tuned_caps_timed --caps 48 64  # T2
    ./.venv/bin/python -m budget_beam.cli configs/msmarco1m.yaml --steps tuned_caps_timed --caps 48 64 128 --best  # T2b
    ./.venv/bin/python -m budget_beam.cli configs/gist1m.yaml --steps tuned_best  # T1d, counted, once
    ./.venv/bin/python -m budget_beam.cli configs/gist1m_faissgraph.yaml --steps offline counted  # G
    ./.venv/bin/python -m budget_beam.cli configs/msmarco1m.yaml --steps overhead [--provisional]  # IMP-O
    ./.venv/bin/python -m budget_beam.cli configs/msmarco1m.yaml --steps holdout  # F, counted, once
    ./.venv/bin/python -m budget_beam.cli configs/msmarco1m_k100.yaml --steps censored  # K-cens, counted
    ./.venv/bin/python -m budget_beam.cli configs/msmarco1m_vamana_ssd.yaml --steps pareto --plan-only  # K1-a
    ./.venv/bin/python -m budget_beam.cli configs/msmarco1m_vamana_ssd.yaml --steps disk_check  # K1-a, counted
"""
from __future__ import annotations

import argparse

import numpy as np

from .experiments.ablate import filter_names, run_ablate
from .experiments.baselines import BASELINES_K, run_baselines
from .experiments.censored import STEP as CENSORED
from .experiments.censored import CensoredRefused, run_censored
from .experiments.cost import run_cost
from .experiments.counted import run_counted
from .experiments.diagnose import run_diagnose
from .experiments.disk_check import STEP as DISK_CHECK
from .experiments.disk_check import DiskCheckRefused, run_disk_check
from .experiments.disk import run_disk
from .experiments.holdout import run_holdout
from .experiments.holdout_inputs import STEP as HOLDOUT
from .experiments.holdout_inputs import HoldoutRefused, holdout_name
from .experiments.loaded import run_loaded
from .experiments.model_size import run_model_size
from .experiments.offline import run_offline
from .experiments.overhead import STEP as OVERHEAD
from .experiments.overhead import PROVISIONAL, OverheadRefused, run_overhead
from .experiments.ladders import BracketError
from .experiments.estimate import plan_pareto
from .experiments.pareto import run_pareto
from .experiments.tail import run_jump, run_tail
from .experiments.setup import load_config, open_bundle_workspace, open_workspace
from .experiments.storage import SSD_STEPS, StorageRefused, refused_steps
from .experiments.timed import run_timed
from .experiments.tuned import run_tuned_disk, run_tuned_pareto
from .experiments.tuned_caps import run_tuned_caps
from .experiments.tuned_caps_timed import STEP as CAPS_TIMED
from .experiments.tuned_caps_timed import CapsRefused, run_tuned_caps_timed
from .experiments.tuned_best import STEP as BEST
from .experiments.tuned_best import BestRefused, run_tuned_best
from .experiments.tuned_pairs import TimingsRefused, run_tuned_pairs
from .experiments.variants import run_variants
from .official.rows import ROWS
from .records import code_state

STEPS = {"offline": run_offline, "timed": run_timed, "loaded": run_loaded,
         "model_size": run_model_size, "tail": run_tail,
         "jump": run_jump, "pareto": run_pareto, "disk": run_disk, "cost": run_cost,
         "diagnose": run_diagnose, "variants": run_variants, "baselines": run_baselines,
         "tuned_pareto": run_tuned_pareto, "tuned_disk": run_tuned_disk,
         "tuned_pairs": run_tuned_pairs, "tuned_caps": run_tuned_caps,
         CAPS_TIMED: run_tuned_caps_timed, BEST: run_tuned_best, "ablate": run_ablate,
         "counted": run_counted, OVERHEAD: run_overhead, HOLDOUT: run_holdout,
         CENSORED: run_censored, DISK_CHECK: run_disk_check}
# Steps whose records (and table) live in a subfolder of results/<experiment>/.
FOLDERS = {"tuned_pareto": "tuned/pareto", "tuned_disk": "tuned/disk",
           "tuned_pairs": "tuned/pairs", "tuned_caps": "tuned/caps",
           CAPS_TIMED: "tuned/caps_timed", BEST: "tuned/best"}
# Steps that need only the bundle and its halves (they run other codebases, or read
# cached traces only).
BUNDLE_STEPS = {"baselines", CENSORED}
# Record kind -> the tables printed from records of that kind: (title, columns).
PCT = ("svc_ms_p50", "svc_ms_p95", "svc_ms_p99", "svc_ms_p999")
TABLES = {
    "offline": [("offline", (
        "target", "policy", "recall_mean", "recall_p1", "recall_p5", "recall_p10", "below_80",
        "below_target", "dist_mean", "expansions_mean", "model_calls_mean",
        "dist_speedup_vs_fixed", "exp_speedup_vs_fixed", "matched"))],
    "timed": [
        ("timed", ("target", "policy", "recall_mean", "recall_gap_vs_fixed", "below_80",
                   "below_target", "svc_ms_mean", "svc_ms_p99", "svc_ms_pass_spread",
                   "checks_mean", "time_speedup_vs_fixed", "time_speedup_vs_fixed_per_pass",
                   "live_matches_replay")),
        ("timed: recall and latency distribution",
         ("target", "policy", "recall_mean", "recall_p1", "recall_p5", "recall_p10",
          "svc_ms_mean") + PCT),
        ("timed: overhead (instrumented pass; times in us per query)",
         ("target", "policy", "checks_mean", "model_calls_mean", "instrumented_us_mean",
          "features_us_mean", "policy_us_mean", "features_share", "policy_share",
          "instrumented_matches_timed", "model_calls_match_replay"))],
    "pareto": [
        ("pareto", ("target", "policy", "ms_at_target", "baseline", "time_speedup",
                    "time_speedup_per_pass", "time_speedup_vs_fixed", "dist_at_target",
                    "dist_speedup_vs_fixed", "exp_speedup_vs_fixed", "bracket",
                    "draws_reaching_target", "live_matches_replay")),
        ("pareto: distribution at the target",
         ("target", "policy", "recall_p1_at_target", "recall_p5_at_target",
          "recall_p10_at_target", "below_80_at_target", "below_target_at_target",
          "model_calls_mean_at_target") + tuple(f"{c}_at_target" for c in PCT)),
        ("pareto: share of the oracle's saving (oracle priced in the same unit)",
         ("target", "policy", "dist_at_target", "oracle_share_dist", "exp_at_target",
          "oracle_share_exp"))],
    "overhead": [(
        "overhead: arms that end each query where v1 does (same distances and top-k; "
        "one_shot at its own knob); us per query and per distance, intervals over passes "
        "and queries",
        ("target", "arm", "timing_label", "n_queries", "dist_mean", "stages_mean",
         "n_checks_mean", "us_per_query", "us_per_dist", "live_matches_replay"))],
    "overhead_split": [(
        "overhead: parts (high arm - low arm, paired); subset first / later: queries v1 "
        "stops at / after the first checkpoint",
        ("target", "subset", "n_queries", "part", "high", "low", "us_per_query",
         "us_per_dist", "per_dist_ratio", "time_ratio"))],
    "overhead_check": [("overhead: checks (every same-work arm against plain, per query)",
                        ("target", "all_same_results", "all_live_matches_replay",
                         "v1_stops_at_first_share", "core_l2_kernel"))],
    "pareto_vs_rule": [("pareto: Budget Beam vs the best other rule (paired)",
                        ("target", "cost", "rival", "ratio", "verdict"))],
    "pareto_tail": [("pareto: equal tail (matched to fixed ef's tail at the target)",
                     ("target", "matched_on", "level", "policy", "time_at_level",
                      "time_speedup_vs_fixed", "dist_speedup_vs_fixed",
                      "exp_speedup_vs_fixed"))],
    "counted_import_check": [(
        "counted: our plain search on the imported graph against the authors' plain HNSW "
        "(tolerance: the same top-k ids on >= 99% of queries, distances within 1%)",
        ("imported_from", "n_queries_per_ef", "n_queries_at_target", "efs_missing",
         "ids_within_tolerance", "dist_within_tolerance"))],
    "counted_check_ef": [(
        "counted check: per efSearch, first 500 queries of half B (dist_diff = ours - theirs "
        "per query; ours scores the descent's end node once more)",
        ("ef", "ids_identical_share", "ids_overlap_mean", "recall_ours", "recall_theirs",
         "dist_ours_mean", "dist_theirs_mean", "dist_ratio", "dist_diff_mean",
         "dist_diff_min", "dist_diff_max", "dist_diff_is_one_share", "ids_within_tolerance",
         "dist_within_tolerance", "matches_committed"))],
    "counted_check_target": [(
        "counted check: plain distances at exactly the target, all of half B (theirs: the "
        "committed plain_hnsw records)",
        ("target", "their_efs", "dist_theirs_at_target", "dist_ours_at_target", "dist_ratio",
         "dist_within_tolerance"))],
    "counted": [
        ("counted (nothing timed; half B, at exactly the target)",
         ("target", "policy", "label", "dist_at_target", "dist_speedup_vs_fixed",
          "exp_at_target", "exp_speedup_vs_fixed", "on_source_graph_dist_speedup",
          "bracket", "draws_reaching_target")),
        ("counted: distribution at the target",
         ("target", "policy", "recall_p1_at_target", "recall_p5_at_target",
          "recall_p10_at_target", "below_80_at_target", "below_target_at_target",
          "model_calls_mean_at_target"))],
    "counted_vs": [("counted: Budget Beam against fixed ef and one_shot (paired; rival / ours)",
                    ("target", "cost", "label", "rival", "ratio", "verdict"))],
    "counted_vs_rule": [("counted: Budget Beam vs the best other rule (paired)",
                         ("target", "cost", "label", "rival", "ratio", "verdict"))],
    "counted_vs_authors": [(
        "counted: the authors' methods on this graph (committed baselines records) and our "
        "rules at exactly each method's recall, same queries (their distances / ours, paired)",
        ("row", "setting", "target", "ran", "recall_mean", "dist_mean",
         "their_dist_speedup_vs_plain", "fixed_over_their_plain", "their_dist_over_fixed",
         "their_dist_over_one_shot", "their_dist_over_budget_beam",
         "budget_beam_reaches_their_recall", "files_reproduce_committed", "refused"))],
    "disk": [("disk (modelled)", (
        "target", "policy", "reads_at_target", "reads_speedup_vs_fixed", "oracle_share_reads",
        "cpu_ms_at_target", "disk_ms_at_target", "time_speedup_vs_fixed",
        "disk_speedup_vs_fixed", "disk_speedup_per_pass", "bracket", "draws_reaching_target",
        "live_matches_replay"))],
    "disk_vs_rule": [("disk (modelled): Budget Beam vs the best other rule (paired)",
                      ("target", "cost", "rival", "ratio", "verdict"))],
    "model_size": [("model_size", ("target", "trees", "leaves", "call_us", "recall_mean",
                                   "checks_mean", "dist_speedup_vs_fixed",
                                   "time_speedup_vs_fixed"))],
    "tail": [("tail", ("target", "variant", "recall_mean", "svc_ms_mean", "svc_ms_p99",
                       "svc_ms_p999", "time_speedup_vs_fixed", "p99_vs_fixed",
                       "live_matches_replay"))],
    "jump": [("jump", ("target", "variant", "recall_mean", "svc_ms_mean", "svc_ms_p99",
                       "checks_mean", "time_speedup_vs_fixed", "live_matches_replay"))],
    "loaded": [("loaded", ("load", "policy", "recall_mean", "recall_gap_vs_fixed",
                           "service_ms_mean", "latency_ms_mean", "latency_ms_p99",
                           "p99_spread"))],
    "cost": [("cost of the method (wall clock, this machine)",
              ("item", "seconds", "needed_by", "reproduces_cache"))],
    "cost_model": [("cost: model size", ("model", "trees", "leaves", "nodes", "bytes"))],
    "cost_queries": [("cost: labelled queries", ("n_train_queries", "n_calibration_queries",
                                                 "n_reporting_queries"))],
    "tuned_pareto_vs": [("tuned: each tuned row against the default row it changes, and "
                         "grid10 and cap256 against the best other rule (paired)",
                         ("target", "policy", "cost", "against", "rival", "ratio",
                          "verdict"))],
    "tuned_disk_vs": [("tuned (disk, modelled): each tuned row against the default row it "
                       "changes, and grid10 and cap256 against the best other rule (paired)",
                       ("target", "policy", "cost", "against", "rival", "ratio", "verdict"))],
    "tuned_pareto_vs_rule": [("tuned: Budget Beam v1 vs the best other default rule (paired)",
                              ("target", "cost", "rival", "ratio", "verdict"))],
    "tuned_disk_vs_rule": [("tuned (disk, modelled): Budget Beam v1 vs the best other "
                            "default rule (paired)", ("target", "cost", "rival", "ratio",
                                                      "verdict"))],
    "tuned_pareto_v1_vs": [("tuned: Budget Beam v1 against each tuned one-shot rival, and "
                            "against the cheapest of every stopping rule (paired)",
                            ("target", "cost", "against", "rival", "rival_label", "ratio",
                             "verdict"))],
    "tuned_disk_v1_vs": [("tuned (disk, modelled): Budget Beam v1 against each tuned one-shot "
                          "rival, and against the cheapest of every stopping rule (paired)",
                          ("target", "cost", "against", "rival", "rival_label", "ratio",
                           "verdict"))],
    "tuned_caps": [("tuned caps (counted): the cap chosen per target on half A, read on "
                    "half B", ("target", "rule", "chosen_cap", "no_smaller_cap_reaches",
                               "dist_a_at_target", "dist_b_at_target", "exp_b_at_target",
                               "bracket"))],
    "tuned_caps_candidate": [("tuned caps: every candidate cap at exactly the target "
                              "(the candidates field of choice records)",
                              ("target", "rule", "cap", "dist_a", "dist_b", "exp_b"))],
    "tuned_caps_vs": [("tuned caps (counted): paired over half-B queries",
                       ("target", "pair", "cost", "policy", "cap", "rival", "rival_cap",
                        "ratio", "verdict"))],
    "tuned_pareto_tail": [("tuned: equal tail (matched to fixed ef's tail at the target)",
                           ("target", "matched_on", "level", "policy", "time_at_level",
                            "time_speedup_vs_fixed", "dist_speedup_vs_fixed",
                            "exp_speedup_vs_fixed"))],
    "diagnosis_rules": [("diagnosis (half A): distances at the target, share of the oracle's "
                         "saving", ("target", "rule", "dist_at_target", "dist_speedup_vs_fixed",
                                    "oracle_share"))],
    "diagnosis_stops": [
        ("diagnosis (half A): stops against the oracle's (shares of queries, of the loss)",
         ("target", "rule", "recall", "oracle_recall", "dist_per_query", "oracle_dist_per_query",
          "loss_per_query", "early_share", "early_loss_share", "right_share", "late_share",
          "late_loss_share", "early_stages_off", "late_stages_off")),
        ("diagnosis (half A): work lost per query by group (distances)",
         ("target", "rule", "early_loss_per_query", "late_loss_per_query",
          "early_extra_dist_per_query", "late_extra_dist_per_query",
          "early_recall_diff_per_query", "late_recall_diff_per_query",
          "mismatch_per_query"))],
    "diagnosis_calibration_stage": [("diagnosis (half A): gain model by checkpoint", (
        "stage", "list_size", "share_missing", "pred_mean", "actual_mean", "pred_over_actual",
        "corr", "auc_any_gain", "pred_mean_exact", "pred_mean_missing"))],
    "diagnosis_calibration_horizon": [("diagnosis (half A): gain model by horizon", (
        "horizon", "rows", "pred_mean", "actual_mean", "pred_over_actual", "corr", "rmse"))],
    "diagnosis_calibration_bin": [("diagnosis (half A): true gain by bin of predicted gain", (
        "bin", "pred_mean", "actual_mean", "actual_zero_share"))],
    "diagnosis_work": [("diagnosis (half A): own extra work / expected extra work", (
        "stage", "list_size", "own_over_expected_h1_p10", "own_over_expected_h1_p50",
        "own_over_expected_h1_p90", "own_over_expected_h4_p10", "own_over_expected_h4_p50",
        "own_over_expected_h4_p90"))],
    "diagnosis_importance": [("diagnosis (half A): gain model inputs", (
        "input", "split_share", "permutation"))],
    "diagnosis_grid": [("diagnosis (half A): the oracle on other checkpoint grids", (
        "target", "grid", "n_stages", "first_list", "oracle_dist_at_target",
        "oracle_vs_current_grid", "oracle_speedup_vs_fixed", "bb_share_of_this_oracle"))],
    "diagnosis_scale": [("diagnosis (half A): rank correlation with the true gain among rows "
                         "of about the same predicted gain (M2's scale feature; the rest are "
                         "model inputs)", (
        "stages", "rho_d1_over_scale_h1", "rho_dk_over_scale_h1", "rho_d1_h1",
        "rho_dk_over_d1_h1", "rho_worst_over_dk_h1", "rho_d1_over_scale_h8",
        "rho_dk_over_scale_h8", "rho_d1_h8", "rho_dk_over_d1_h8", "rho_worst_over_dk_h8"))],
    "diagnosis_query_scale": [("diagnosis (half A): spread of query norms and exact k-th "
                               "distances", ("query_norm_mean", "query_norm_cv", "kth_dist_p10",
                                             "kth_dist_p50", "kth_dist_p90",
                                             "kth_dist_p90_over_p10"))],
    "variant": [("variants (half A, counted distances): Budget Beam v1, its variants and "
                 "one_shot at exactly each target", (
        "target", "variant", "dist_at_target", "dist_speedup_vs_fixed", "oracle_share_dist",
        "vs_v1", "model_calls_mean_at_target", "bracket", "draws_reaching_target"))],
    "ablation": [
        ("ablate (half A, counted distances): each row is v1 with one thing changed, at "
         "exactly each target", (
            "target", "row", "family", "dist_at_target", "dist_speedup_vs_fixed",
            "pareto_half_b_dist_speedup", "oracle_share_dist", "vs_v1", "vs_one_shot_same_n",
            "vs_no_change", "model_calls_mean_at_target", "below_80_at_target", "recall_p5_at_target",
            "bracket", "draws_reaching_target")),
        ("ablate: what each row changes", ("target", "row", "family", "changed",
                                           "oracle_grid", "fit_queries"))],
    "ablation_seed_spread": [("ablate: one-shot's distances over v1's at the target, over "
                              "seeds 0 to 4 (the same seed on both sides)", (
        "target", "one_shot_over_v1_min", "one_shot_over_v1_max", "one_shot_over_v1_mean",
        "one_shot_in_range", "one_shot_cap256_over_v1_min", "one_shot_cap256_over_v1_max",
        "one_shot_cap256_over_v1_mean", "one_shot_cap256_in_range"))],
    "ablation_rival_choice": [("ablate rival (half A, counted distances): among every one-shot "
                               "rival row and one_shot, each at every tuned_caps cap, the "
                               "cheapest at exactly the target; ratio = one_shot at its "
                               "committed tuned_caps cap / the chosen, paired", (
        "target", "chosen_row", "chosen_cap", "chosen_dist_a", "one_shot_tuned_cap",
        "one_shot_tuned_dist_a", "one_shot_tuned_over_chosen", "verdict", "vs_v1",
        "vs_v1_verdict", "n_reaching", "n_candidates"))],
    "ablation_boot_spread": [("ablate rival: one_shot_boot<i>'s distances over boot<i>'s (v1 "
                              "refitted on the same resample) at the target, i = 1 to 5", (
        "target", "one_shot_tuned_cap", "one_shot_cap256_over_v1_min",
        "one_shot_cap256_over_v1_max", "one_shot_cap256_in_range",
        "one_shot_tuned_cap_over_v1_min", "one_shot_tuned_cap_over_v1_max",
        "one_shot_tuned_cap_in_range"))],
    "ablation_check": [("ablate: v1 and one_shot against the variants step's records; with "
                        "--ablate-rows, v1 against its committed records (--ablate-rows v1: "
                        "v1 against the variants records, v1_first_variants_match); "
                        "signal_zero_match: "
                        "the zero-column signal row against no_change",
                        ("check", "equal", "n_compared", "missing_rows", "rows_run",
                         "against"))],
    "ablation_depth_group": [
        ("ablate depth (half A, counted distances): queries grouped by the oracle's stop at "
         "the target; each rule at exactly the target mean recall over all of half A, "
         "captured share = (fixed - rule) / (fixed - oracle) in the group, saving_per_query "
         "= share of queries x (fixed - rule) in the group (sums to the whole)", (
            "target", "oracle_stages", "share_of_queries", "oracle_saves", "rule",
            "dist_mean", "recall_mean", "captured_share", "saving_per_query"))],
    "baselines": [
        ("baselines (authors' code, half B): each method and its own plain HNSW at equal "
         "recall", ("target", "row", "setting", "recall_mean", "below_80", "below_target",
                    "plain_below_80", "plain_below_target", "dist_mean", "plain_dist_mean",
                    "dist_speedup_vs_plain", "fastest_plain", "time_speedup_vs_plain",
                    "time_speedup_per_pass", "bracket")),
        ("baselines: distances beside ours (committed pareto records, at exactly the target)",
         ("target", "row", "setting", "recall_mean", "dist_mean", "ours_recall_target_dist",
          "ours_recall_target_dist_speedup", "ours_one_shot_dist",
          "ours_one_shot_dist_speedup")),
        ("baselines: checks and knobs", ("target", "row", "knob", "ids_match_pipeline",
                                         "counts_reproduce", "recall_their_definition",
                                         "dist_layer0_mean", "query_features_share",
                                         "pass_spread", "refused"))],
    "baselines_plain": [("baselines: their plain HNSW at exactly the target (beside our "
                         "fixed ef's distances)", (
        "target", "dist_at_target", "ours_fixed_dist", "below_80_at_target",
        "below_target_at_target", "bracket"))],
    "baselines_setup": [("baselines: setup", ("source_darth", "source_lightgbm", "queries",
                                              "plain_variants_identical",
                                              "ids_stable_across_passes"))],
    "baselines_row_setup": [("baselines: rows (pipelines and memory, GiB)", (
        "row", "setting", "pipeline_reused", "pipeline_seconds", "peak_gib", "estimate_gib",
        "budget_gib", "rows_in_run", "refused"))],
    "diagnosis_plateau": [("diagnosis (half A): recall found only after more checkpoints "
                           "with no change than the longest horizon", (
        "max_horizon", "share_of_queries", "recall_per_query", "final_recall",
        "true_gain_recall_above_price_0", "true_gain_recall_at_price_0"))],
}
# The tuned steps print pareto's and disk's tables with a label column, the share of
# the oracle's saving on grid10's own grid, and the tail latency over fixed ef's.
TAIL_LATENCY = {
    "pareto": ("tail latency at the target, over fixed ef's",
               ("target", "policy", "svc_ms_p99_at_target", "p99_vs_fixed",
                "svc_ms_p999_at_target", "p999_vs_fixed", "bracket")),
    "disk": ("disk (modelled): tail latency at the target, over fixed ef's",
             ("target", "policy", "disk_ms_p99_at_target", "disk_p99_vs_fixed",
              "disk_ms_p999_at_target", "disk_p999_vs_fixed", "bracket"))}


def _tuned_columns(cols: tuple) -> tuple:
    out = cols[:2] + ("label",)
    for column in cols[2:]:
        out += (column, column + "_own_grid") if column.startswith("oracle_share") else (column,)
    return out


for _step in ("pareto", "disk"):
    TABLES[f"tuned_{_step}"] = [
        (f"tuned {title}; label: 'tuned' = a variant row, 'default' = a default row re-timed "
         "in the same passes; _own_grid: against the oracle on grid10's grid",
         _tuned_columns(cols))
        for title, cols in TABLES[_step][:1] + [TAIL_LATENCY[_step]] + TABLES[_step][1:]]
# tuned_caps_timed: tuned_pareto's first three tables (no oracle rows here), its pairs,
# the committed values it repeats, and what each row is.
TABLES[CAPS_TIMED] = [
    (f"tuned caps timed {title}; label: 'tuned' = a variant row, 'default' = a default row "
     "re-timed in the same passes; time speedups against fixed ef (no library rows here)",
     _tuned_columns(cols)) for title, cols in TABLES["pareto"][:1] + [TAIL_LATENCY["pareto"]]
    + TABLES["pareto"][1:2]]
TABLES[f"{CAPS_TIMED}_row"] = [("tuned caps timed: the rows (one_shot_cap<L>: L chosen for "
                                "one_shot by tuned_caps on half A)", (
    "policy", "label", "variant_of", "change", "max_list", "chosen_on", "chosen_at_targets",
    "choice_git_sha", "choice_committed_in", "live_matches_replay"))]
TABLES[f"{CAPS_TIMED}_v1_vs"] = [("tuned caps timed: Budget Beam v1 against each timed "
                                  "one-shot (paired)", (
    "target", "cost", "rival", "ratio", "verdict", "rival_p99_over_v1"))]
TABLES[f"{CAPS_TIMED}_chosen"] = [("tuned caps timed: v1 against one_shot at the cap tuned_caps "
                                   "chose for each target on half A (paired)", (
    "target", "cost", "chosen_cap", "status", "rival", "ratio", "verdict", "rival_p99_over_v1",
    "choice_git_sha", "choice_committed_in"))]
TABLES[f"{CAPS_TIMED}_committed"] = [("tuned caps timed: re-timed values beside the committed "
                                      "ones (another night; read, never recomputed)", (
    "target", "row", "cost", "value", "retimed", "baseline", "committed", "committed_baseline",
    "committed_git_sha", "committed_source"))]
TABLES[f"{CAPS_TIMED}_best"] = [("tuned caps timed --best: one_shot_best (R1 of Nov 17's rule "
                                 "in the committed tuned/best records, chosen on half A) "
                                 "timed, paired; counted_ratio: tuned/best's, copied", (
    "target", "pair", "cost", "policy", "rival", "best_status", "one_shot_chosen_status",
    "ratio", "verdict", "rival_p99_over_ours", "counted_cost", "counted_ratio",
    "best_git_sha"))]
# tuned_best (T1d): R1's half-A rule read once on half B, counted.
TABLES[BEST] = [("tuned best (counted, read once): one_shot_best = the (row, cap) of the "
                 "committed rival_choice record (R1 of Nov 17, chosen on half A), read on "
                 "half B", (
    "target", "chosen_row", "chosen_cap", "dist_a_at_target", "dist_b_at_target",
    "exp_b_at_target", "target_in_range", "bracket", "v1_dist_b_at_target",
    "one_shot_chosen_cap", "one_shot_chosen_dist_b_at_target", "run"))]
TABLES[f"{BEST}_vs"] = [("tuned best (counted, read once): paired over half-B queries", (
    "target", "pair", "cost", "policy", "row", "cap", "rival", "rival_row", "rival_cap",
    "ratio", "verdict", "target_in_range", "against_in_range"))]
TABLES[f"{BEST}_runs"] = [("tuned best: runs on this experiment (half B is read once; a "
                           "later run needs --again)", ("experiment", "n_runs"))]
# holdout (task F): frozen knobs, models and graph read once on a holdout query file.
TABLES[f"{HOLDOUT}_check"] = [("holdout: the file and the checks (refused if any fails)", (
    "holdout", "n_queries", "n_far", "near_cos", "traces_cached", "run"))]
TABLES[f"{HOLDOUT}_knob"] = [("holdout (a): each row at its half-A knob for the target "
                              "(never recalibrated), on the holdout queries", (
    "target", "policy", "read_status", "cap", "knob", "target_reachable", "recall_mean",
    "recall_gap_vs_target", "recall_p5", "below_80", "below_target", "dist_mean",
    "expansions_mean", "model_calls_mean"))]
TABLES[HOLDOUT] = [("holdout (b): counted work at exactly the target on the holdout queries "
                    "(whole candidate ladder)", (
    "target", "policy", "read_status", "cap", "dist_at_target", "exp_at_target",
    "target_in_range", "bracket", "draws_reaching_target", "dist_at_target_far",
    "n_ladder_points"))]
TABLES[f"{HOLDOUT}_vs"] = [("holdout (b, c): Budget Beam against each rival, paired over the "
                            "holdout queries (subset far: nearest training query below "
                            "cosine 0.98)", (
    "target", "rival", "cost", "subset", "rival_status", "rival_cap", "ratio", "verdict"))]
TABLES[CENSORED] = [("censored: one_shot's need labels (training traces; a query never at "
                      "recall 1 within the last list size is labelled twice it)", (
    "experiment", "k", "last_list_size", "n_train", "n_censored", "share_censored",
    "train_recall_at_last_mean"))]
TABLES[DISK_CHECK] = [("disk_check (counted): SSD search measured (this experiment's pareto) "
                        "over the source's modelled disk time (cpu + reads x t_read), at "
                        "exactly the target; point estimates of two runs, not paired", (
    "target", "policy", "measured_ms", "modelled_ms", "ratio", "modelled_cpu_ms",
    "measured_reads", "modelled_reads", "implied_read_ms", "t_read_ms", "same_ladder",
    "target_in_range"))]
TABLES[f"{HOLDOUT}_runs"] = [("holdout: runs on this holdout file (read once; a later run "
                              "needs --again)", ("experiment", "holdout", "n_runs"))]
NOTES = {
    "bracket": "bracket: recall points from the target to the nearest curve point below / "
               "above (at most 0.30 each); '(knob)': wider, but no knob of that policy gets "
               "closer; 'out of range': no knob reaches the target",
    "verdict": "verdict: ratio = the rival's cost / Budget Beam's; 'tie' when its 95% "
               "interval holds 1; 'unknown' when it has no interval",
    "ratio": "'[no interval]': a curve misses the target in more than 2.5% of bootstrap draws",
    "vs_v1": "vs_v1: v1's distances at the target / this row's (above 1: fewer distances "
             "than v1), paired over half-A queries",
    "captured_share": "captured_share: only a share of a saving where the oracle spends less "
                      "than fixed ef in that group (oracle_saves); where it spends more (deep "
                      "queries), read saving_per_query. Point estimates, no interval",
    "family": "family 'bound': rules that see the true recall (bb_exact, bb_done), not "
              "policies; they bound what knowing a query is finished is worth",
    "p99_vs_fixed": "p99_vs_fixed, p999_vs_fixed: the row's p99 (p99.9) latency over fixed "
                    "ef's, both at exactly the target (above 1: a longer tail), interval over "
                    "passes and queries",
    "disk_p99_vs_fixed": "disk_p99_vs_fixed, disk_p999_vs_fixed: as p99_vs_fixed, of "
                         "modelled disk latency",
    "rival_label": "rival_label: 'tuned' = a tuned row (one_shot_cap256, one_shot_grid10), "
                   "'default' = a default rule; against any_rule: the cheapest of all of them "
                   "(ratio = the rival's cost / v1's)",
    "rival_cap": "cap, rival_cap: the list size a search stops at the latest ('none': no cap); "
                 "chosen per target on half A; ratio = the rival's cost / ours",
    "dist_b": "dist_a, dist_b: distances at exactly the target on half A, half B; empty: that "
              "cap does not reach the target there",
    "against": "against: v1 or one_shot = the default row the tuned row changes (ratio = its "
               "cost / the tuned row's); best_rule = the cheapest other stopping rule at the "
               "target (ratio = the rival's cost / the tuned row's)",
    "setting": "setting: 'authors' = the authors' settings; 'not the authors' setting' = "
               "their method at a search budget they do not use (task B3)",
    "estimate_gib": "peak_gib: the pipeline's measured peak resident memory; estimate_gib: "
                    "estimated from two probes of their pipeline before it started "
                    "(official/memory.py); a row above budget_gib is refused, not started",
    "pareto_half_b_dist_speedup": "pareto_half_b_dist_speedup: half B, copied from the "
                                  "committed pareto record (v1 = budget_beam, one_shot), never "
                                  "recomputed; every other number of this table is half A",
    "vs_one_shot_same_n": "vs_one_shot_same_n: one_shot_n<N>'s distances at the target / "
                          "this row's, both fitted on the same N training queries, paired",
    "rival_p99_over_v1": "rival_p99_over_v1: the rival's p99 latency over v1's, both at "
                         "exactly the target (above 1: the rival has the longer tail), "
                         "interval over passes and queries",
    "status": "chosen_cap: one_shot's cap in the committed tuned_caps choice record of that "
              "target (chosen on half A, never re-chosen here); 256 and none are "
              "one_shot_cap256 and one_shot; 'not timed': a cap not given to --caps",
    "committed_source": "committed: copied from committed_source (pareto/ for budget_beam and "
                        "one_shot, tuned/pareto/ for one_shot_cap256, tuned/pairs/pareto/ for "
                        "v1_vs_one_shot_cap256), made on another night; its time speedup is "
                        "against the fastest plain search there (committed_baseline), here "
                        "against fixed ef",
    "draws_reaching_target": "draws_reaching_target: share of bootstrap draws in which the "
                             "curve reaches the target; '[no interval]': a curve misses it in "
                             "more than 2.5% of draws",
}


def _derived(column: str, record: dict):
    """Cells of the baselines tables that sit inside nested record fields."""
    if column == "on_source_graph_dist_speedup":  # counted: the source graph's pareto
        return (record.get("on_source_graph") or {}).get("dist_speedup_vs_fixed")
    if column in ("their_efs", "efs_missing"):  # counted check: lists of efSearch values
        return ",".join(str(ef) for ef in record.get(column) or []) or "none"
    ours = record.get("ours") or {}
    for policy in ("recall_target", "one_shot", "fixed"):
        row = ours.get(policy) or {}
        if column == f"ours_{policy}_dist":
            return row.get("dist_at_target")
        if column == f"ours_{policy}_dist_speedup":
            return row.get("dist_speedup_vs_fixed")
    if column.startswith("source_"):
        source = (record.get("source") or {}).get(column[len("source_"):]) or {}
        return f"{source.get('url')} @ {str(source.get('commit'))[:12]}" if source else None
    if column == "knob" and isinstance(record.get("knob"), dict):
        return " ".join(f"{k}={v}" for k, v in record["knob"].items())
    if column == "bracket" and "plain_bracket" in record:
        return record["plain_bracket"]
    if column == "row":
        return record.get("row") or record.get("method")
    if column == "setting" and "setting" not in record and record.get("kind") == "baselines":
        return "authors"  # B1/B2 records, made before rows had a setting field
    pipeline, mem = record.get("pipeline") or {}, record.get("memory") or {}
    gib = {"peak_gib": pipeline.get("peak_rss_bytes"), "estimate_gib": mem.get("estimate_bytes"),
           "budget_gib": record.get("memory_budget_bytes")}
    if column in gib:
        return None if gib[column] is None else round(gib[column] / 2**30, 2)
    if column in ("pipeline_reused", "pipeline_seconds"):
        return pipeline.get(column[len("pipeline_"):])
    if column in ("rows_in_run", "rows_run") and isinstance(record.get(column), list):
        return ",".join(record[column])
    return record.get(column)


# Columns that say where a value came from, never empty because a target is out of range.
PROVENANCE = ("chosen_cap", "status", "choice_git_sha", "choice_committed_in", "committed",
              "committed_baseline", "committed_git_sha", "committed_source")


def _out_of_range(column: str, record: dict) -> str | None:
    """A tuned record's empty cell at a target its row (or the row it is paired
    with) cannot reach."""
    if not str(record.get("kind", "")).startswith("tuned") or column in (
            "bracket", "target", "policy", "label", "cost", "against", "rival") + PROVENANCE:
        return None
    if record.get("target_in_range") is False:
        return "out of range"
    if record.get("against_in_range") is False:
        return f"{record.get('against')} out of range"
    return None


def _cell(column: str, record: dict) -> str:
    value = _derived(column, record)
    empty = value is None or (isinstance(value, float) and not np.isfinite(value)) or (
        column.endswith("_per_pass") and isinstance(value, list) and
        not any(v is not None and np.isfinite(v) for v in value))
    if empty:
        missing = _out_of_range(column, record)
        if missing is not None:
            return missing
    if column == "bracket":  # recall points from the target to the nearest point below/above
        if record.get("ran") is False:
            return "refused"
        if record.get("target_in_range") is False:
            return "out of range"
        if record.get("plain_in_range") is False:  # baselines: no efSearch reaches it
            return "plain out of range"
        if value is None:
            return "none"
        cell = f"{value['below'] * 100:.2f}/{value['above'] * 100:.2f}"
        return cell + " (knob)" if record.get("bracket_knob_limit") else cell
    if value is None:
        return ""
    if column.endswith("_per_pass"):  # the spread of one ratio over the passes
        finite = [v for v in value if v is not None and np.isfinite(v)]
        return f"{min(finite):.2f}-{max(finite):.2f}" if finite else "n/a"
    if isinstance(value, (tuple, list)) and column.startswith("us_"):  # microseconds
        if value[1] is None:
            return f"{value[0]:.4g} [no interval]"
        return f"{value[0]:.4g} [{value[1]:.4g}, {value[2]:.4g}]"
    if isinstance(value, (tuple, list)):  # (value, low, high): a ratio, or a share
        unit = "" if column.startswith("oracle_share") else "x"
        if value[1] is None:  # unbounded: the target is missed in too many draws
            return f"{value[0]:.2f}{unit} [no interval]"
        return f"{value[0]:.2f}{unit} [{value[1]:.2f}, {value[2]:.2f}]"
    if isinstance(value, float):
        return f"{value:.4g}" if np.isfinite(value) else "n/a"
    return str(value)


def _one_table(title: str, cols, records: list[dict]) -> list[str]:
    rows = [[_cell(c, r) for c in cols] for r in records]
    widths = [max(len(c), *(len(row[i]) for row in rows)) for i, c in enumerate(cols)]
    lines = [f"== {title} ==", "  ".join(c.ljust(w) for c, w in zip(cols, widths))]
    lines += ["  ".join(v.ljust(w) for v, w in zip(row, widths)) for row in rows]
    lines += [note for column, note in NOTES.items() if column in cols]
    return lines


# Under the equal-tail tables when the records are at k = 1 (DECISIONS 54).
TAIL_KINDS = ("pareto_tail", "tuned_pareto_tail")
TAIL_AT_K1 = ("k = 1: per-query recall is 0 or 1, so the share below 0.8 is one minus the "
              "mean recall and matching on it repeats the equal-mean view; recall_p5 is 0 or "
              "1 at every curve point")


def _record_k(records: list[dict]) -> int | None:
    ks = {r["config"].get("k") for r in records if isinstance(r.get("config"), dict)}
    return ks.pop() if len(ks) == 1 else None


def format_table(step: str, records: list[dict], k: int | None = None) -> str:
    """Every table for the records of one step, grouped by record kind. `k`
    defaults to the k in the records' configs (records read back from JSON)."""
    k = _record_k(records) if k is None else k
    kinds = list(dict.fromkeys(r.get("kind", step) for r in records)) or [step]
    blocks = []
    for kind in kinds:
        group = [r for r in records if r.get("kind", step) == kind]
        for title, cols in TABLES.get(kind, TABLES.get(step, [])):
            lines = _one_table(title, cols, group)
            if kind in TAIL_KINDS and k == 1:
                lines.append(TAIL_AT_K1)
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _save_table(workspace, step: str, records: list[dict]) -> None:
    table = format_table(step, records, workspace.config.k)
    print("\n" + table)
    # Keep the latest table of each step next to its JSON records.
    sub = (f"{HOLDOUT}/{holdout_name(workspace.config)}" if step == HOLDOUT else
           FOLDERS.get(step, step))
    folder = workspace.config.results_dir / sub
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "table.txt").write_text(table + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Budget Beam experiments")
    parser.add_argument("config", help="path to an experiment YAML file")
    parser.add_argument("--steps", nargs="+", default=["offline"], choices=list(STEPS))
    parser.add_argument("--rows", nargs="+", choices=[row.name for row in ROWS],
                        help="baselines: the rows to run (default: all); others keep their "
                             "records")
    parser.add_argument("--ablate-rows", nargs="+", choices=filter_names(),
                        help="ablate: write only these rows (and depth, rival_choice, "
                             "boot_spread); v1 is read and must equal its committed records, "
                             "every other record is kept; 'v1' alone writes v1's records "
                             "where there are none (DECISIONS 73)")
    parser.add_argument("--caps", nargs="+", type=int,
                        help=f"{CAPS_TIMED} (required there): the caps to time, each one "
                             "that tuned_caps chose for one_shot at some curve target")
    parser.add_argument("--best", action="store_true",
                        help=f"{CAPS_TIMED}: also time one_shot_best (the committed tuned/best "
                             "rules at 0.90 to 0.97, default grid only; T2b)")
    parser.add_argument("--plan-only", action="store_true",
                        help=f"pareto and {CAPS_TIMED}: print the ladder plan and run-time "
                             "estimate, then stop (times no ladder, writes nothing)")
    parser.add_argument("--again", action="store_true",
                        help=f"{BEST}: read half B again although the step has run on this "
                             f"experiment before; {HOLDOUT}: read the holdout file again "
                             "(the records say which run they are)")
    parser.add_argument("--provisional", action="store_true",
                        help=f"{OVERHEAD}: label the records '{PROVISIONAL}' (a machine "
                             "that is not quiet)")
    parser.add_argument("--memory-gb", type=float, default=None,
                        help="baselines: refuse a pipeline estimated above this peak "
                             "(default: physical memory minus 3 GiB)")
    args = parser.parse_args()

    state = code_state()  # warns once if the tree has uncommitted changes
    print(f"commit {state['git_sha']}{' (dirty)' if state['git_dirty'] else ''}")
    config = load_config(args.config)
    if "baselines" in args.steps and config.k != BASELINES_K:
        parser.error(f"the baselines step runs at k = {BASELINES_K} only (config k = "
                     f"{config.k}); see docs/BASELINES.md")
    if CAPS_TIMED in args.steps and not args.caps:
        parser.error(f"{CAPS_TIMED} needs --caps (for example --caps 48 64 128)")
    if args.plan_only and set(args.steps) - {"pareto", CAPS_TIMED}:
        parser.error(f"--plan-only is for pareto and {CAPS_TIMED} only")
    if config.storage and refused_steps(args.steps):
        parser.error(f"storage {config.storage} runs {', '.join(SSD_STEPS)} only, not "
                     f"{', '.join(refused_steps(args.steps))}: counted steps would repeat "
                     f"{config.graph_from}'s records, and the other timed steps have no SSD "
                     "path (docs/DESIGN.md, Disk)")
    bundle_only = set(args.steps) <= BUNDLE_STEPS
    try:
        workspace = open_bundle_workspace(config) if bundle_only else open_workspace(config)
    except StorageRefused as err:
        raise SystemExit(f"refused: {err} (nothing written)") from err
    refused = []
    for step in args.steps:
        if args.plan_only and step == "pareto":
            plan_pareto(workspace)  # times nothing, writes nothing
            continue
        try:
            options = ({"rows": args.rows, "memory_gb": args.memory_gb}
                       if step == "baselines" else
                       dict({"caps": args.caps},
                            **({"best": True} if args.best else {}),
                            **({"plan_only": True} if args.plan_only else {}))
                       if step == CAPS_TIMED else
                       {"again": args.again} if step in (BEST, HOLDOUT) else
                       {"provisional": args.provisional} if step == OVERHEAD else
                       {"only": args.ablate_rows} if step == "ablate" else {})
            records = STEPS[step](workspace, **options)
            if options.get("plan_only"):
                continue
        except BracketError as err:
            if err.records:
                _save_table(workspace, step, err.records)
            raise SystemExit(f"{step} failed: {err}") from err
        except (TimingsRefused, CapsRefused, BestRefused, OverheadRefused,
                HoldoutRefused, CensoredRefused, DiskCheckRefused) as err:  # nothing written; later steps run
            print(err)
            refused.append(step)
            continue
        _save_table(workspace, step, records)
    if refused:
        raise SystemExit(f"refused: {', '.join(refused)} (nothing written for them)")


if __name__ == "__main__":
    main()
