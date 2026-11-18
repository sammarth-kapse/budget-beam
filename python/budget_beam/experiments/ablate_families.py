"""Rows of the `ablate` step added by tasks R1 (family "rival") and IMP-B (families
"signal" and "final"); `ablate_rows.ablations()` lists them after the E8 and IMP-A rows."""
from __future__ import annotations

from . import ablate_final as FN
from . import ablate_rival as RV
from . import ablate_signal as SG
from .ablate_spec import CAP, Ablation


def signal_rows() -> list[Ablation]:
    """Task IMP-B: new inputs in the change columns (and their one-shot twins), and the
    p_final classifier rows."""
    A, f = Ablation, SG.FAMILY
    rows = []
    for n, text in SG.TEXT.items():
        rows += [A(n, f, f"change columns hold {text}", signal=n),
                 A(f"{n}_h1", f, f"change columns hold {text}; horizons (1,)", signal=n,
                   horizons=(1,))]
    for n in SG.TWINS:
        rows += [A(f"one_shot_{n}", f, f"one_shot, need model on {n}'s columns",
                   kind="one_shot", signal=n),
                 A(f"one_shot_cap256_{n}", f, f"one_shot with max_list {CAP}, need model on "
                   f"{n}'s columns", kind="one_shot", signal=n, max_list=CAP)]
    rows += [A(n, FN.FAMILY, f"recall-target path on a classifier of 'recall never rises "
               f"after this checkpoint', weight {w:g} on label-0 rows", kind="final",
               final_weight=w) for n, w in FN.WEIGHTS.items()]
    return rows


def signal_zero() -> Ablation:
    """The signal path with all seven columns 0: the committed no_change row."""
    return Ablation(SG.ZERO, SG.FAMILY, "change columns all 0 through the signal path",
                    signal=SG.ZERO)


def rival_rows() -> list[Ablation]:
    """Task R1: one_shot with one thing changed, and v1 and one_shot on resamples."""
    A, f = Ablation, RV.FAMILY
    rows = [A(n, f, f"one_shot, need model label: {text}", kind="one_shot", label=n)
            for n, text in RV.LABELS.items()]
    rows += [A(n, f, f"one_shot, need model fitted with quantile loss at {q}",
               kind="one_shot", quantile=q) for n, q in RV.QUANTILES.items()]
    rows += [A(n, f, f"one_shot, need model {t} trees x {leaves} leaves", kind="one_shot",
               trees_leaves=(t, leaves)) for n, (t, leaves) in RV.SIZES.items()]
    rows += [A(n, f, f"one_shot predicting once at L = {L}: checkpoints the default grid "
               f"from {L} on, retraced, list sizes {L} to the last", kind="one_shot", grid=n)
             for n, L in RV.AT.items()]
    rows += [A(RV.boot_name(i), f, f"v1's gain model on bootstrap resample {i} of the "
               "training queries", boot=i) for i in RV.BOOTS]
    rows += [A(RV.one_shot_boot_name(i), f, f"one_shot's need model on bootstrap resample "
               f"{i} of the training queries", kind="one_shot", boot=i) for i in RV.BOOTS]
    return rows
