"""
rq2_eval.py  -  RQ2 (paraphrasing robustness) evaluation for Group 17.

Use from the MAIN notebook, after the models are fitted on `trn`:

    import rq2_eval as rq2
    R = rq2.run(
        models={"LR": fm, "NB": nb_model, "RF": rf_model},   # fitted mp() pipelines
        te=te, trn=trn,
        para_path="rq2_paraphrased_final.csv",
        strip=strip, mask=mask, af=af, num_cols=nc,           # functions / lists from the notebook
        style_dep={"LR": 0.818, "NB": ..., "RF": ...},        # style+lexicon-only val macro-F1 (Block 2)
        review_path="rq2_review_sheet_filled.csv",            # optional, after manual review
    )

What it does
  1. Rebuilds every feature from the PARAPHRASED title/lead with the notebook's own af()
     (so style + lexicon features really change), and runs the already-fitted models on it.
  2. Reports macro-F1 before/after (same articles), flip rate, harmful/helpful flips,
     mean change in P(fake) and in confidence, with bootstrap 95% CIs.
  3. Control: a rule-based "style flattening" of the ORIGINAL text (no rewording).
     Paraphrase flips >> control flips  -> wording matters, not just style.
     Paraphrase flips ~= control flips  -> the effect is mostly the style channel.
  4. Mechanism: style-feature drift, LR logit decomposition (text vs style part).
  5. Subgroups: length tercile, original-confidence bin, style-shift tercile.
  6. Hypothesis test: does flip rate follow each model's style-dependence score?
  7. Fidelity summary (similarity, number preservation, manual review) + a high-fidelity
     sensitivity run.
Nothing here refits anything: the models stay fitted on the training set only.
"""
import os
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

PARA_KEEP = ["title_para", "lead_para", "para_ok", "title_sim", "lead_sim", "num_kept", "ent_kept"]


# ----------------------------------------------------------------------------- helpers
def style_only_f1(mp, make_clf, trn, va):
    """Block-2 helper: validation macro-F1 of a model using ONLY style + lexicon features."""
    m = mp(make_clf(), tcol=None).fit(trn, trn["label"])
    return f1_score(va["label"], m.predict(va), average="macro")


def _mf1(y, p):
    f = []
    for c in (0, 1):
        tp = ((p == c) & (y == c)).sum()
        fp = ((p == c) & (y != c)).sum()
        fn = ((p != c) & (y == c)).sum()
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def flatten_style(t):
    """Control: remove emphasis (ALL-CAPS, '!') WITHOUT changing the wording."""
    if not t:
        return t
    t = t.replace("!", ".")
    letters = [c for c in t if c.isalpha()]
    word = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        return word.sub(lambda m: m.group(0).capitalize(), t)       # SHOUTING TITLE -> Title Case
    return re.sub(r"\b[A-Z]{5,}\b", lambda m: m.group(0).capitalize(), t)  # BREAKING -> Breaking


def _clean(t, strip, mask):
    return mask(strip(t)) if isinstance(t, str) and t.strip() else ""


def build_variant(label, title, lead, strip, mask, af, cap_words=150):
    """Title/lead text -> full feature frame, using the notebook's own preprocessing + af().
    The same strip()+mask() cues removal is re-applied (a paraphraser could re-introduce a date).
    Paraphrased leads are capped at `cap_words` (default 150, must match LEAD_CAP in the Colab notebook); the 3-sentence rule is NOT re-applied
    (a paraphraser may split sentences, and cutting would drop content)."""
    t = [_clean(x, strip, mask) for x in title]
    l = [" ".join(_clean(x, strip, mask).split()[:cap_words]) for x in lead]
    d = pd.DataFrame({"title": t, "lead": l, "label": np.asarray(label)})
    d["raw_title"], d["raw_lead"] = d["title"], d["lead"]
    d["input"] = [f"{a}. {b}" if a else b for a, b in zip(d["title"], d["lead"])]
    return af(d)


def compare(m, base, var, n_boot=1000, seed=0):
    """Fitted pipeline m, same articles before (base) and after (var)."""
    y = base["label"].values.astype(int)
    p0, p1 = m.predict_proba(base)[:, 1], m.predict_proba(var)[:, 1]
    y0, y1 = np.asarray(m.predict(base)), np.asarray(m.predict(var))
    flip, c0, c1 = y0 != y1, y0 == y, y1 == y
    conf0, conf1 = np.maximum(p0, 1 - p0), np.maximum(p1, 1 - p1)
    n = len(y)
    rng = np.random.default_rng(seed)
    d_f1, fr = [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d_f1.append(_mf1(y[i], y1[i]) - _mf1(y[i], y0[i]))
        fr.append(flip[i].mean())
    return {
        "n": n,
        "macroF1_orig": _mf1(y, y0), "macroF1_new": _mf1(y, y1),
        "dF1": _mf1(y, y1) - _mf1(y, y0),
        "dF1_lo": np.percentile(d_f1, 2.5), "dF1_hi": np.percentile(d_f1, 97.5),
        "acc_orig": c0.mean(), "acc_new": c1.mean(),
        "flip_rate": flip.mean(), "flip_lo": np.percentile(fr, 2.5), "flip_hi": np.percentile(fr, 97.5),
        "harmful_flips": (c0 & ~c1).mean(), "helpful_flips": (~c0 & c1).mean(),
        "flip_rate_fake": flip[y == 1].mean(), "flip_rate_real": flip[y == 0].mean(),
        "mean_dP_fake_on_fake": (p1 - p0)[y == 1].mean(), "mean_dP_fake_on_real": (p1 - p0)[y == 0].mean(),
        "mean_abs_dP": np.abs(p1 - p0).mean(), "mean_d_confidence": (conf1 - conf0).mean(),
    }


def style_drift(base, var, num_cols):
    rows = []
    for c in num_cols:
        for lab, nm in [(0, "real"), (1, "fake")]:
            a = base.loc[base["label"].values == lab, c].astype(float).mean()
            b = var.loc[var["label"].values == lab, c].astype(float).mean()
            rows.append({"feature": c, "class": nm, "orig": a, "paraphrased": b,
                         "change_%": 100 * (b - a) / a if a else np.nan})
    return pd.DataFrame(rows)


def logit_decomposition(model, base, var):
    """Linear models only: split the change in the logit into text / style+lexicon / title-kind parts."""
    feats, clf = model.named_steps["features"], model.named_steps["clf"]
    names, w = feats.get_feature_names_out(), np.asarray(clf.coef_).ravel()
    D = sp.csr_matrix(feats.transform(var)) - sp.csr_matrix(feats.transform(base))
    y = base["label"].values.astype(int)
    rows = []
    for blk, nm in [("text", "TF-IDF text"), ("num", "style + lexicon"), ("cat", "title kind")]:
        idx = np.array([i for i, n in enumerate(names) if n.startswith(blk + "__")])
        if len(idx) == 0:
            continue
        dz = np.asarray(D[:, idx] @ w[idx]).ravel()
        rows.append({"block": nm, "mean_|dz|": np.abs(dz).mean(),
                     "mean_dz_on_fake": dz[y == 1].mean(), "mean_dz_on_real": dz[y == 0].mean()})
    return pd.DataFrame(rows)


def subgroup_table(models, base, var, num_cols, train_std):
    y = base["label"].values.astype(int)
    z = pd.DataFrame({c: np.abs(var[c].astype(float).values - base[c].astype(float).values) / max(train_std[c], 1e-9)
                      for c in num_cols}).fillna(0).sum(axis=1)
    groups = {
        "length (title+lead words)": pd.qcut((base["title_n_words"] + base["lead_n_words"]).rank(method="first"),
                                             3, labels=["short", "medium", "long"]),
        "style shift (paraphrase)": pd.qcut(z.rank(method="first"), 3, labels=["low", "mid", "high"]),
    }
    rows = []
    for nm, m in models.items():
        flip = np.asarray(m.predict(base)) != np.asarray(m.predict(var))
        p0 = m.predict_proba(base)[:, 1]
        conf = pd.cut(np.maximum(p0, 1 - p0), [0.5, 0.7, 0.9, 1.0], include_lowest=True,
                      labels=["0.5-0.7", "0.7-0.9", "0.9-1.0"])
        for gname, g in {**groups, "original confidence": conf}.items():
            g = pd.Series(np.asarray(g), dtype="object")
            for lvl in pd.unique(g.dropna()):
                msk = (g == lvl).values
                rows.append({"model": nm, "grouping": gname, "group": lvl, "n": int(msk.sum()),
                             "flip_rate": flip[msk].mean() if msk.sum() else np.nan})
    return pd.DataFrame(rows)


def fidelity_summary(para, review_path=None, min_sim=0.85):
    print("== paraphrase fidelity ==")
    print(f"articles: {len(para)}   usable (para_ok): {int(para['para_ok'].sum())}")
    bad = pd.concat([para.loc[~para["para_ok"], "lead_status"], para.loc[~para["para_ok"], "title_status"]])
    if len(bad):
        print("failure reasons:", bad[bad.ne("ok") & bad.ne("skip-empty")].value_counts().to_dict())
    ok = para[para["para_ok"]]
    for c in ["title_sim", "lead_sim", "num_kept", "ent_kept"]:
        v = pd.to_numeric(ok[c], errors="coerce")
        print(f"  {c:9s} mean {v.mean():.3f}  median {v.median():.3f}  min {v.min():.3f}")
    print(f"  lead_sim < {min_sim}: {(pd.to_numeric(ok['lead_sim']) < min_sim).mean() * 100:.1f}% of usable articles")
    out = {"review": None}
    if review_path and os.path.exists(review_path):
        r = pd.read_csv(review_path, keep_default_na=False)
        v = r["verdict"].astype(str).str.strip().str.upper().str[:1]
        v = v[v.isin(["Y", "P", "N"])]
        if len(v):
            vc = v.value_counts()
            print(f"manual review ({len(v)} rated): meaning preserved Y={vc.get('Y', 0)}, "
                  f"minor drift P={vc.get('P', 0)}, changed N={vc.get('N', 0)}  "
                  f"-> {100 * vc.get('Y', 0) / len(v):.0f}% clean, {100 * (vc.get('Y', 0) + vc.get('P', 0)) / len(v):.0f}% clean or minor")
            out["review"] = vc.to_dict()
    return out


# ----------------------------------------------------------------------------- main entry
def run(models, te, trn, para_path, strip, mask, af, num_cols, style_dep=None,
        review_path=None, min_sim=0.85, out_dir="figs", n_boot=1000, show=True, cap_words=150):
    os.makedirs(out_dir, exist_ok=True)
    para = pd.read_csv(para_path, keep_default_na=False)
    for c in ["title_sim", "lead_sim", "num_kept", "ent_kept"]:
        para[c] = pd.to_numeric(para[c], errors="coerce")
    para["para_ok"] = para["para_ok"].astype(str).str.lower().isin(["true", "1"])

    tt = te.drop_duplicates("input").set_index("input")
    missing = ~para["input"].isin(tt.index)
    assert not missing.any(), f"{int(missing.sum())} sample rows are not in te (is `te` the same test split?)"
    base_all = tt.loc[para["input"]].reset_index()
    base_all["label"] = base_all["label"].astype(int)
    assert (base_all["label"].values == para["label"].values).all(), "label mismatch between sample and te"

    # ---- sanity: the rebuild path must reproduce the original predictions when nothing is changed
    ident = build_variant(base_all["label"], base_all["title"], base_all["lead"], strip, mask, af, cap_words=cap_words)
    print("== sanity check: unchanged text through the rebuild path ==")
    for nm, m in models.items():
        f = (np.asarray(m.predict(base_all)) != np.asarray(m.predict(ident))).mean()
        print(f"  {nm}: {f * 100:.2f}% predictions differ (should be ~0)")

    ok = para["para_ok"].values
    base = base_all[ok].reset_index(drop=True)
    p_ok = para[ok].reset_index(drop=True)
    var_para = build_variant(base["label"], p_ok["title_para"], p_ok["lead_para"], strip, mask, af, cap_words=cap_words)
    var_ctrl = build_variant(base["label"], [flatten_style(x) for x in base["title"]],
                             [flatten_style(x) for x in base["lead"]], strip, mask, af, cap_words=cap_words)
    print(f"\nusing {len(base)} usable articles "
          f"({int((base['label'] == 0).sum())} real / {int((base['label'] == 1).sum())} fake)\n")
    fidelity_summary(para, review_path, min_sim)

    # ---- main table
    rows = []
    for vname, var in [("paraphrase", var_para), ("control: style flattening only", var_ctrl)]:
        for nm, m in models.items():
            rows.append({"variant": vname, "model": nm, **compare(m, base, var, n_boot)})
    main = pd.DataFrame(rows)
    cols = ["variant", "model", "n", "macroF1_orig", "macroF1_new", "dF1", "dF1_lo", "dF1_hi",
            "flip_rate", "flip_lo", "flip_hi", "harmful_flips", "helpful_flips",
            "flip_rate_fake", "flip_rate_real", "mean_dP_fake_on_fake", "mean_dP_fake_on_real",
            "mean_abs_dP", "mean_d_confidence"]
    main = main[cols]
    print("\n== MAIN RESULT (same articles before/after; 95% bootstrap CIs) ==")
    print(main.round(4).to_string(index=False))

    # ---- high-fidelity sensitivity
    hf = ((p_ok["lead_sim"] >= min_sim) & ((p_ok["title"] == "") | (p_ok["title_sim"].isna()) |
                                            (p_ok["title_sim"] >= min_sim))).values
    sens = None
    if hf.sum() >= 50:
        b2, v2 = base[hf].reset_index(drop=True), var_para[hf].reset_index(drop=True)
        sens = pd.DataFrame([{"model": nm, **compare(m, b2, v2, n_boot)} for nm, m in models.items()])[
            ["model", "n", "macroF1_orig", "macroF1_new", "dF1", "flip_rate", "harmful_flips"]]
        print(f"\n== sensitivity: only paraphrases with similarity >= {min_sim} ({int(hf.sum())} articles) ==")
        print(sens.round(4).to_string(index=False))

    # ---- mechanism
    drift = style_drift(base, var_para, num_cols)
    print("\n== style-feature drift caused by paraphrasing (class means) ==")
    print(drift.round(4).to_string(index=False))
    decomp = {}
    for nm, m in models.items():
        if hasattr(m.named_steps["clf"], "coef_"):
            decomp[nm] = logit_decomposition(m, base, var_para)
            print(f"\n== {nm}: where does the logit change come from? (z>0 = fake) ==")
            print(decomp[nm].round(4).to_string(index=False))

    # ---- subgroups
    std = trn[num_cols].astype(float).std().to_dict()
    sub = subgroup_table(models, base, var_para, num_cols, std)
    print("\n== flip rate by subgroup (paraphrase) ==")
    print(sub.pivot_table(index=["grouping", "group"], columns="model", values="flip_rate").round(3).to_string())

    # ---- hypothesis: flip rate vs style dependence
    hyp = None
    if style_dep:
        pr = main[main["variant"] == "paraphrase"].set_index("model")
        hyp = pd.DataFrame({"style_only_F1": pd.Series(style_dep), "flip_rate": pr["flip_rate"],
                            "dF1": pr["dF1"], "mean_abs_dP": pr["mean_abs_dP"]}).dropna()
        print("\n== hypothesis: is the effect larger for more style-dependent models? ==")
        print(hyp.round(4).to_string())
        if len(hyp) >= 3:
            rho = spearmanr(hyp["style_only_F1"], hyp["flip_rate"])[0]
            print(f"Spearman rho (style-only F1 vs flip rate) = {rho:.2f}  "
                  f"[only {len(hyp)} models: read it as a rank ordering, not as a significance test]")

    # ---- figures
    names = list(models)
    x = np.arange(len(names))
    pa, ct = main[main["variant"] == "paraphrase"].set_index("model"), main[main["variant"] != "paraphrase"].set_index("model")

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.bar(x - 0.27, pa.loc[names, "macroF1_orig"], 0.27, label="original")
    ax.bar(x, pa.loc[names, "macroF1_new"], 0.27, label="paraphrased")
    ax.bar(x + 0.27, ct.loc[names, "macroF1_new"], 0.27, label="style flattened (control)")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("macro-F1 (same articles)")
    lo = min(pa["macroF1_new"].min(), ct["macroF1_new"].min(), pa["macroF1_orig"].min())
    ax.set_ylim(max(0, lo - 0.08), 1.0); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(f"{out_dir}/rq2_f1_before_after.png", dpi=300, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for k, (t, lab) in enumerate([(pa, "paraphrase"), (ct, "style flattening (control)")]):
        v = t.loc[names, "flip_rate"].values * 100
        err = np.vstack([v - t.loc[names, "flip_lo"].values * 100, t.loc[names, "flip_hi"].values * 100 - v])
        ax.bar(x + (k - 0.5) * 0.35, v, 0.35, yerr=err, capsize=3, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("prediction flip rate (%)")
    ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(f"{out_dir}/rq2_flip_rates.png", dpi=300, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)

    if hyp is not None and len(hyp):
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        ax.scatter(hyp["style_only_F1"], hyp["flip_rate"] * 100, s=60)
        for nm, r in hyp.iterrows():
            ax.annotate(nm, (r["style_only_F1"], r["flip_rate"] * 100), textcoords="offset points", xytext=(5, 5))
        ax.set_xlabel("style-dependence (style+lexicon-only val macro-F1)")
        ax.set_ylabel("paraphrase flip rate (%)"); fig.tight_layout()
        fig.savefig(f"{out_dir}/rq2_style_vs_flips.png", dpi=300, bbox_inches="tight")
        if show: plt.show()
        plt.close(fig)

    groupings = list(sub["grouping"].unique())
    fig, axes = plt.subplots(1, len(groupings), figsize=(3.2 * len(groupings), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, g in zip(axes, groupings):
        s = sub[sub["grouping"] == g]
        order = list(pd.unique(s["group"]))
        w = 0.8 / len(names)
        for k, nm in enumerate(names):
            v = s[s["model"] == nm].set_index("group").reindex(order)["flip_rate"].values * 100
            ax.bar(np.arange(len(order)) + (k - (len(names) - 1) / 2) * w, v, w, label=nm)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, fontsize=7)
        ax.set_title(g, fontsize=8)
    axes[0].set_ylabel("flip rate (%)"); axes[0].legend(fontsize=7); fig.tight_layout()
    fig.savefig(f"{out_dir}/rq2_subgroups.png", dpi=300, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)

    return {"main": main, "sensitivity": sens, "drift": drift, "decomposition": decomp,
            "subgroups": sub, "hypothesis": hyp, "base": base, "para_frame": var_para, "control_frame": var_ctrl}


def show_examples(para, k=8, seed=1):
    """Eyeball a few paraphrases (useful for the report's qualitative paragraph)."""
    s = para[para["para_ok"]].sample(k, random_state=seed)
    for _, r in s.iterrows():
        print(f"[{'FAKE' if int(r['label']) == 1 else 'REAL'}  lead_sim={r['lead_sim']:.2f}]")
        print("  T0:", r["title"]); print("  T1:", r["title_para"])
        print("  L0:", r["lead"][:300]); print("  L1:", r["lead_para"][:300]); print()
