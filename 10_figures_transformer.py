"""
Generate XGBoost vs. DistilBERT comparison figures.
  Fig 6a -- F1 per class: 4 bars (XGB unscrubbed/scrubbed, BERT unscrubbed/scrubbed)
  Fig 6b -- SAS per class: XGBoost vs DistilBERT (both arms)
  Fig 6c -- Macro-F1 summary table printed to stdout

Requires: classification_results.pkl, alignment_results.pkl,
          transformer_results.pkl, transformer_alignment.pkl
Output: fig6_model_comparison.png
"""
import os, pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size":   11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":  150,
})

C_XGB_U  = "#264653"
C_XGB_S  = "#2a9d8f"
C_BERT_U = "#e76f51"
C_BERT_S = "#e9c46a"

CLASS_ORDER = ["depression", "anxiety", "ptsd", "social_anxiety", "control"]
LABEL = {
    "anxiety":       "Anxiety",
    "control":       "Control",
    "depression":    "Depression",
    "ptsd":          "PTSD",
    "social_anxiety":"Social\nAnxiety",
}


def load(fname):
    with open(os.path.join(BASE, fname), "rb") as f:
        return pickle.load(f)


clf_xgb   = load("classification_results.pkl")
align_xgb = load("alignment_results.pkl")
clf_bert  = load("transformer_results.pkl")
align_bert = load("transformer_alignment.pkl")


# ── Figure 6 — two panels ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("XGBoost vs. DistilBERT: Classification F1 and Clinical Alignment (k=50)",
             fontweight="bold", y=1.01)

x = np.arange(len(CLASS_ORDER))
w = 0.18

# ── Panel (a): F1 per class ───────────────────────────────────────────────────
ax = axes[0]

xgb_u  = [clf_xgb["unscrubbed"]["report"][c]["f1-score"]  for c in CLASS_ORDER]
xgb_s  = [clf_xgb["scrubbed"]["report"][c]["f1-score"]    for c in CLASS_ORDER]
bert_u = [clf_bert["unscrubbed"]["report"][c]["f1-score"] for c in CLASS_ORDER]
bert_s = [clf_bert["scrubbed"]["report"][c]["f1-score"]   for c in CLASS_ORDER]

ax.bar(x - 1.5*w, xgb_u,  w, color=C_XGB_U,  label="XGBoost — unscrubbed", zorder=3)
ax.bar(x - 0.5*w, xgb_s,  w, color=C_XGB_S,  label="XGBoost — scrubbed",   zorder=3)
ax.bar(x + 0.5*w, bert_u, w, color=C_BERT_U, label="DistilBERT — unscrubbed", zorder=3)
ax.bar(x + 1.5*w, bert_s, w, color=C_BERT_S, label="DistilBERT — scrubbed",   zorder=3)

ax.set_xticks(x)
ax.set_xticklabels([LABEL[c] for c in CLASS_ORDER], fontsize=10)
ax.set_ylim(0, 1.05)
ax.set_ylabel("F1")
ax.set_title("(a) Per-class F1", fontsize=12, pad=8)
ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower right")

# value labels on top of each bar
for bars in [ax.patches[i*len(CLASS_ORDER):(i+1)*len(CLASS_ORDER)]
             for i in range(4)]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                f"{h:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)

# ── Panel (b): SAS comparison — scrubbed arm ─────────────────────────────────
ax = axes[1]

sas_xgb_u  = [align_xgb["scores"]["unscrubbed"][c]["SAS"] for c in CLASS_ORDER]
sas_xgb_s  = [align_xgb["scores"]["scrubbed"][c]["SAS"]   for c in CLASS_ORDER]
sas_bert_u = [align_bert["unscrubbed"][c]["SAS"]           for c in CLASS_ORDER]
sas_bert_s = [align_bert["scrubbed"][c]["SAS"]             for c in CLASS_ORDER]

ax.bar(x - 1.5*w, sas_xgb_u,  w, color=C_XGB_U,  label="XGBoost — unscrubbed", zorder=3)
ax.bar(x - 0.5*w, sas_xgb_s,  w, color=C_XGB_S,  label="XGBoost — scrubbed",   zorder=3)
ax.bar(x + 0.5*w, sas_bert_u, w, color=C_BERT_U, label="DistilBERT — unscrubbed", zorder=3)
ax.bar(x + 1.5*w, sas_bert_s, w, color=C_BERT_S, label="DistilBERT — scrubbed",   zorder=3)

ax.set_xticks(x)
ax.set_xticklabels([LABEL[c] for c in CLASS_ORDER], fontsize=10)
ax.set_ylim(0, 0.85)
ax.set_ylabel("Symptom Alignment Score (SAS)")
ax.set_title("(b) Clinical Alignment Score (SAS) by model and arm", fontsize=12, pad=8)
ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")

fig.tight_layout()
out = os.path.join(BASE, "fig6_model_comparison.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved {out}")


# ── Summary table to stdout ───────────────────────────────────────────────────
def macro(clf, arm):
    return clf[arm]["report"]["macro avg"]["f1-score"]

print("\n=== Macro-F1 Summary ===")
print(f"{'Model':<20} {'Unscrubbed':>12} {'Scrubbed':>10} {'Delta':>8}")
print("-" * 52)
print(f"{'XGBoost':<20} {macro(clf_xgb,'unscrubbed'):>12.3f} "
      f"{macro(clf_xgb,'scrubbed'):>10.3f} "
      f"{macro(clf_xgb,'scrubbed')-macro(clf_xgb,'unscrubbed'):>8.3f}")
print(f"{'DistilBERT':<20} {macro(clf_bert,'unscrubbed'):>12.3f} "
      f"{macro(clf_bert,'scrubbed'):>10.3f} "
      f"{macro(clf_bert,'scrubbed')-macro(clf_bert,'unscrubbed'):>8.3f}")

print("\n=== SAS (scrubbed) Summary ===")
print(f"{'Class':<18} {'XGBoost':>10} {'DistilBERT':>12}")
print("-" * 42)
for c in CLASS_ORDER:
    xs = align_xgb["scores"]["scrubbed"][c]["SAS"]
    bs = align_bert["scrubbed"][c]["SAS"]
    print(f"{c:<18} {xs:>10.4f} {bs:>12.4f}")

print("\nDone.")
