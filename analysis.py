# %% [markdown]
# # Anatomy of the Modern Breach: analysis
#
# Every number and chart in Parts one and two of the write-up comes from this file.
#
# **Data:** VERIS Community Database (VCDB), the public incident dataset maintained by
# Verizon's RISK team (github.com/vz-risk/VCDB). This run uses the CSV export downloaded
# in December 2026: 11,730 incidents.
#
# **Definitions**
# - *Confirmed breach*: `attribute.confidentiality.data_disclosure = Yes`.
# - *Human element*: the breach involves at least one Error, Misuse or Social action.
#   (Verizon's DBIR uses a broader definition that also counts stolen-credential use, so
#   the two figures are close but not the same measure.)
# - *Analysis window*: incidents from 2010 to 2019. These are the densest years in VCDB
#   and were coded by human analysts. Most records after 2022 are recent additions encoded
#   with AI assistance, and the years before 2010 are sparse.

# %%
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from pathlib import Path

DATA = Path("data/vcdb.csv")
FIGS = Path("figures")
FIGS.mkdir(exist_ok=True)

raw = pd.read_csv(DATA, low_memory=False)
print(f"Incidents in the snapshot: {len(raw):,}")


def flag(col):
    """VCDB stores each category as a True/False column."""
    return raw[col].fillna(False).astype(str).str.lower().isin(["true", "1", "1.0"])


def any_of(prefix):
    """True if any column starting with prefix is True (e.g. any Error variety)."""
    cols = [c for c in raw.columns if c.startswith(prefix)]
    return raw[cols].fillna(False).astype(str).apply(lambda s: s.str.lower().isin(["true", "1", "1.0"])).any(axis=1)


# %% [markdown]
# ## 1. Clean and filter

# %%
ACTIONS = {
    "Error": "action.error.variety.",
    "Privilege misuse": "action.misuse.variety.",
    "Social engineering": "action.social.variety.",
    "Hacking": "action.hacking.variety.",
    "Malware": "action.malware.variety.",
    "Physical": "action.physical.variety.",
}
HUMAN = ["Error", "Privilege misuse", "Social engineering"]

SECTORS = {  # NAICS 2-digit code -> sector label
    "92": "Public Admin", "62": "Healthcare", "52": "Finance", "51": "Information",
    "61": "Education", "54": "Professional Svcs", "44": "Retail", "45": "Retail",
    "31": "Manufacturing", "32": "Manufacturing", "33": "Manufacturing",
}

SIZES = {  # VCDB employee-count bucket -> size group
    "1 to 10": "Small (≤100)", "11 to 100": "Small (≤100)", "Small": "Small (≤100)",
    "101 to 1000": "Mid (101-1k)",
    "1001 to 10000": "Large (1k+)", "10001 to 25000": "Large (1k+)",
    "25001 to 50000": "Large (1k+)", "50001 to 100000": "Large (1k+)",
    "Over 100000": "Large (1k+)", "Large": "Large (1k+)",
    "Unknown": "Unknown size",
}

size_cols = [c for c in raw.columns if c.startswith("victim.employee_count.")]
size_raw = raw[size_cols].fillna(False).astype(str).apply(lambda s: s.str.lower().isin(["true", "1", "1.0"]))

df = pd.DataFrame({
    "year": raw["timeline.incident.year"],
    "breach": flag("attribute.confidentiality.data_disclosure.Yes"),
    "sector": raw["victim.industry2"].astype(str).str.replace(r"\.0$", "", regex=True).map(SECTORS).fillna("Other"),
    "size": size_raw.idxmax(axis=1).str.replace("victim.employee_count.", "", regex=False).map(SIZES),
})
for name, prefix in ACTIONS.items():
    df[name] = any_of(prefix)
df["human"] = df[HUMAN].any(axis=1)

print(f"Confirmed breaches, all years: {df.breach.sum():,}")
b = df[df.breach & df.year.between(2010, 2019)].copy()
print(f"Confirmed breaches, 2010-2019 (analysis set): {len(b):,}")

# %% [markdown]
# ## 2. Headline: how many breaches involve the human element?

# %%
print(f"Human element share: {b.human.mean():.1%}")
action_share = b[list(ACTIONS)].mean().mul(100).round(0)
print(action_share.astype(int).to_string())

# %%
INK, GRAY, LIGHT, AMBER = "#14202e", "#5b6773", "#9aa6ae", "#d8823c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "path",
                     "axes.edgecolor": LIGHT, "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": INK})

order = action_share.sort_values().index
fig, ax = plt.subplots(figsize=(7.6, 3.2))
colors = [AMBER if a in HUMAN else GRAY for a in order]
ax.barh(order, action_share[order], color=colors, height=0.62)
for y, a in enumerate(order):
    ax.text(action_share[a] + 0.8, y, f"{action_share[a]:.0f}%", va="center", color=INK, fontsize=10)
ax.set_xlim(0, action_share.max() * 1.18)
ax.set_xlabel("% of confirmed breaches (2010-2019) involving the action")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.text(0.99, 0.04, "amber = the human element", transform=ax.transAxes, ha="right", color=AMBER, fontsize=9)
fig.tight_layout()
fig.savefig(FIGS / "fig1_actions.svg", transparent=True)
plt.close(fig)

# %% [markdown]
# ## 3. How does the mix differ by sector?

# %%
SECTOR_ORDER = ["Public Admin", "Healthcare", "Education", "Manufacturing", "Finance",
                "Professional Svcs", "Information", "Retail"]
by_sector = b[b.sector.isin(SECTOR_ORDER)].groupby("sector")
heat = by_sector[list(ACTIONS)].mean().mul(100).round(0)
human_by_sector = by_sector.human.mean().mul(100).round(0).sort_values(ascending=False)
counts = by_sector.size()
print(pd.DataFrame({"breaches": counts, "human %": human_by_sector}).sort_values("human %", ascending=False).to_string())

heat = heat.loc[human_by_sector.index]
fig, ax = plt.subplots(figsize=(7.8, 4.2))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("ink", ["#fafaf7", INK])
ax.imshow(heat.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(ACTIONS)), [a.replace(" ", "\n") for a in heat.columns])
ax.set_yticks(range(len(heat)), heat.index)
ax.xaxis.tick_top()
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        v = heat.values[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v > 50 else INK, fontsize=10)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
fig.tight_layout()
fig.savefig(FIGS / "fig2_sectors.svg", transparent=True)
plt.close(fig)

# %% [markdown]
# ## 4. Can industry and size alone predict a human-element breach?
#
# Logistic regression with three inputs known before any investigation: sector, org size
# and year. Baselines are "Other" sectors and large organizations (1,000+ employees).
# statsmodels gives odds ratios and p-values; scikit-learn gives the out-of-sample AUC
# on a 30% held-out test set.

# %%
b["year_c"] = b.year - 2015
model = smf.logit(
    "human ~ C(sector, Treatment('Other')) + C(size, Treatment('Large (1k+)')) + year_c",
    data=b.assign(human=b.human.astype(int)),
).fit(disp=False)

ci = np.exp(model.conf_int())
odds = pd.DataFrame({"odds_ratio": np.exp(model.params), "ci_low": ci[0], "ci_high": ci[1],
                     "p_value": model.pvalues}).drop("Intercept")
odds.index = odds.index.str.replace(r"C\((sector|size), Treatment\('.*?'\)\)\[T\.(.*)\]", r"\2", regex=True)
print(odds.round(3).to_string())

X = b[["sector", "size", "year_c"]]
y = b.human.astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
enc = OneHotEncoder(handle_unknown="ignore").fit(X_train[["sector", "size"]])


def design(frame):
    return np.hstack([enc.transform(frame[["sector", "size"]]).toarray(), frame[["year_c"]].values])


clf = LogisticRegression(max_iter=2000).fit(design(X_train), y_train)
auc = roc_auc_score(y_test, clf.predict_proba(design(X_test))[:, 1])
print(f"Held-out AUC: {auc:.2f} (test n = {len(y_test):,})")

# %%
plot = odds.drop("year_c").sort_values("odds_ratio")
fig, ax = plt.subplots(figsize=(7.4, 4.0))
ys = range(len(plot))
sig = plot.p_value < 0.05
ax.hlines(ys, plot.ci_low, plot.ci_high, color=LIGHT, lw=2)
ax.scatter(plot.odds_ratio, ys, color=[AMBER if (r > 1 and s) else (GRAY if s else LIGHT) for r, s in zip(plot.odds_ratio, sig)], zorder=3, s=40)
for y_, (r, lab) in enumerate(zip(plot.odds_ratio, plot.index)):
    ax.text(plot.ci_high.iloc[y_] * 1.06, y_, f"{r:.2f}", va="center", color=INK, fontsize=9)
ax.axvline(1, color=INK, lw=1)
ax.set_xscale("log")
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25×", "0.5×", "1×", "2×", "4×", "8×"])
ax.set_xlim(0.22, 9)
ax.set_yticks(list(ys), plot.index)
ax.set_xlabel("Odds of a human-element breach vs. baseline (95% CI)")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(FIGS / "fig3_odds.svg", transparent=True)
plt.close(fig)

# %% [markdown]
# ## 5. Limitations
#
# - **Not a random sample.** VCDB is coded from publicly reported incidents, and the
#   maintainers deliberately over-sample some sources (for example US healthcare breach
#   notifications). Sectors with mandatory reporting, such as healthcare and government,
#   will show more of their error and misuse incidents than sectors without it.
# - **Observational.** The model shows which victim profiles go with human-element breaches.
#   It does not show that industry or size causes them.
# - **Snapshot.** VCDB keeps growing. Re-running this on a newer export will move the
#   numbers slightly.
