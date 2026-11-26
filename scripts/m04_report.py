"""Assemble the Milestone 04 manuscript: the submitted Milestone 03 manuscript plus the new Milestone 04 sections.

Reads reports/m03/M03_report.html (sections 1-8 are kept as submitted) and the tables the M04 notebook wrote to
reports/m04/tables, replaces the old "Limitations and Milestone 04 plan" section with the M04 sections, and prints the
result to PDF with headless Edge (same method as scripts/m03_report.py).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M03 = ROOT / "reports" / "m03" / "M03_report.html"
REP = ROOT / "reports" / "m04"
TAB = REP / "tables"
t = lambda name: pd.read_csv(TAB / f"{name}.csv")
f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"


def table(df: pd.DataFrame, caption: str) -> str:
    return f'<div class="tbl"><p class="cap">{caption}</p>{df.to_html(index=False, border=0, escape=True, na_rep="-")}</div>'


def fig(name: str, caption: str, width: str = "100%") -> str:
    return f'<figure><img src="figures/{name}.png" style="width:{width}"/><figcaption>{caption}</figcaption></figure>'


# ---------------------------------------------------------------- numbers from the notebook tables (and checks on the text)
comp = t("model_comparison").set_index("model")
fsum = t("fairness_summary")
rates = t("fairness_group_rates")
pol = t("mitigation_policies")
imp = t("permutation_importance")
tun = t("tuning_grids")
assert abs(comp.loc["Random forest", "roc auc"] - 0.666) < 0.002 and abs(comp.loc["Logistic regression", "roc auc"] - 0.692) < 0.002
dep_t = fsum[(fsum.data == "test") & (fsum.attribute == "deprivation")].iloc[0]
assert abs(dep_t["TPR gap"] - 0.475) < 0.005 and abs(dep_t["FPR gap"] - 0.336) < 0.005
p4 = pol[(pol.data == "test") & pol.policy.str.startswith("4.")].iloc[0]
p1 = pol[(pol.data == "test") & pol.policy.str.startswith("1.")].iloc[0]
assert abs(p4["TPR gap"] - 0.104) < 0.005 and abs(p1["TPR gap"] - 0.475) < 0.005
assert imp.iloc[0].feature == "cat_branded_packaged" and imp.iloc[1].feature == "cat_perishable"

# ---------------------------------------------------------------- tables
search = pd.DataFrame([
    ("Random forest", "200 trees; max depth 3, 5, 8; min rows per leaf 10, 30, 60; features per split sqrt or half (18 settings)",
     "depth 3, 60 rows per leaf, sqrt", "0.692", "0.690 ± 0.101"),
    ("Gradient boosting", "learning rate 0.05; max depth 2, 3; min rows per leaf 20, 60; L2 penalty 0, 1; 100 or 300 rounds (16 settings)",
     "depth 2, 60 rows per leaf, no penalty, 100 rounds", "0.677", "0.676 ± 0.095"),
    ("Neural network", "16 or 32 hidden units; L2 penalty alpha 0.01, 0.1, 1 (6 settings)", "16 units, alpha 1", "0.624", "0.618 ± 0.083"),
], columns=["Model", "Settings searched", "Chosen (simplest within one SD of the best)", "Best mean CV AUC", "Chosen mean CV AUC"])

c = comp.reset_index()
compare_tab = pd.DataFrame({
    "Model": c.model, "CV ROC-AUC": [f"{a:.3f} ± {s:.3f}" for a, s in zip(c["cv roc auc"], c["cv roc auc sd"])],
    "CV PR-AUC": c["cv pr auc"].map(f3), "Accuracy": c.accuracy.map(f3), "Precision": c.precision.map(f3), "Recall": c.recall.map(f3),
    "F1": c.f1.map(f3), "Test ROC-AUC": c["roc auc"].map(f3), "Test PR-AUC": c["pr auc"].map(f3), "AUC gain vs logistic": c["roc auc gain"].map(lambda x: f"{x:+.3f}")})

fs = fsum.copy()
fair_tab = pd.DataFrame({
    "Data": fs.data, "Attribute": fs.attribute, "DIR (min to max)": [f"{a:.2f} to {b:.2f}" for a, b in zip(fs["min DIR"], fs["max DIR"])],
    "TPR gap [95% CI]": [f"{g:.3f} [{ci}]".replace(" to ", ", ") for g, ci in zip(fs["TPR gap"], fs["TPR gap 95% CI"])],
    "FPR gap [95% CI]": [f"{g:.3f} [{ci}]".replace(" to ", ", ") for g, ci in zip(fs["FPR gap"], fs["FPR gap 95% CI"])],
    "Equalized odds gap": fs["equalized odds gap"].map(f3)})

dg = rates[(rates.attribute == "deprivation") & (rates.data == "test")].set_index("group").loc[["low", "mid", "high"]].reset_index()
dep_tab = pd.DataFrame({"Deprivation": dg.group, "Rows": dg.n, "Abnormal moves": dg.positives, "Flagged": (100 * dg["selection rate"]).map("{:.0f}%".format),
                        "TPR": dg.TPR.map(f2), "FPR": dg.FPR.map(f2), "DIR": dg.DIR.map(f2), "80% rule": dg["80% rule"]})

pt = pol[pol.data == "test"].reset_index(drop=True)
pol_tab = pd.DataFrame({
    "Policy": pt.policy.str.replace(r"^\d\. ", "", regex=True), "Cutoffs (low, mid, high)": [f"{a:.2f}, {b:.2f}, {c_:.2f}" for a, b, c_ in zip(pt["cutoff low"], pt["cutoff mid"], pt["cutoff high"])],
    "TPR low / mid / high": [f"{a:.2f} / {b:.2f} / {c_:.2f}" for a, b, c_ in zip(pt["TPR low"], pt["TPR mid"], pt["TPR high"])],
    "TPR gap": pt["TPR gap"].map(f3), "FPR gap": pt["FPR gap"].map(f3), "DIR high vs low": pt["DIR high vs low"].map(f2),
    "Cost per 1,000": pt["cost per 1000"].map("{:.0f}".format), "Balanced acc.": pt["balanced acc"].map(f3), "Flagged": pt["flagged %"].map("{:.0f}%".format)})

# ---------------------------------------------------------------- new sections
NEW = f"""
<h2>9. Advanced models and hyperparameter tuning</h2>
<p>Milestone 03 left us with baselines that were only a little better than chance. Here we train three more flexible models, a random
forest, gradient boosting and a small regularised neural network, on exactly the same training weeks, test weeks and forward-chaining
folds, so that the comparison is fair and no test week is used for tuning. The brief asks for stratified K-fold validation. Shuffled
folds would train on later weeks to predict earlier ones, because the same city-item series recurs every week (in Section 5 this made the AUC
look better, 0.71 instead of 0.64). We therefore keep time-ordered folds and check the purpose of stratification directly: every validation
week contains between 16 and 28 abnormal moves. The forest and the boosting model use balanced class weights, as in Milestone 03.</p>
<p>Every setting was scored by its mean ROC-AUC over the five folds. The folds are noisy, so any setting within one standard deviation of
the best is treated as tied and the simplest of the tied settings is chosen (shallower trees, fewer rounds, fewer units, stronger penalty).</p>
{table(search, "Table 10. Search space (40 settings, each on 5 folds) and the settings chosen.")}
<p>The settings we chose are within 0.01 of the best mean AUC for every model. All three chosen models are small: shallow trees and a
small network, which fits a weak signal. The spread between folds (about 0.09 to 0.10) is as large as the gaps between models.</p>
{table(compare_tab, "Table 11. Baselines and advanced models. CV = mean over five forward-chaining folds. Test metrics are on the four held-out weeks at the 0.5 cutoff; the last column is the test ROC-AUC gain over Milestone 03 logistic regression.")}
<p><b>The advanced models do not beat the baselines on the test weeks.</b> In cross-validation the forest and the boosting model are better
(mean AUC 0.690 and 0.676 against 0.641 for logistic regression, and a higher PR-AUC of 0.116 and 0.125 against 0.093). On the four test
weeks their ROC-AUC is 0.666 and 0.657 against 0.692, and the bootstrap interval of the difference includes zero (-0.063 to 0.012 for the
forest, -0.081 to 0.012 for boosting). The network (0.679) is slightly below logistic regression (-0.027 to -0.001), and nothing beats the
simple category rule (0.708). The test PR-AUC is about 0.05 for every model, against 0.03 for a random model. At the 0.5 cutoff the network
flags almost nothing, and the forest and boosting flag many rows with a precision of about 0.05. At the cost-based cutoff (a miss worth
20 false alarms) every model costs within about 5% of flagging nothing (592 per 1,000 rows): network 590, logistic regression 592,
boosting 616, forest 626. We read this as the Milestone 03 result again: most of the signal is the type of food, and a more flexible model has
little left to find in 4,560 training rows with 135 abnormal moves. The four test weeks hold only 54 abnormal moves, so every test difference
is uncertain. We use the random forest as the final model because it has the best mean cross-validation AUC, a choice made without the test weeks.</p>

<h2>10. Algorithmic bias and fairness audit</h2>
<p><b>Sensitive attributes.</b> The data contain no information about people, only prices in 17 cities, so the sensitive attributes describe the
place a price comes from, because the households who rely on a warning live there. We use the province (reference: Punjab, the largest
group of cities), the size of the city (terciles; reference: large) and the district deprivation (terciles; reference: least deprived).
Which group is called privileged is a judgment, so the tables also show every group's own rates. A flag brings attention (an inspector, a
watch list), so being flagged is the favourable outcome and a missed abnormal move is the harm.</p>
<p><b>Metrics.</b> The disparate impact ratio (DIR) is the share flagged in a group divided by the share flagged in the reference group; the
80% rule asks for a value between 0.8 and 1.25. Equal opportunity compares the true positive rate (TPR, the share of real abnormal moves
caught) across groups. Predictive equality compares the false positive rate (FPR, the share of normal rows flagged for nothing).
Equalized odds is the larger of the two gaps. We audit the random forest at its cost-based cutoff (a miss worth 20 false alarms, chosen on
cross-validation predictions) on the four test weeks and on the cross-validation predictions, which contain about twice as many abnormal
moves (about 100 against 54). Intervals are bootstrap intervals over rows; rows from the same week are linked, so they are probably too narrow.</p>
{table(fair_tab, "Table 12. Fairness gaps by sensitive attribute. DIR range is over the non-reference groups.")}
{table(dep_tab, "Table 13. Deprivation terciles on the four test weeks (reference: low). TPR = true positive rate, FPR = false positive rate, DIR = disparate impact ratio.")}
<p><b>Deprivation shows the clearest pattern.</b> On the test weeks 62% of rows in the most deprived cities are flagged against 28% in the least
deprived (DIR 2.2). By the 80% rule this fails, but in the direction of more alerts for the deprived cities. The group treated worse is the
least deprived: only 38% of its real abnormal moves are caught, against 85% in the most deprived (equal opportunity gap 0.475, interval 0.24 to
0.80), while the most deprived cities receive 62% false alarms against 28% (gap 0.34). The cross-validation predictions show the same pattern.
<b>City size:</b> small and medium cities are flagged about 1.5 times as often as large ones (DIR 1.54 and 1.58) with a similar share of events
caught (gap 0.08), so the difference is mostly extra false alarms (gap 0.20). <b>Province:</b> Islamabad is flagged far less (DIR 0.14 on the
test weeks, 0.66 in cross-validation) and none of its 2 abnormal test moves was caught, but Islamabad is one city and the test weeks hold only
2 abnormal moves there and 5 in Balochistan, so the province gaps (TPR gap 0.79, interval 0.25 to 1.00) are too uncertain to support a
conclusion. We did not trace the cause of the differences. Deprivation itself is not among the ten most important features (Section 12), so
they may reflect how prices are reported in each city, which was already uneven in Milestone 02.</p>

<h2>11. Bias mitigation and asymmetric threshold tuning</h2>
<p>The audit shows that one cutoff for everyone catches far fewer real abnormal moves in the least deprived cities. We mitigate this by
post-processing: a separate cutoff for each deprivation group, chosen on cross-validation predictions only. Costs are asymmetric: a false
alarm costs 1 and a miss costs 20 times a group weight (1, 1.5 and 2 for low, mid and high deprivation, the weights used in Milestone 03), so a
miss in a deprived city counts more. We try 30 cutoffs per group (27,000 combinations) and compute for each the cost and the TPR gap between the
groups. The Pareto frontier keeps the combinations whose cost cannot be lowered without widening the gap (Figure 7, left). Four policies are
compared on the test weeks in Table 14: (1) one cutoff from Milestone 03, (2) one cutoff chosen with the group-weighted cost, (3) a cutoff
per group with the lowest cost, and (4) a cutoff per group with the lowest cost subject to a TPR gap of at most 0.10.</p>
{fig("fig_pareto", "Fig. 7. Left: cost per 1,000 rows against the TPR gap between deprivation groups; grey = all 27,000 cutoff combinations on cross-validation predictions, blue = Pareto frontier, orange = the four policies on the test weeks. Right: balanced accuracy along the frontier and for the policies.")}
{table(pol_tab, "Table 14. The four policies on the test weeks. Cost = false alarms + 20 x group weight x misses, per 1,000 rows. DIR high vs low = flag rate of the most deprived divided by the least deprived.")}
<p>The frontier shows what fairness costs. Going from a TPR gap of 0.18 to 0.09 raises the cross-validation cost from 702 to 740 per 1,000 rows
(about 5%), but pushing the gap to almost zero (0.006) raises it to 1,077 (about 53%): the first steps toward a fairer policy are cheap, exact
parity is not. On the test weeks policy 4 shrinks the TPR gap from 0.475 to 0.104 and the FPR gap from 0.34 to 0.06, and brings the flag rate of
the most deprived cities from 2.2 times to 1.1 times that of the least deprived, inside the 80% rule. The cost rises from 675 to 693 per
1,000 rows (about 3%) and balanced accuracy does not fall (0.643 against 0.620), because the least deprived group stops being under-served.
The price is more alerts: policy 4 flags 59% of rows against 47%. All four policies flag 47% to 65% of rows, because when a miss is worth 20
false alarms alerting barely pays (Section 7). Policies 2 and 3 also narrow the gap on the test weeks (0.11 and 0.17) although they were not
built to, so we do not rely on that. The cutoffs come from the cross-validation weeks and the test figures rest on 54 abnormal moves, so the
exact values are uncertain. The threshold curves (Figure 8) show the reason: at the same cutoff the least deprived cities have a much lower
TPR and a lower FPR, so their scores are simply lower.</p>
{fig("fig_threshold_curves", "Fig. 8. True positive rate (left) and false positive rate (right) of each deprivation group at different cutoffs, on cross-validation predictions. The dashed line is the Milestone 03 reference cutoff.")}

<h2>12. Feature importance and insights</h2>
<p>Permutation importance on the test weeks (the drop in AUC when a feature is shuffled, 20 repeats) shows two features carrying almost everything:
whether the item is branded or packaged (0.073) and whether it is perishable (0.040). Price spread across a city's outlets is a distant third
(0.005) and every other feature is about zero, including deprivation, city size and the province flags. This repeats the Milestone 03 message:
the model mostly knows what kind of food it is looking at. It also means the group differences in Section 10 do not come from the model using
deprivation, city size or province directly; we did not find their cause. The importance rests on 54 abnormal moves, but the top two features
are far above their intervals.</p>
{fig("fig_importance", "Fig. 9. Permutation importance of the final random forest on the test weeks (drop in ROC-AUC, mean and standard deviation over 20 shuffles).", "62%")}

<h2>13. FATEN alignment</h2>
<ol>
<li><b>Fairness.</b> The audit found that the least deprived cities are under-alerted (38% of events caught against 85%) and that small cities
and the most deprived cities carry more false alarms. Per-group cutoffs reduce the TPR gap from 0.475 to 0.104 for a cost increase of about 3%.
Fairness was assessed on places, not on individuals, and three of the five provinces are too small to test.</li>
<li><b>Autonomy.</b> The model ranks where an inspector should look first. People keep the decision: an analyst can see why an item was flagged
(mostly its food type), override a flag, and decide the cost ratio and the cutoffs. No household or trader is scored individually, and no alert
should trigger a penalty or a stock release by itself.</li>
<li><b>Trust.</b> We report the limits openly: precision near 5% and a test PR-AUC of 0.05, and no advanced model beating the simple category rule. A
system whose alerts are mostly wrong loses its users, so it should be introduced next to the simple rule of watching perishables and
justify itself against it. Data quality differs across cities (single-quote records range from 20% in Karachi to 91% in Sukkur), and the
interface should show it.</li>
<li><b>Equity.</b> Deprivation-weighted costs let a miss in a poorer district count more. The weights (1, 1.5, 2) are a policy choice that
stakeholders should set and publish. The 17 urban SPI cities do not represent rural or unsampled markets, so places with no price record
receive no warning at all, which is a form of digital marginalisation.</li>
<li><b>Non-maleficence.</b> A false alarm costs inspector time and trader goodwill; a miss leaves households to absorb a price shock. The model
should never be the only basis for an enforcement action, the cost ratio should be set by those who bear the consequences, and a rollback
rule is needed (Section 14).</li>
</ol>

<h2>14. Living lab, stakeholder impact and governance safeguards</h2>
<p><b>A living-lab pilot.</b> We would run the alerts for a few cities over several months with PBS analysts and a district price control
committee, as a weekly shortlist next to their normal monitoring and not in place of it. The stakeholders are households (who absorb the
shocks), traders (who bear false alarms), inspectors and price magistrates (who act on the shortlist), PBS (which owns the data) and
provincial governments. The Week 14 holdout of unopened post-cutoff weeks is the first real out-of-time test.</p>
<p><b>Failure modes we have seen or expect.</b></p>
<ul>
<li><i>Missing history:</i> every missed abnormal move at the Milestone 03 reference cutoff followed a flat or unobserved price, and 40% of labelled
rows have no observed previous week. Gaps in PBS's archive therefore turn into missed warnings.</li>
<li><i>Noisy single quotes:</i> the most confident false alarms were perishables in Sukkur, Bannu and Larkana priced from one effective quote. One
shop's quote can move without the market moving.</li>
<li><i>Calendar shifts:</i> the two earlier test weeks had twice the abnormal rate of the August weeks, close to Eid holidays (an untested explanation).
A model trained on 15 weeks has not seen a full year.</li>
<li><i>Unequal service:</i> as the audit shows, the least deprived cities are under-alerted and small cities get more false alarms; places with
sparse reporting will always get worse predictions.</li>
<li><i>Feedback loops:</i> inspections and public notices can change prices, and so change the data the model is later trained on.</li>
</ul>
<p><b>Safeguards.</b> (1) A human reviews every alert and no automatic penalties follow. (2) The cost ratio and the group weights are
decided by the committee and published, and the cutoffs are revisited every quarter. (3) A fairness check runs on every retraining: TPR, FPR
and flag rate by deprivation, city size and province, with intervals, and a retraining is not deployed if the TPR gap grows beyond 0.10 or a
group falls outside the 80% rule for false alarms. (4) A data-quality gate: no alert is issued from a single quote or a missing previous week
without a visible warning. (5) A rollback rule: stop the pilot if precision stays near the base rate for a month or if complaints from a group
of traders or districts pass an agreed limit. (6) A way for traders and local officials to challenge a flag. (7) Consistent weekly publication
of the PBS annexure, which is the cheapest way to improve early warning for everyone.</p>

<h2>15. Limitations</h2>
<p>The test set covers four weeks and 54 abnormal moves, and rows within a week share shocks, so every test figure has wide uncertainty and the
bootstrap intervals understate it. The advanced models were tuned with a small search (40 settings) on noisy folds, and the fairness audit
has too few events in the small groups (Islamabad, Balochistan) to conclude anything. Sensitive attributes are properties of cities, so the audit
cannot speak about individual households. All results describe associations, not causes. Deprivation data come from 2019-20 district totals that
include rural areas, population and deprivation are constant within each city, and Islamabad and Rawalpindi are scored separately although they
form one market. The 90th-percentile label is a convention, the archive gaps limit how many weeks can be labelled, and the 17 urban SPI cities do
not represent rural markets. The signal is modest throughout. Finally, the frozen model still has to be scored on the unopened post-cutoff weeks
(Week 14), then retrained on the earlier part of the new data and tested on the later part.</p>
"""

NEW_REFS = ("<br/>Breiman, L. (2001). Random forests. <i>Machine Learning</i>, 45(1), 5-32.<br/>"
            "Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. <i>Annals of Statistics</i>, 29(5), 1189-1232.<br/>"
            "Hardt, M., Price, E. and Srebro, N. (2016). Equality of opportunity in supervised learning. <i>Advances in Neural Information Processing Systems</i>, 29.")

# the Milestone 03 manuscript ends at Table 6, so the new tables continue as Tables 7 to 11
for a, b in [(10, 7), (11, 8), (12, 9), (13, 10), (14, 11)]:
    NEW = NEW.replace(f"Table {a}", f"Table {b}").replace(f"Table~{a}", f"Table~{b}")


# condensed versions of the governance sections to keep the manuscript short
SHORT = """<h2>13. FATEN alignment</h2>
<ol>
<li><b>Fairness.</b> The least deprived cities are under-alerted (38% of events caught against 85%), and small and deprived cities carry more
false alarms. Per-group cutoffs cut the TPR gap from 0.475 to 0.104 for about 3% more cost. We audited places, not individuals, and three provinces are too small to test.</li>
<li><b>Autonomy.</b> The model only ranks where to look first. People keep the decision, can see why an item was flagged (mostly its food type),
can override it, and set the cost ratio and cutoffs. No household or trader is scored, and no alert triggers a penalty or a stock release alone.</li>
<li><b>Trust.</b> We state the limits: precision near 5%, a test PR-AUC of 0.05, and no advanced model beating the simple category rule, which should run
alongside any model. Data quality differs by city (single-quote records: 20% in Karachi, 91% in Sukkur) and should be shown to users.</li>
<li><b>Equity.</b> Deprivation weights (1, 1.5, 2) make a miss in a poorer district count more; they are a policy choice to set and publish. The 17
urban cities leave rural markets with no warning at all, a form of digital marginalisation.</li>
<li><b>Non-maleficence.</b> False alarms cost inspector time and trader goodwill, and misses leave households to absorb shocks. The model must never be
the sole basis for enforcement, and a rollback rule is needed (Section 14).</li>
</ol>

<h2>14. Living lab, stakeholder impact and governance safeguards</h2>
<p><b>Pilot.</b> We would run the alerts as a weekly shortlist next to normal monitoring in a few cities for several months, with PBS analysts and a
district price control committee. The stakeholders are households (who absorb shocks), traders (who bear false alarms), inspectors and price
magistrates, PBS and provincial governments. The Week 14 holdout is the first real out-of-time test.</p>
<p><b>Failure modes.</b> (1) Missing history: every missed move at the Milestone 03 reference cutoff followed a flat or unobserved price, and 40% of
labelled rows have no observed previous week. (2) Single quotes: the most confident false alarms were perishables in Sukkur, Bannu and Larkana priced
from one quote. (3) Calendar shifts: the two earlier test weeks had twice the abnormal rate of the August weeks, near Eid (untested), and 15 weeks do not
cover a year. (4) Unequal service: the least deprived cities are under-alerted and small cities get more false alarms, and places with sparse reporting
get worse predictions. (5) Feedback loops: inspections can change the prices the model later learns from.</p>
<p><b>Safeguards.</b> (1) A human reviews every alert, with no automatic penalties. (2) The committee sets and publishes the cost ratio and group weights
and revisits the cutoffs each quarter. (3) Every retraining gets a fairness check (TPR, FPR and flag rate by deprivation, city size and province, with
intervals) and is not deployed if the TPR gap exceeds 0.10. (4) A data-quality gate: no alert from a single quote or a missing previous week without a
visible warning. (5) A rollback rule: stop if precision stays near the base rate for a month or complaints pass an agreed limit. (6) A channel for traders
and local officials to challenge a flag. (7) Consistent weekly publication of the PBS annexure.</p>

"""
i13 = NEW.index("<h2>13. FATEN alignment</h2>")
i15 = NEW.index("<h2>15. Limitations</h2>")
NEW = NEW[:i13] + SHORT + NEW[i15:]
NEW = NEW.replace('The dashed line is the Milestone 03 reference cutoff.")}', 'The dashed line is the Milestone 03 reference cutoff.", "76%")}').replace('over 20 shuffles).", "62%")}', 'over 20 shuffles).", "44%")}')
# ---------------------------------------------------------------- assemble
html = M03.read_text(encoding="utf-8")


def swap(old: str, new: str) -> None:
    global html
    assert old in html, f"marker not found: {old[:60]}"
    html = html.replace(old, new, 1)


html = html.replace('src="figures/', 'src="../m03/figures/')
# compact layout so the longer manuscript stays readable: smaller margins and text, tighter tables
swap("@page { size: A4; margin: 20mm 20mm 20mm 20mm; }", "@page { size: A4; margin: 15mm 16mm 15mm 16mm; }")
swap("font-size: 10.3pt; line-height: 1.34;", "font-size: 9.6pt; line-height: 1.27;")
swap("table { border-collapse: collapse; width: 100%; font-size: 8.6pt; }", "table { border-collapse: collapse; width: 100%; font-size: 7.9pt; }")
swap(".abstract { border: 1px solid #bbb; padding: 6px 10px; background: #f7f7f7; font-size: 10pt; }", ".abstract { border: 1px solid #bbb; padding: 5px 9px; background: #f7f7f7; font-size: 9.4pt; }")
swap("<title>Milestone 03 Report</title>", "<title>Milestone 04 Report</title>")
swap("<b>Milestone 03: Baseline models, evaluation and initial findings</b>", "<b>Milestone 04: Advanced models, fairness audit and mitigation</b>")
swap("(branch milestone-03)", "(branch milestone-04)")
swap("Weekly prices carry a modest early-warning signal, and most of it is the type of food.</div>",
     "Weekly prices carry a modest early-warning signal, and most of it is the type of food. <b>Milestone 04.</b> A random forest, gradient boosting "
     "and a regularised neural network, tuned on the same forward-chaining folds, beat the baselines in cross-validation (mean AUC 0.69 against 0.64) "
     "but not on the four test weeks (0.67 against 0.69). A fairness audit finds that the least deprived cities are under-alerted (38% of abnormal "
     "moves caught against 85% in the most deprived), and per-group cutoffs shrink that gap from 0.475 to 0.104 for about 3% more cost.</div>")
start = html.index("<h2>9. Limitations and Milestone 04 plan</h2>")
end = html.index("<h2>References</h2>")
html = html[:start] + NEW + "\n" + html[end:]
swap("Chapters 7 and 8.</p>", "Chapters 7 and 8." + NEW_REFS + "</p>")

# keep the manuscript short: drop four of the six Milestone 03 figures (their numbers and tables stay in the M03 report), then renumber
import re
for n in (1, 2, 3, 5):
    html, k = re.subn(r"<figure>(?:(?!</figure>).)*?<figcaption>Fig\. %d\..*?</figure>" % n, "", html, count=1, flags=re.S)
    assert k == 1, f"figure {n} not found"
for a, b in [(4, 1), (6, 2), (7, 3), (8, 4), (9, 5)]:
    html = html.replace(f"Fig. {a}.", f"Fig. {b}.").replace(f"Figure {a}", f"Figure {b}")
REP.mkdir(parents=True, exist_ok=True)
out_html = REP / "M04_report.html"
out_html.write_text(html, encoding="utf-8")
print("wrote", out_html)

edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
out_pdf = REP / "M04_report.pdf"
if edge.exists():
    subprocess.run([str(edge), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out_pdf}", out_html.resolve().as_uri()],
                   check=True, timeout=180)
    print("wrote", out_pdf)
else:
    print("Edge not found; open the HTML and print to PDF")
