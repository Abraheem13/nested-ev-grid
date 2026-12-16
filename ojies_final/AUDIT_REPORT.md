# OJ-IES Submission Audit — "Three-Timescale Nested Control of Residential EV Charging"

Target journal: IEEE Open Journal of the Industrial Electronics Society (OJ-IES), ISSN 2644-1284.
Audit date: 2026-12-16. Audited source: `paper/main.tex` on branch `claude/laughing-bell-arhahh` (matches the uploaded PDF except the author list). Output: `paper_ojies/` (OJ-IES template).

## FINAL STATUS: REQUIRES MAJOR REVISION

**HOD APPROVAL: PENDING HUMAN APPROVAL.** No human approver was available, and no sign-off was simulated.

Why it is not "ready":

1. The adversarial reviewer recommends **Reject** under OJ-IES's binary accept/reject decision. Its main points need new experiments, which I was not authorized to run (Section 9).
2. OJ-IES requires author biographies and photos at first submission. They are placeholders.
3. One reference ([23]) could not be confirmed from a primary record.

The formatting and editorial work is done. Every remaining blocker needs the authors' data, decisions or new experiments.


## Update (final package)

- **Authors:** three (Rashid, Iradat, Iqbal), matching the authors' final version (`main_86.pdf`, word-for-word the same as the audited source). Biographies reduced to three.
- **ORCID:** left to the submission portal, as the authors instructed.
- **Funding:** none, so no funding footnote or acknowledgment.
- **Reference [27]:** access date added, "Accessed: Nov. 16, 2026".
- **Reference [23]:** the month was dropped. The volume and article number are confirmed only by a secondary citation; the publisher record was still not found by search.
- **Class file:** template-selector.ieee.org was added to the allowed hosts, but its firewall rejects automated browsers, and no untouched public copy exists. The restored class is used; it has the same commands as the official one.
- **LaTeX package:** one flattened `main.tex`, with every number written in and every table inlined, plus `ieeeojies.cls`, `logo.pdf` and the five figures. Its rendered text is identical, page by page, to the modular build. 11 pages, abstract 249 words, 0 errors.
- **Repository:** `README.md` and `CITATION.cff` removed at the authors' request. They listed a different author set and journal.

---

## 1. Scope of this audit and its limits (read first)

| Item | What was possible |
|---|---|
| Online reference checks | WebSearch only. doi.org, Crossref, IEEE Xplore and ScienceDirect page fetches were **blocked**. No DOI was resolved at doi.org, and none was inserted into the manuscript. |
| Numerical verification | Done against the repository's stored evaluation logs (`artifacts/eval/*.csv`, 541 files) and `generated/` outputs. Agents did **not** retrain any policy. See Section 5. |
| Code vs equations | Done against `src/nflev/**` and `configs/base.yaml`. |
| OJ-IES template | No official download was possible (template-selector.ieee.org is blocked). `ieeeojies.cls` comes from a public GitHub mirror. I restored its logo and title-page header so the output matches the official OJ-IES template PDF (Jan 2020) that I read. **Before upload, replace the class with the official download from template-selector.ieee.org.** |
| Hardware / HIL | None exists. The study is simulation-only, which the paper states. |
| HOD approval | Not available. Marked PENDING. |

---

## 2. Central issue register

Severity: C = Critical, M = Major, m = minor. Status: FIXED (text changed in `paper_ojies/`), AUTHOR (needs author input), EXPERIMENT (needs new runs), OPEN (judgement call left to authors).

| ID | Sev | Source agent | Issue | Status |
|---|---|---|---|---|
| I-01 | C | 08 | Manuscript was in the IEEE T-VT template; OJ-IES requires its own template | FIXED: rebuilt in `ieeeojies.cls` (12 pages; the limit is 15) |
| I-02 | C | 08 | Abstract contained abbreviations (EV, AC, PPO, DDPG, LLF, min, s); OJ-IES forbids them | FIXED: rewritten, 249 words, one paragraph, no abbreviations except the benchmark proper name "IEEE 33-bus" |
| I-03 | C | 08 | Biographies and photos required at first submission (photo 1 in × 1.25 in, ≥300 dpi) | AUTHOR: placeholders in `biographies.tex` contain only facts from the manuscript |
| I-04 | C | 08 | ORCID required for every author; institutional primary e-mails required. A Brunel student address and a gmail-type address must be checked | AUTHOR |
| I-05 | M | 09, 03, 05b | Transformer limit P_cap = 500 kW justified by a 500 **kVA** rating, but Level 3 injects kvar at the same bus with no apparent-power check (e.g., 45 × (11 kW + 4.8 kvar) ≈ 545 kVA) | FIXED (disclosure): the text now says the limit covers EV active power only and Level-3 kvar is not counted. **EXPERIMENT** needed to enforce √(P²+Q²) ≤ 500 kVA |
| I-06 | M | 09 | The learning contribution is not supported by the paper's own ablations (Table 11: plan-only €627.9 < nested €645.0; Table 12: removing Level 1 lowers cost; heuristic + L3 cheaper on all 50 days) | OPEN: the paper already reports this honestly. The title and contributions still say "Learned Pricing and Dispatch". Recommend reframing (authors' decision) |
| I-07 | M | 09 | Missing baselines: local IEEE 1547-style Q(V) volt-var on chargers, a forecast-based MPC, and a P+Q OPF | EXPERIMENT |
| I-08 | M | 09, 05b | Reactive power at zero active power is an assumption; on-board AC chargers usually cannot provide it while idle | FIXED (citation): [21] no longer cited as support; stated as the authors' assumption. EXPERIMENT if restricted-Q results are wanted |
| I-09 | M | 09 | Level 3 counts violations after up to 8–20 in-step corrective power flows; no latency, measurement noise or single-step actuation | OPEN: already partly acknowledged in Discussion. EXPERIMENT to model it |
| I-10 | M | 09, 05a | Table 1 positioning omits the closest cited works [10], [12], [16], plus uncited prior art (e.g., Wang et al., IEEE TII 2023, coordinated EV P/Q control) | AUTHOR: needs full-text reading; references were found from search snippets only and were **not** added |
| I-11 | M | 09 | The TOU baseline uses a three-tier tariff (0.30/0.20/0.12 €/kWh, `src/nflev/baselines/simple.py`), but the text said all non-pricing baselines charge λ_ref | FIXED: tariff disclosed in Sec. IV |
| I-12 | M | 03 | "a = 0.5 reproduces the plan" is false once drivers decline or LLF reallocates (u⁰ uses all plugged-in vehicles) | FIXED: now "dispatches the plan's aggregate set point, which LLF then distributes among the vehicles that accepted"; u⁰ definition clarified |
| I-13 | M | 03 | Eq. (7) and "price inside the corridor": at evaluation a calibration offset (up to €0.033/kWh) is added and clipped to [p_lo, p_hi], so the price can leave the corridor | FIXED: disclosed in three places |
| I-14 | M | 09 | Learned baselines were not tuned with the nested controller's protocol (TUNING.md, Level 2 only). PPO-Lagrangian and CPO use cost limit d = 0 | OPEN: disclose the tuning protocol (authors' wording) or re-tune (EXPERIMENT) |
| I-15 | M | 09 | Statistics are conditional on 5 trained policies (seeds averaged per day). Ablations use 3 seeds with an informal non-overlap rule | OPEN / EXPERIMENT |
| I-16 | M | 09 | Repository README and CITATION.cff list a different author set (includes Bangash, omits Ahmad, Khan, Rodrigues) and say "submitted to IEEE Transactions on Transportation Electrification". Reviewers see this via the Data Availability link (single-blind) | AUTHOR: fix before submitting; may read as a concurrent submission |
| I-17 | m | 05a | Ref [9] first author is "H. Liu", not "H. Lin" (two independent citing reference lists) | FIXED (confirm on ScienceDirect S0378779623008593) |
| I-18 | m | 05a | Ref [5] (Ma et al.) is game-theoretic valley filling, not a TOU tariff or priority rule | FIXED: sentence now "game-theoretic charging control [5] and priority rules [6]" |
| I-19 | m | 05b | Ref [35] (Fishbein & Ajzen) does not define the logistic acceptance model | FIXED: "a logistic model motivated by the Fishbein–Ajzen attitude–intention framework" |
| I-20 | m | 05b | Ref [23] (Shen et al., SEGAN 2025, 101777) found only as a secondary citation | AUTHOR: confirm on ScienceDirect or replace |
| I-21 | m | 05b | Ref [27] (Pecan Street) lacks the IEEE "Accessed:" date | AUTHOR: actual access date unknown, so none was invented |
| I-22 | m | 05b | Ref [26] title dash | FIXED |
| I-23 | m | 09 | Holm family: caption said 16 comparisons per metric but Table 8 shows 8 rows. Code (`analysis.py:233`) runs Holm over with- and without-Level-3 comparisons | FIXED: caption explains it |
| I-24 | m | 03 | Power-flow tolerance is on successive voltage iterates, not the mismatch | FIXED |
| I-25 | m | 03 | Base-load calibration checks every 15-min point, not "every hour" | FIXED |
| I-26 | m | 03 | Corridor clipping preserves the minimum width w_min (code), unlike plain clipping (text) | FIXED |
| I-27 | m | 03 | Notation overloads: t (60-s step vs hour), c, w, Δ, V^min, P, overbar, τ (interval vs soft-update rate), d | OPEN: renaming throughout risks new errors; listed in Section 4 for the authors |
| I-28 | m | 03 | Undefined symbols: V^min_t in (5), G_{τ,k} in (9), day-ahead price symbol, P_i in (11), V^crit (0.90 p.u.), first-interval Ā = 0.7 | OPEN (authors) |
| I-29 | m | 09 | S6 "stress" test is milder than S3 for uncoordinated charging (3.80% vs 3.99%) | OPEN: describe accurately or replace |
| I-30 | m | 09 | Table 13 lacks baseline service quality; LP-OPF* is beaten by the heuristic on ACN-JPL (197.1 vs 194.1) without comment | OPEN |
| I-31 | m | 09 | "Nested learning" framing [24] is an analogy; Level 3 does not learn | OPEN |
| I-32 | m | 08 | Funding / acknowledgment statement unknown (the template has an Acknowledgment section and a `\tfootnote`) | AUTHOR |
| I-33 | m | 08 | Template PDF names ScholarOne; the live OJ-IES site uses the Author Portal (ieee.atyponrex.com/journal/oj-ies) | Note: submit via the Author Portal |
| I-35 | M | 04 | Uploaded PDF (6 authors) was not built from the committed source (3 authors) | AUTHOR: commit the 6-author source; the OJ-IES version uses 6 authors |
| I-36 | M | 04 | 0.7% overhead mis-rounded (true 0.647%) | FIXED → 0.6% |
| I-37 | M | 04 | CIs/p-values conditional on trained policies | FIXED (disclosure); seed-level test OPEN |
| I-34 | m | 09 | Abstract headline "no voltage violations" needs qualifying (MV buses) | FIXED: "keeps every medium-voltage bus above the lower voltage limit" |

---

## 3. Correction log (all edits in `paper_ojies/`; `paper/` untouched)

| # | File | Old | New | Evidence |
|---|---|---|---|---|
| 1 | main.tex | `\documentclass[journal]{IEEEtran}` + T-VT front matter | `\documentclass{ieeeojies}`, OJ-IES author block (7 affiliations), `\corresp`, `\markboth`, keywords, `\EOD` | OJ-IES template |
| 2 | abstract.tex | Original abstract with abbreviations | Abbreviation-free, 249 words; numbers still via `numbers.tex` macros | OJ-IES abstract rule |
| 3 | biographies.tex | — | Six placeholder bios from manuscript affiliations | OJ-IES bio rule |
| 4 | discussion.tex | "we assume, as in [21], that a charger supplies reactive power at any active power, including zero" | "we assume that … including zero. The study in [21] demonstrates reactive support only during charging, so operation at zero active power is our assumption." | Leemput 2015 abstract (ScienceDirect S2352467715000375) |
| 5 | main.tex | "given by the Fishbein–Ajzen attitude model [35]" | "given by a logistic model motivated by the Fishbein–Ajzen attitude–intention framework [35]" | WorldCat OCLC 1527276 |
| 6 | main.tex | "Decentralized schemes such as time-of-use (TOU) tariffs and priority rules [5], [6]" | "Decentralized schemes such as game-theoretic charging control [5] and priority rules [6]" | Ma et al. TCST 2013 PDF |
| 7 | main.tex | "transformer whose loading is limited to P_cap = 500 kW" | "transformer whose EV active power is limited to P_cap = 500 kW (the reactive power injected by Level 3 is not counted against this limit)" | `qcontrol.py`, `allocation.py` |
| 8 | main.tex | "to 10⁻¹⁰ p.u." | "until successive voltage iterates differ by less than 10⁻¹⁰ p.u." | `powerflow.py:55` |
| 9 | main.tex | "in every hour of the year" | "at every 15-min point of the year" | `calibration.py:26–46` |
| 10 | main.tex | Execution price "inside the corridor" (2 places) | Qualified: a calibration offset is added at evaluation; the clipped price may lie outside the corridor | `charging_env.py:164–165`, `eval/methods.py:101–119` |
| 11 | main.tex | Corridor "clipped to [p_lo, p_hi]" | "… with the minimum width w_min preserved" | `common.py:137–141` |
| 12 | main.tex | u⁰ "as a fraction of the power the aggregator can deliver now" / "a = 0.5 reproduces the plan" | "…could deliver now if every plugged-in vehicle accepted" / "dispatches the plan's aggregate set point, which LLF then distributes among the vehicles that accepted" | `charging_env.py:313–320`, `allocation.py:204` |
| 13 | main.tex | "The non-pricing baselines charge λ_ref." | "…, except the TOU timer, which charges a three-tier tariff (€0.30/kWh 17:00–21:00, €0.12/kWh 23:00–07:00, €0.20/kWh otherwise)." | `baselines/simple.py:48–58` |
| 14 | results.tex | Table 8 caption "Holm Over 16 Comparisons per Metric" | "…per Metric, With and Without Level 3; Only Those With Level 3 Shown" | `eval/analysis.py:233` |
| 15 | references.tex | [9] "H. Lin" | "H. Liu" | mdpi.com/2071-1050/16/9/3593; ouci.dntb.gov.ua/en/works/7W3jO2O7 |
| 16 | references.tex | [26] "Platform---A review" | "Platform--A review" | ideas.repec.org record |

| 17 | main.tex | "The non-pricing baselines charge λ_ref." (rest) | "… so its mean retail price (Table 5) is not revenue neutral." | Table 5 retail 0.132 |
| 18 | generated/numbers.tex | `\GPfOverheadNestedSThree{0.7}` | `{0.6}` | 1449.3/1440 = 1.00647 (raw eval files) |
| 19 | results.tex | "At every penetration level the nested controller costs" | "In S1–S5 the nested controller costs" | S4 gives the 31.0 |
| 20 | results.tex | — | Added: "Two further removals are resolved and make the controller cheaper: training without the curriculum lowers the cost by 1.0% (S3) and 1.2% (S5), and removing the behavior model (all drivers accept) by 1.0% and 0.8%." | Table 12 cells; recomputed |
| 21 | results.tex | Fig. 4 caption "the day with the median cost" | "the lower of the two median-cost days" | 50 days → two middle values |
| 22 | results.tex | "has 92% fewer violations." | "… (0.01% vs 0.16% of the steps)." | Table 10 |
| 23 | results.tex | "for the nested controller and for uncoordinated charging with Level 3" | "for the nested controller (training seed 0) and …" | `l3_iterations.json` |
| 24 | results.tex | Table 12 caption | + "Complete Framework: Training Seeds 0–2 of the Main Run, Whereas Table 5 Averages All Five" | ablation files |
| 25 | results.tex | Table 13 caption "(Three Training Seeds)" | "(Three Training Seeds for the 69-Bus and ACN Rows, Five Otherwise)" | eval files |
| 26 | main.tex | "(three in ablations and generalization)" | "(three in ablations and in the 69-bus and ACN runs)" | eval files |
| 27 | main.tex | — | Added: "Because seeds are averaged per day first, the intervals and tests treat the trained policies as fixed and do not include the variance between training seeds, which Table 9 reports separately." | `eval/analysis.py` |
| 28 | abstract.tex | "causes no voltage violations" | "keeps every medium-voltage bus above the lower voltage limit" | Sec. VI scope |

**Only one reported value changed: 0.7% → 0.6%. It was a rounding error, and the correction makes the paper's own claim smaller.** No other reported value, table entry or figure was changed.

---

## 4. Equation audit (Agent 03), summary

**Verdict: conditional PASS.** All 12 equations are dimensionally consistent and correct as written. Every derived number recomputes exactly: 4.796 kvar, 12 reward units, [0.145, 0.255] €/kWh, 1440 steps, 14.4 min, |K_i Σε| ≤ 2, iteration limits 8/20. Every constant matches `configs/base.yaml` and the code.

| Eq. | Topic | Code match | Finding | Severity |
|---|---|---|---|---|
| (1) | Power flow | Yes (`powerflow.py:50–58`) | Per-unit and sign convention not stated; tolerance wording (fixed) | minor |
| (2) | Acceptance | Yes (`behavior.py:35–39`) | Ā = 0.7 initially and floor 0.3 not stated; override omits η | minor |
| (3) | Violation rate | Yes | — | none |
| (4) | Corridor | Partly | Minimum-width clipping (fixed) | minor |
| (5) | L1 reward | Yes | V^min_t undefined; ΔV_t vs ΔV^min clash | minor |
| (6) | Residual | Yes | "reproduces the plan" false in general (fixed) | **Major** → fixed |
| (7) | Execution price | No at evaluation | Calibration offset not in the equation (disclosed in text) | **Major** → fixed (disclosure) |
| (8) | Feasible set | Yes | Transformer limit kW only while kvar injected (disclosed) | **Major** → disclosed; experiment needed |
| (9) | L2 reward | Yes | G_{τ,k} undefined; it is a stock penalized every interval | minor |
| (10) | PI multiplier | Yes | Anti-wind-up clip informal | minor |
| (11) | Headroom | Yes | P_i undefined; S_i = 6/10 kVA with an 11-kW draw is an emulation | minor |
| (12) | Secant step | Yes | V^min reused for 0.90 p.u. (name V^crit) | minor |

Notation fixes recommended to the authors, not applied:
- Use s for 60-s steps.
- Rename the corridor centre and width (they clash with c̄ and with the weights w).
- Rename the deficit to D_t.
- Rename the acceptance probability to π^acc.
- Rename the soft-update rate to τ_soft.
- Give the day-ahead price a symbol.
- Superscript the Level-2 action as a^{(2)}.

---

## 5. Numerical verification report (Agent 04)

**Verdict: PASS.** No table cell or quoted number is wrong in substance. One mis-rounded point value was corrected.

How it was checked (read-only, scratch in the session scratchpad):

- **Authors' pipeline rerun.** `build_all` from `reproduce.py` was run on a copy of the repo with the pinned numpy, scipy, pandas and matplotlib versions. torch was stubbed, since the analysis does no tensor maths. All 18 generated files came out **byte-identical** to `paper/generated/`: `numbers.tex`, every `tab_*.tex`, `summary.csv`, `seed_spread.csv`, `tests_*.csv`, `claims.json`.
- **Independent recomputation.** Separate scripts, not the repo's code, read the 541 raw `artifacts/eval/*.csv` files and reproduced every cell of Tables 5–13. They also reproduced the headline figures: 30.8%, 4.1%, 13.0%, 3.99%, 15%/7%, 0.938 p.u., 276 kvar, 12.6%, 3.7–4.3%, 14.0–30.9%, 2.7–6.6%, 0.26%, and others.
- **Data integrity.** 50 distinct 2024 days per run. Requested energy is identical across methods and seeds on each day, so the pairing is valid. SQ and cost/kWh are consistent with energy and cost.
- **Uploaded PDF vs repo source.** All decimal numbers are identical. **The author block is not**: 6 authors in the PDF, 3 in `paper/main.tex`.

| Finding | Status |
|---|---|
| "Level 3 adds 0.7% to the 1440 power flows" — true value 0.647% (1449.3/1440) | **FIXED → 0.6%** (macro `\GPfOverheadNestedSThree`; the code uses `rnd="up"` for a point value, so change it to nearest rounding in `analysis.py`) |
| TOU baseline not revenue-neutral (three-tier tariff, retail €0.132/kWh) vs text "non-pricing baselines charge λ_ref" | **FIXED** (disclosed, incl. "not revenue neutral") |
| Table 13 caption "Three Training Seeds"; the 33-bus and 2019 rows use five | **FIXED** (caption and Sec. IV) |
| "At every penetration level … 30.6–31.0%": 31.0 comes from S4 (load deviation) | **FIXED** → "In S1–S5" |
| Two resolved ablation removals that make the controller cheaper (no curriculum −1.0%/−1.2%; no behavior model −1.0%/−0.8%) were not reported in the text | **FIXED**: sentence added (values recomputed from Table 12) |
| Fig. 4 "the day with the median cost" (50 days, so it is the lower of the two middle days) | **FIXED** |
| S7 "92% fewer violations" without absolute values | **FIXED**: "(0.01% vs 0.16% of the steps)" added |
| Level-3 iteration counts come from seed 0 only | **FIXED**: "(training seed 0)" |
| Table 12 complete framework (645.7) ≠ Table 5 (645.0) | **FIXED**: caption explains seeds 0–2 vs all five |
| Plan vs heuristic "1.3%" computed on the wrong base in code (1.294% vs 1.311%) | Printed value unchanged; code-only note |
| **Major (statistics):** CIs and Wilcoxon p-values average seeds per day, so they are conditional on the 5 trained policies. Resampling seeds too widens the CIs (e.g., nested vs HRL+L3 [−108.5, −85.5] → [−120.8, −75.3]). The conclusions survive: worst nested seed 648.0 < best HRL seed 714.4 | **FIXED (disclosure)**: sentence added in Sec. IV. Seed-level test = EXPERIMENT/analysis for the authors |
| **Major (statistics):** the "resolved" rule (non-overlap of 3 vs 3 seed means) is an α≈0.10 test repeated 20 times. Deadline guard at S5 resolved by €0.1 | OPEN (authors) |
| Minor: Table 5 CIs unpaired (day-to-day price variation dominates); S8 cost counts EV energy only; no uncertainty on S7/decomposition percentages; one test year | OPEN (authors) |
| Not independently verifiable: calibration searches, "bisection on ten days", training wall time across hardware, external facts (IEA, ANSI) | NV |


---

## 6. Reference verification register (Agents 05a, 05b)

39 of 39 references exist.

- **Verified:** 35. All metadata matches, apart from fields that could not be seen.
- **Verified with a correction:** 2 ([9] author name; [27] access date missing).
- **Relevance or wording problems:** 3 ([5], [21], [35]), all fixed in the text.
- **Not confirmed from a primary record:** 1 ([23]).

No retractions or corrections were found.

| # | Key | Status | Note |
|---|---|---|---|
| 1 | iea2026 | VERIFIED | GEVO 2026, released 20 May 2026; all three figures match |
| 2 | ansi_c84 | VERIFIED | Now listed as C84.1-2020 (R2025), optional |
| 3 | clement2010 | VERIFIED | |
| 4 | ortegavazquez2014 | VERIFIED | |
| 5 | ma2013 | VERIFIED, wording fixed | Game-theoretic, not TOU |
| 6 | xu2016priority | VERIFIED | Rule is LLLP; "less laxity first" a fair simplification |
| 7 | wan2019 | VERIFIED | |
| 8 | zhang2020cddpg | VERIFIED | Published Mar 2021 (key says 2020, not printed) |
| 9 | lin2024pricing | CORRECTED | First author Liu (from secondary lists; confirm on publisher page) |
| 10 | liu2023voltage | VERIFIED | Two-layer DRL with Volt/Var layer; relevant to novelty claim |
| 11 | rossi2025grid | VERIFIED | |
| 12 | orfanoudakis2026pinn | VERIFIED | Month (Oct) not seen |
| 13 | jin2023priority | VERIFIED | Battery-swapping setting |
| 14 | orfanoudakis2025ev2gym | VERIFIED | |
| 15 | yeh2023sustaingym | VERIFIED | |
| 16 | aljabri2026 | VERIFIED | Hierarchical DRL + MPC, voltage-aware; consider adding to Table 1 |
| 17 | wang2025flash | VERIFIED | Vol/pages from a secondary source |
| 18 | peng2025multitimescale | VERIFIED | |
| 19 | achiam2017 | VERIFIED | |
| 20 | wang2020voltvar | VERIFIED | |
| 21 | leemput2015 | VERIFIED, citation use fixed | Does not support Q at P = 0 |
| 22 | gholami2024 | VERIFIED | |
| 23 | shen2025reactive | **UNVERIFIED** | Only a secondary citation (MDPI 2026) found |
| 24 | behrouz2025 | VERIFIED | NeurIPS 2025; arXiv 2512.24695 |
| 25 | silver2018residual | VERIFIED | |
| 26 | hirth2018 | VERIFIED | Dash fixed |
| 27 | pecanstreet | NEEDS ACCESS DATE | Author must supply |
| 28 | lee2019acn | VERIFIED | |
| 29 | baran1989 | VERIFIED | |
| 30 | baran1989cap | VERIFIED | |
| 31 | zimmerman2011 | VERIFIED | |
| 32 | ieee_c5712_34 | VERIFIED | Supports a kVA rating (see I-05) |
| 33 | shirmohammadi1988 | VERIFIED | |
| 34 | pfenninger2016 | VERIFIED | |
| 35 | fishbein1975 | VERIFIED, wording fixed | |
| 36 | schulman2017 | VERIFIED | |
| 37 | stooke2020pid | VERIFIED | |
| 38 | lillicrap2016 | VERIFIED | |
| 39 | khodr2008 | VERIFIED | Source of the 141-bus system |

**DOIs.** Candidate DOIs appeared in search results but were **not resolved** at doi.org (blocked). None was inserted. Check each at doi.org before adding:

| Ref | Candidate DOI |
|---|---|
| [3] | 10.1109/TPWRS.2009.2036481 |
| [4] | 10.1049/iet-gtd.2013.0624 |
| [5] | 10.1109/TCST.2011.2174059 |
| [7] | 10.1109/TSG.2018.2879572 |
| [10] | 10.3390/s23031618 |
| [11] | 10.1109/OJVT.2025.3559237 |
| [12] | 10.1016/j.apenergy.2026.128224 |
| [13] | 10.1109/TSG.2023.3250505 |
| [14] | 10.1109/TITS.2024.3510945 |
| [18] | 10.1109/TSTE.2025.3574806 |
| [20] | 10.1109/TSG.2019.2962625 |
| [21] | 10.1016/j.segan.2015.05.002 |
| [22] | 10.1016/j.compeleceng.2024.109160 |
| [28] | 10.1145/3307772.3328313 |
| [29] | 10.1109/61.25627 |
| [31] | 10.1109/TPWRS.2010.2051168 |
| [33] | 10.1109/59.192932 |
| [34] | 10.1016/j.energy.2016.08.060 |
| [39] | 10.1016/j.epsr.2007.10.002 |

The DOIs for [6] (10.1109/TAC.2016.2541305) and [9] (10.1016/j.epsr.2023.109971) come only from secondary sources.

---

## 7. Visual audit (Agent 06)

Checked on rendered pages of `paper_ojies/main.pdf`.

| Item | Result |
|---|---|
| Title page | OJ-IES logo, "Date of publication / DOI" line, orange title, author block with superscript affiliations, corresponding author, ABSTRACT / INDEX TERMS blocks: match the template |
| Headers/footers | "Rashid *et al.*: Three-Timescale …" running head; footer "IEEE OPEN JOURNAL OF THE INDUSTRIAL ELECTRONICS SOCIETY. VOLUME XX, 20XX" |
| Captions | "TABLE n." above tables, "FIGURE n." below figures (class style) |
| Fig. 1 (workflow) | Legible; vertical side label legible at 100% |
| Fig. 2 (architecture) | Legible at 100% zoom |
| Fig. 3 (Level-3 loop) | Legible |
| Fig. 4 (operating day) | Legible; legend below |
| Fig. 5 (penetration) | Legible in colour; bands in 5(a) are hard to tell apart in grayscale (minor) |
| Tables 1–13 | All fit their columns. Tables 5, 7 span two columns. No overfull table boxes |
| Biography page | Six "PLACE PHOTO HERE" boxes (AUTHOR action); the last bio is alone on page 12 |
| LaTeX build | 0 errors, 0 undefined references or citations. Remaining warnings: font-shape substitution and class-level header overfull boxes, which do not change the output |

---

## 8. Writing review (Agent 07)

- **Language:** clear, short sentences and consistent terms. Numbers come from macros, so text and tables cannot drift apart.
- **Honesty:** the paper reports negative results plainly (the heuristic is cheaper; learning does not lower cost). This is a strength, but it conflicts with the title, "Learned Pricing and Dispatch With Voltage Support …", and with contributions 1–2. Consider a title that leads with what the evidence supports (feasible-by-construction dispatch and charger reactive voltage correction), with learning as one component. **This is the authors' decision.** I did not change it.
- **Over-claiming risks:**
  - "feasible by construction" holds for active power only;
  - "belongs in every comparison" holds within the idealized Level 3;
  - "cost grows linearly" (scalability) is asserted from one 141-bus run.
- **Grammar and typography:** my read-through found no grammar errors that needed fixing. Units use siunitx throughout.

---

## 9. Adversarial review (Agent 09), condensed

**Decision under OJ-IES binary review: REJECT.** On a 4-level scale: Major revision, borderline Reject.

Strengths the reviewer acknowledged:
- honest negative results;
- fully paired design;
- full reproducibility pipeline;
- clear ablations.

Ranked reasons:
1. The learning component is not justified by the paper's own ablations (I-06).
2. The safety result belongs to a non-learned loop, with unvalidated converter and actuation assumptions (I-05, I-08, I-09).
3. Missing local volt-var, forecast-MPC and P+Q OPF baselines (I-07).
4. Incremental novelty against two-timescale DRL Volt/VAR and coordinated EV P/Q control (I-10).
5. Simulation only, with a stitched data set: US loads, NL prices, ANSI limit, balanced feeder.

Needs **new experiments** (not done: they would add results, which the integrity rules bar without your authorization):
- apparent-power transformer limit;
- Q restricted to charging vehicles;
- single-step Level 3 with latency and noise, reporting exposure before correction;
- local Q(V) baseline;
- forecast MPC;
- P+Q OPF;
- tuned learned baselines that also get the planning prior;
- unbalanced LV feeder with service-point limits;
- sensitivity to base-load scale and V0, and to an OLTC;
- seed-level statistics;
- a real rebound stress test;
- a scenario where learning helps (uncertain departures and needs).

Uncited related work the reviewer found from search snippets (**not verified, not added**):
- Wang, Qiu, Strbac, Gao, IEEE TII 19(2) 2023;
- two-timescale MADRL voltage control with EV active power (IEEE TSG);
- Kisacikoglu et al., IEEE TSG 6(2) 2015 (charger reactive operation);
- Yang et al., IEEE TPWRS 2024 (bi-level safe SAC, EVs).

---

## 10. OJ-IES compliance matrix (Agent 08)

| Requirement (official OJ-IES page / template) | Status |
|---|---|
| Scope: power systems, smart grid, AI, mobility, simulation | PASS |
| OJ-IES LaTeX template | PASS (mirror class; replace with official download before upload) |
| Page limit: 15 pages at initial submission (from 1 Sep 2026) | PASS (12) |
| Abstract 150–250 words, one paragraph | PASS (249) |
| Abstract without abbreviations, references or displayed equations | PASS (only the proper name "IEEE 33-bus") |
| Index terms, alphabetical | PASS |
| Author affiliations and corresponding author | PASS |
| Institutional primary e-mail for every author | AUTHOR CHECK |
| ORCID for every author | AUTHOR (entered in the portal) |
| Biographies and photos at first submission | **FAIL: placeholders** |
| IEEE reference style | PASS, apart from [27] access date and [23] verification |
| Figures/tables cited in order, captions in template style | PASS |
| Funding / acknowledgment | AUTHOR (unknown) |
| Data availability | PASS (but repository metadata inconsistent, I-16) |
| APC US$2160 (2026), CC BY open access | Information only |
| Submission via the Author Portal (ieee.atyponrex.com/journal/oj-ies) | Information only |

---

## 11. Scorecard (out of 10; an honest assessment, not a target)

| Dimension | Score | Evidence |
|---|---|---|
| 1. Novelty / originality | 5 | Narrow conjunctive claim defensible as worded; components are prior art; Level 1 shown to add nothing (I-06, I-10) |
| 2. Technical soundness | 6 | Correct implementation; idealized Level 3 and kW-only transformer limit (I-05, I-08, I-09) |
| 3. Mathematical rigor | 8 | All equations correct; 3 major descriptive mismatches fixed; notation overloads remain (I-27, I-28) |
| 4. Numerical consistency / reproducibility | 9 | Byte-identical rerun of the authors' pipeline and independent recomputation of every table; one mis-rounding fixed; inference is conditional on the trained policies |
| 5. Experimental design and baselines | 5 | Paired design and bootstrap are good; missing volt-var, MPC and P+Q OPF; untuned baselines (I-07, I-14, I-15) |
| 6. References | 8 | 39/39 exist; 1 unconfirmed, 1 missing access date; positioning omits closest work (I-10, I-20, I-21) |
| 7. Figures and tables | 8 | Legible and consistent; minor grayscale issue in Fig. 5(a) |
| 8. Writing clarity | 8 | Clear and honest; title/contribution framing over-states learning |
| 9. OJ-IES format compliance | 7 | Everything except bios/photos, ORCID/e-mails and funding, which only the authors can supply |
| 10. Reviewer robustness | 4 | Adversarial verdict: Reject under binary review |

---

## 12. Final QA certificate (Agent 10)

| Check | Result |
|---|---|
| `paper_ojies/main.tex` compiles (pdflatex ×2) | PASS, 0 errors |
| Undefined references / citations | 0 |
| Page count ≤ 15 | 12 |
| Abstract word count | 249 (rendered text) |
| Standalone zip compiles | PASS (test-compiled from the zip contents, 12 pages) |
| No reported number changed except corrections | PASS: one mis-rounded macro corrected (0.7 → 0.6, smaller claim); all other numbers come unchanged from `generated/` |
| No reference invented; no DOI inserted | PASS |
| No new experiments, data or claims added | PASS |
| Integrity flags left open for the authors | I-03, I-04, I-06, I-07, I-10, I-14, I-16, I-20, I-21, I-32 |

QA verdict: **editorially formatted for OJ-IES; not ready for submission** until the AUTHOR items are completed. A decision on the experiment items is strongly recommended before submission, given the binary review.

## 13. HOD approval record

| Field | Value |
|---|---|
| Approver | — |
| Date | — |
| Decision | **PENDING HUMAN APPROVAL** |
| Note | No human approver was available in this session. No sign-off has been simulated or assumed. |
