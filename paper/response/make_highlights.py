"""Highlight the revised passages of paper/main.pdf in yellow and cut one
screenshot per editor comment for the response letter.

Usage: python paper/response/make_highlights.py
Writes paper/response/main_highlighted.pdf and paper/response/figs/cNN.png.
"""
import pathlib, sys
import pymupdf

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "paper" / "main.pdf"
OUT = ROOT / "paper" / "response"
YELLOW = (1.0, 0.93, 0.0)

# comment id -> list of (page or None, phrase); phrases are searched in the PDF
SPEC = {
 1: [(1, "Prices change hourly, the plugged-in fleet every few minutes and bus voltages with every change in load")],
 2: [(1, "The controller is evaluated with AC power flow on IEEE 33"), (1, "and 69-bus feeders, using real prices and household loads, a"), (1, "synthetic residential fleet and recorded workplace sessions, over"), (1, "50 held-out days.")],
 3: [(1, "provided that the household load alone keeps every bus voltage above the lower limit.")],
 4: [(1, "electric-car sales exceeded 20 million in 2025, one quar"), (1, "ter of all new cars sold, and are expected to reach 23 million"), (1, "in 2026 [1]")],
 5: [(1, "Four requirements constrain"), (1, "this choice. Every bus voltage must stay at or above the lower voltage limit. Every charger and every aggregator transformer must stay within its rating. Every vehicle must leave charged whenever its dwell time allows it. Finally, the mean retail price paid must equal the flat tariff that the drivers would otherwise pay (revenue neutrality).")],
 6: [(2, "Reactive voltage correction bounded by the inverter"), (2, "rating. Level 3 limits the reactive power of each charger to the capacity that its inverter rating leaves beside the active charging power [21], so curtailing active power never reduces the reactive capability.")],
 7: [(2, "All methods are simulated with AC power flow on two IEEE feeders with ENTSO-E prices [26], Pecan Street loads [27] and ACN-Data sessions [28] and compared on the same 50 held-out days, with five training seeds per learned method.")],
 8: [(2, "Section II describes the system model. Section III presents"), (2, "the controller, and Section IV details the setup. Section V reports the results, Section VI discusses them, and Section VII concludes the paper.")],
 9: [(2, "chosen to span the electrical distance from the substation (Table II). The magnitude of the path impedance between the substation and the aggregator buses ranges from 2.6 to 14.4"), (2, "A bus with a short path is electrically strong (its voltage changes little with load); a bus with a long path is weak.")],
 10: [(2, "500 kVA is a standard rating of three"), (2, "phase pad-mounted distribution transformers [32]. The limit is active at this value: the vehicles of the largest aggregator at 80% penetration could together draw 686 kW.")],
 11: [(3, "The household load profile")],
 12: [(3, "base-load scaling factor"), (3, "It is calibrated as the largest value, searched in steps of 0.01, for which the lowest bus voltage of the feeder without EVs stays at or above 0.955 p.u. in every hour of the year.")],
 13: [(3, "Renewable generation."), (3, "Scenario S8 (Section IV) adds rooftop photovoltaic (PV) generation with forecast uncertainty.")],
 14: [(3, "The initial SoC is clipped to [0.05, 0.9], which excludes vehicles that arrive empty and vehicles that have almost nothing to charge. The target SoC is at least 0.05 above the initial SoC, so every vehicle requests energy.")],
 15: [(3, "Fleets. The main experiments use a synthetic residential fleet. Arrival time, dwell time, initial and target state of charge (SoC) and battery capacity are drawn independently for each vehicle from the distributions in Table II."), (3, "so every vehicle requests energy.")],
 16: [(3, "energy request"), (3, "of a vehicle is the energy needed to raise its SoC from the initial to the target value, i.e., their difference times the battery capacity."), (3, "A request is capped at the energy that the charger can deliver during the dwell time, so every request is physically feasible.")],
 17: [(3, "The response to price belongs to the simulated environment: the controller influences it through the price but cannot decide it.")],
 18: [(3, "The execution price pk is the retail price (e/kWh) that aggregator k offers for the energy charged in the current dispatch interval;")],
 19: [(3, "One exception protects deadlines: a vehi"), (3, "cle that can no longer wait charges at any price. This applies when its remaining need ei exceeds 70% of the energy that the charger can still supply before departure")],
 20: [(3, "We report eight daily metrics. Cost is the daily energy cost (e), also given per delivered kWh. Service quality (SQ) is the delivered divided by the requested energy."), (3, "is the lowest bus voltage of the day, averaged over days. Curtailment (Curt.) is the energy that Level 3 sheds, and unmet energy is the need left at departure (both in kWh per day). Retail is the mean retail price paid.")],
 21: [(3, "Fig. 1. Workflow of the study, from the public input data to the reported results. A single script executes all stages in sequence, so every reported number can be regenerated.")],
 22: [(4, "The reward is designed for this problem rather than taken from earlier work.")],
 23: [(4, "A. Level 1: Price Corridor (PPO, 60 min)")],
 24: [(6, "Three rows of Table XII isolate the timescales."), (9, "60-min pricing and dispatch only 647.1 0.983 0.23 809.6 0.983 1.21", {"pad": 130})],
 25: [(5, "The two limits bound the computation of one 60-s step and leave a margin over the need observed at nominal load, at most 6 and 11 power flows")],
 26: [(5, "Scenarios S1, S2, S3 and S5 represent different levels of EV penetration.")],
 27: [(5, "a time-of-use (TOU) timer")],
 28: [(7, "COST, SERVICE AND VOLTAGE METRICS OF ALL METHODS IN THE MAIN CASE", {"full": True})],
 29: [(3, "The violation rate (Viol.) is the share of the day during which the feeder is below the lower voltage limit"), (3, "The rate measures duration, not depth: 1% means that at least one bus was below 0.95 p.u. during 14.4 min of the day, not that the voltage deviated by 1%;")],
 30: [(6, "Table VI reports the grid-side quantities of the main case.")],
 31: [(9, "141-bus, 960 EVs", {"pad": 150}), (7, "The last row of Table XIII addresses scale.")],
 32: [(8, "The reason is structural.")],
 33: [(8, "it restores the lower voltage"), (9, "limit whenever the chargers")],
 34: [(9, "suffices; oth"), (9, "erwise, it sheds EV power.")],
 35: [(9, "Three conditions limit the scope of this statement.")],
 36: [(9, "Network: the feeders are radial and balanced. The IEEE benchmarks describe three-phase feeders with equally loaded phases, so their per-phase equivalent, which we solve, is exact for them.")],
 37: [(1, "priced charging at aggregators [9]. Recent"), (1, "voltage [10], the impact of charging on the grid [11] or"), (1, "physics-informed learning under voltage constraints [12], and"), (1, "combine a priority rule with deep RL [13]")],
 38: [(9, "Scalability. Three properties let the design extend to larger systems:"), (9, "Level 3 needs only voltage measurements and power"), (9, "flow solutions, whose cost grows linearly with the number of buses of a radial feeder; the shared Level-2 actor serves any number of aggregators without retraining; and no level"), (9, "solves an optimization problem over all vehicles. The 141-bus experiment is consistent with these properties: no violations and an unchanged cost ranking, whereas the LP-OPF became too slow to run on all days. Systems with several feeders remain to be tested.")],
}

# extra context screenshots for some comments: comment -> list of (page, phrase)
# extra space below the highlighted text, so the whole changed passage shows
PADB = {(4, 1): 4, (31, 7): 60, (33, 8): 10, (38, 9): 4}

EXTRA = {
 13: [(6, "Scenario S8 adds rooftop PV generation whose realized output deviates from its forecast")],
 29: [(6, "lower voltage limit in 3.99% of the 60-s steps, as defined in (3), i.e., for about 58 min per day.")],
 36: [(2, "Both benchmarks describe balanced three-phase feeders")],
 37: [(2, "model-predictive control for voltage-aware coordination [16]"), (2, "to Volt-VAR control [18]."), (2, "have supported voltage with reactive power [21], [22] and"), (2, "with learned reactive power dispatch under EV load [23].")],
 23: [(4, "(PPO, 60 min)", {"full": True, "pad": 70})],
}

def column_box(page, rects, pad=26, full=False, padb=26):
    W = page.rect.width
    x0 = min(r.x0 for r in rects); x1 = max(r.x1 for r in rects)
    if full:
        xa, xb = 40, W - 40
    elif x0 > W / 2 - 5:
        xa, xb = W / 2 + 2, W - 40
    elif x1 < W / 2 + 5:
        xa, xb = 40, W / 2 - 2
    else:
        xa, xb = 40, W - 40
    y0 = min(r.y0 for r in rects) - pad; y1 = max(r.y1 for r in rects) + padb
    # never cut through a line of text: move each edge to a line boundary
    for _ in range(3):
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                lb = pymupdf.Rect(l["bbox"])
                if lb.x1 < xa or lb.x0 > xb or lb.height > 30:
                    continue
                if lb.y0 < y0 < lb.y1:
                    y0 = lb.y0 - 1.5
                if lb.y0 < y1 < lb.y1:
                    y1 = lb.y1 + 1.5
    return pymupdf.Rect(xa, max(y0, 30), xb, min(y1, page.rect.height - 30))

def find(page, phrase):
    hits = page.search_for(phrase, quads=True)
    return hits

def main():
    doc = pymupdf.open(SRC)
    clips = {}
    missing = []
    pads, fulls = {}, set()
    for cid, items in list(SPEC.items()):
        for k, group in enumerate([items] + ([EXTRA[cid]] if EXTRA.get(cid) else [])):
            by_page = {}
            for item in group:
                pno, phrase = item[0], item[1]
                opts = item[2] if len(item) > 2 else {}
                page = doc[pno - 1]
                q = find(page, phrase)
                if not q:
                    missing.append((cid, pno, phrase)); continue
                annot = page.add_highlight_annot(q)
                annot.set_colors(stroke=YELLOW); annot.update()
                by_page.setdefault(pno, []).extend(x.rect for x in q)
                pads[(cid, k, pno)] = max(pads.get((cid, k, pno), 26), opts.get("pad", 26))
                if opts.get("full"): fulls.add((cid, k, pno))
            for pno, rects in by_page.items():
                W = doc[pno - 1].rect.width
                full = [r for r in rects if r.x0 < W / 2 - 5 and r.x1 > W / 2 + 5]
                left = [r for r in rects if r.x1 <= W / 2 + 5]
                right = [r for r in rects if r.x0 >= W / 2 - 5]
                pad = pads[(cid, k, pno)]
                if full or (cid, k, pno) in fulls:
                    clips.setdefault(cid, []).append((pno, rects, pad, True))
                else:
                    for part in (left, right):
                        if part:
                            clips.setdefault(cid, []).append((pno, part, pad, False))
    doc.save(OUT / "main_highlighted.pdf", garbage=3, deflate=True)
    hdoc = pymupdf.open(OUT / "main_highlighted.pdf")
    for cid, parts in clips.items():
        for n, (pno, rects, pad, full) in enumerate(parts):
            page = hdoc[pno - 1]
            clip = column_box(page, rects, pad, full, PADB.get((cid, pno), 26))
            pix = page.get_pixmap(clip=clip, dpi=200, annots=True)
            name = f"c{cid:02d}" + ("" if n == 0 else chr(ord('a') + n)) + ".png"
            pix.save(OUT / "figs" / name)
    for m in missing:
        print("MISSING", m)
    print("pages:", {cid: sorted({x[0] for x in v}) for cid, v in clips.items()})
    return 1 if missing else 0

if __name__ == "__main__":
    sys.exit(main())
