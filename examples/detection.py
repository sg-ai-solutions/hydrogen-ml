"""From the raw file of DB1 to the detection results: events found, false alarms and delay.

    uv run python examples/detection.py

Needs `data/raw/DB1-pemwe-hannover/Electrochemical_data.csv.gz` (see "Datasets" in the README). The first run reads the
whole file and keeps a copy in `data/processed/DB1/`, so the later ones are faster.
"""

from hydrogen_ml import db1, db1_detect as D, db1_health as H

df = db1.load_db1()
interruptions = H.interruptions(db1.find_gaps(df, min_gap_h=0.1), min_gap_h=1.0)
holds = H.clean_holds(db1.hold_current(df), interruptions)
peis = db1.hfr_from_eis(df, techniques=(2, 4))

# current, temperature and resistance of every hold, each minus its median over the previous 100 h
table = D.trailing_residuals(D.hold_features(holds, peis))
events = D.add_windows(D.typed_events(db1.events_table()), table["time_h"])
labels = D.label_rows(table["time_h"], events)
print(f"{len(table):,} holds, {(labels >= 0).sum():,} of them in the windows of {len(events)} documented events")

# fitted once on 150-2,300 h, tested on everything after: a z-score on the residuals, or a gap in the data
z = D.run_detector(table, labels, lambda: D.ResidualZ("residual"), "frozen")
gap = D.run_detector(table, labels, D.GapCheck, "frozen")
for q in (0.99, 0.999):
    r = D.evaluate(D.combine_runs([z, gap]), events, q)
    found = round(r["detection_rate"] * r["n_unplanned_detectable"])
    print(f"threshold at the {q:.1%} quantile: {found} of {r['n_unplanned_detectable']} unplanned events found, "
          f"median delay {r['median_delay_h']:.1f} h")
    print(f"  alarm episodes: {r['true_episodes']} true, {r['false_episodes']} false ({r['false_episode_share']:.0%} "
          f"of these), {r['planned_episodes']} during planned work; {r['false_alarms_per_1000h']:.1f} false per 1,000 h")
