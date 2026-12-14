"""Planner intent layer (src/pristina/planner_tools.py): paraphrases in sq / sr-Latn / sr-Cyrl / en, abstention,
no-guess cases and evidence. Expected values are computed here from the data files with pandas, never typed
from the eval set, and none of the questions below is in demo/pristina/eval.csv."""
import re
from pathlib import Path

import pandas as pd
import pytest

from cityqa.pipeline import ABSTAIN
from pristina.flags import compute_headways, zone_distances
from pristina.planner_tools import answer_planner, fold, name_key, parse_dates

DATA = Path(__file__).resolve().parents[1] / "demo" / "pristina" / "data"


def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, dtype=str, keep_default_na=False, encoding="utf-8")


PUNCT, COMP, TRAF = rd("punctuality.csv"), rd("complaints.csv"), rd("traffic_counts.csv")
STOPS, TRIPS, TIMES = rd("stops.txt"), rd("trips.txt"), rd("stop_times.txt")


def ask(q: str) -> dict | None:
    return answer_planner(q, DATA)


def numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", text.replace(",", ""))]


def has_number(text: str, want: float, tol: float = 0.051) -> bool:
    return any(abs(v - want) <= tol for v in numbers(text))


def abstained(res: dict | None) -> bool:
    return res is not None and res["answer"] == ABSTAIN + "." and bool(res["evidence"])


def punct(line: str, week: str) -> pd.Series:
    return PUNCT[(PUNCT.route_id == f"L{line}") & (PUNCT.week_start == week)].iloc[0]


# ---------------------------------------------------------------- punctuality: one cell per line and week
@pytest.mark.parametrize("q,line,week", [
    ("What share of trips was on time for line 3 in the week of 2026-10-19?", "3", "2026-10-19"),
    ("On-time percentage of L6 during the week starting 2026-09-14", "6", "2026-09-14"),
    ("Sa për qind e udhëtimeve ishin në kohë për linjën 8 gjatë javës që fillon më 2026-11-02?", "8", "2026-11-02"),
    ("Sa është përqindja e kohëzgjatjes në kohë e linjës 1 në javën 2026-09-28?", "1", "2026-09-28"),
    ("Koliki je procenat vožnji na vreme za liniju 4 u nedelji koja počinje 2026-10-26?", "4", "2026-10-26"),
    ("Колики је проценат вожњи на време за линију 2 у недељи која почиње 2026-09-07?", "2", "2026-09-07"),
])
def test_on_time_share_is_a_single_cell_shown_as_a_percentage(q, line, week):
    res = ask(q)
    want = float(punct(line, week).on_time_share) * 100
    assert res and res["route"] == "planner:punctuality_share" and has_number(res["answer"], want)
    ev = res["evidence"][0]
    assert ev["source_id"] == "punctuality.csv" and f"week_start={week}" in ev["claim"]
    row = PUNCT.index[(PUNCT.route_id == f"L{line}") & (PUNCT.week_start == week)][0] + 1
    assert ev["locator"] == f"row {row}"


@pytest.mark.parametrize("q,line,week", [
    ("What was the average delay of line 6 in the week starting 2026-11-02?", "6", "2026-11-02"),
    ("Sa minuta vonesë mesatare pati linja 1 gjatë javës që fillon më 2026-10-05?", "1", "2026-10-05"),
    ("Prosečno kašnjenje linije 5 u nedelji koja počinje 2026-10-12?", "5", "2026-10-12"),
    ("Просечно кашњење линије 3 у недељи која почиње 2026-09-21?", "3", "2026-09-21"),
])
def test_mean_delay_of_a_line_in_a_week(q, line, week):
    res = ask(q)
    assert res and res["route"] == "planner:punctuality_delay"
    assert has_number(res["answer"], float(punct(line, week).mean_delay_min))


def test_worst_line_and_threshold_lists():
    wk = PUNCT[PUNCT.week_start == "2026-11-09"].assign(on=lambda d: d.on_time_share.astype(float))
    worst = wk.sort_values("on").route_id.iloc[0][1:]
    assert has_number(ask("Which line was the least punctual in the week starting 2026-11-09?")["answer"], int(worst))
    assert has_number(ask("Cila linjë kishte përqindjen më të ulët në kohë në javën që fillon më 2026-11-09?")["answer"],
                      int(worst))
    below = sorted(int(r[1:]) for r in wk[wk.on < 0.8].route_id)
    res = ask("Which lines were below 80% on time in the week starting 2026-11-09?")
    assert [int(n) for n in re.findall(r"\d+", res["answer"].split(":")[1])][:len(below)] == below
    sr = ask("Koje linije su imale ispod 80% vožnji na vreme u nedelji koja počinje 2026-11-09?")
    assert sr["answer"].endswith("; ".join(map(str, below)) + ".")
    assert ask("Koja linija je imala najveće kašnjenje u nedelji koja počinje 2026-10-26?")["route"] == \
        "planner:punctuality_extreme"


def test_a_date_inside_a_week_maps_to_that_week_but_not_when_the_question_says_starting():
    res = ask("What percentage of trips ran on time on line 2 in the week of 2026-11-18?")
    assert res and has_number(res["answer"], float(punct("2", "2026-11-16").on_time_share) * 100)
    assert abstained(ask("What percentage of trips ran on time on line 2 in the week starting 2026-11-18?"))


# ---------------------------------------------------------------- complaints: join to stop names
@pytest.mark.parametrize("q,stop", [
    ("How many complaints mention the stop Dragodan Veri?", "Dragodan Veri"),
    ("How many complaints about stop Hajvalia Qendra?", "Hajvalia Qendra"),
    ("Sa ankesa ka stacioni Gërmia?", "Gërmia"),
    ("Koliko pritužbi je podneto za stanicu Čaglavica?", "Çagllavica"),          # Serbian spelling of the name
    ("Колико притужби има за станицу Драгодан Вери?", "Dragodan Veri"),          # Cyrillic spelling
    ("Koliko pritužbi ima za stanicu Sheshi Nëna Terezë?", "Sheshi Nëna Terezë"),
])
def test_complaints_per_stop_name_matches_any_spelling(q, stop):
    sid = STOPS[STOPS.stop_name == stop].stop_id.iloc[0]
    res = ask(q)
    assert res and res["route"] == "planner:complaints_count"
    assert has_number(res["answer"], int((COMP.stop_id == sid).sum()))
    assert {e["source_id"] for e in res["evidence"]} == {"complaints.csv", "stops.txt"}


def test_complaint_filters_combine_line_category_language_and_period():
    n = ((COMP.line_id == "L4") & (COMP.category == "overcrowding")).sum()
    assert has_number(ask("How many complaints in category overcrowding on line 4?")["answer"], int(n))
    nov = COMP[(COMP.date >= "2026-11-01") & (COMP.date <= "2026-11-30")]
    assert has_number(ask("How many complaints were filed in November?")["answer"], len(nov))
    assert has_number(ask("Sa ankesa janë regjistruar gjatë nëntorit?")["answer"], len(nov))
    assert has_number(ask("How many complaints on 2026-11-15?")["answer"], int((COMP.date == "2026-11-15").sum()))
    assert has_number(ask("How many safety complaints are there?")["answer"], int((COMP.category == "safety").sum()))
    assert has_number(ask("Koliko pritužbi je napisano na jeziku sa oznakom sr-Latn?")["answer"],
                      int((COMP.language == "sr-Latn").sum()))


def test_which_stop_line_or_category_has_the_most_complaints():
    top_stop = COMP[COMP.stop_id != ""].stop_id.value_counts().index[0]
    name = STOPS[STOPS.stop_id == top_stop].stop_name.iloc[0]
    for q in ("Which stop received the most complaints?", "Koja stanica ima najviše pritužbi?",
              "Cili stacion ka më shumë ankesa?"):
        assert name in ask(q)["answer"]
    top_line = COMP[COMP.line_id != ""].line_id.value_counts().index[0][1:]
    assert has_number(ask("Which line has the most complaints?")["answer"], int(top_line))
    assert COMP.category.value_counts().index[0] in ask("Which category has the most complaints?")["answer"]


# ---------------------------------------------------------------- traffic
def test_junction_totals_speeds_and_extremes():
    j = TRAF[TRAF.junction_name == "Rrethi i Veternikut"]
    d = j[j.date == "2026-11-20"]
    assert has_number(ask("Sa automjete ka kaluar gjithsej te kryqëzimi Rrethi i Veternikut më 2026-11-20?")["answer"],
                      int(d.vehicles.astype(int).sum()))
    h9 = j[j.hour == "9"].avg_speed_kmh.astype(float).mean()
    assert has_number(ask("Kolika je prosečna brzina na raskrsnici Rrethi i Veternikut u 9 sati?")["answer"], h9)
    assert has_number(ask("What is the average speed at the junction Rrethi i Veternikut at 09:00?")["answer"], h9)
    haj = TRAF[TRAF.junction_name == "Hyrja e Hajvalisë"]
    by_hour = haj.assign(s=haj.avg_speed_kmh.astype(float)).groupby(haj.hour.astype(int)).s.mean()
    res = ask("Which hour has the lowest average speed at the junction Hyrja e Hajvalisë?")
    assert f"hour {by_hour.idxmin()}" in res["answer"]
    assert has_number(ask("Highest hourly vehicle count at the junction Hyrja e Hajvalisë?")["answer"],
                      int(haj.vehicles.astype(int).max()))


# ---------------------------------------------------------------- zones
def test_zone_population_and_coverage_by_radius():
    zd = {z["zone_id"]: z for z in zone_distances(DATA)}
    assert has_number(ask("How many people live in the new zone Hajvalia Lindje?")["answer"], zd["Z2"]["population"])
    assert has_number(ask("What is the population of zone Z4?")["answer"], zd["Z4"]["population"])
    assert has_number(ask("Total population of all new residential zones?")["answer"],
                      sum(z["population"] for z in zd.values()))
    res = ask("Koje stambene zone nemaju nijednu stanicu u krugu od 400 m?")
    for z in zd.values():
        assert (z["name"] in res["answer"]) == (z["stops_within"] == 0)
    served = sum(1 for z in zd.values() if z["stops_within"] > 0)
    assert has_number(ask("Колико зона има бар једну станицу у кругу од 400 м?")["answer"], served)
    res = ask("Which zones have no stop within 100 m?")   # another radius is honoured
    assert all(z["name"] in res["answer"] for z in zone_distances(DATA, {"zone_stop_distance_m": 100.0})
               if z["stops_within"] == 0)


# ---------------------------------------------------------------- schedule joins
def test_peak_headway_and_lists():
    heads = compute_headways(DATA)
    assert has_number(ask("What is the peak headway of line 2 in minutes?")["answer"], heads["L2"]["peak_min"])
    assert has_number(ask("Cili është intervali i linjës 7 në orët e pikut?")["answer"], heads["L7"]["peak_min"])
    assert has_number(ask("What is the off-peak headway of line 3?")["answer"], heads["L3"]["offpeak_min"])
    above = sorted(int(r[1:]) for r, h in heads.items() if h["peak_min"] > 10)
    res = ask("Which lines have a peak headway longer than 10 minutes?")
    assert [int(n) for n in re.findall(r"\d+", res["answer"].split(":")[-1])] == above


def test_first_and_last_departure_trip_counts_and_stops_served():
    t = TRIPS[(TRIPS.route_id == "L3") & (TRIPS.direction_id == "1")].trip_id
    first = TIMES[TIMES.trip_id.isin(t) & (TIMES.stop_sequence == "1")].departure_time
    assert first.min() in ask("When does the first bus of line 3 depart in direction 1?")["answer"]
    assert first.max() in ask("What time does the last bus of line 3 leave the first stop in direction 1?")["answer"]
    n = len(TRIPS[(TRIPS.route_id == "L5") & (TRIPS.direction_id == "0")])
    assert has_number(ask("How many departures does line 5 have per day in direction 0?")["answer"], n)
    tids = TRIPS[TRIPS.route_id == "L6"].trip_id
    stops = TIMES[TIMES.trip_id.isin(tids)].stop_id.nunique()
    for q in ("How many stops does line 6 serve?", "Sa stacione ka linja 6?", "Koliko stanica opslužuje linija 6?"):
        assert has_number(ask(q)["answer"], stops), q


def test_stop_names_in_the_other_language():
    assert "Zelena pijaca" in ask("What is the Serbian name of the stop Tregu i Gjelbër?")["answer"]
    assert "Tehnički fakultet" in ask("Si quhet Fakulteti Teknik në serbisht?")["answer"]
    assert "Stacioni i Autobusëve" in ask("What is the Albanian name of the stop Autobuska stanica?")["answer"]
    assert abstained(ask("Kako se na srpskom zove stanica Arbëria?"))     # stop_name_sr is empty for it


# ---------------------------------------------------------------- abstention and no-guess
@pytest.mark.parametrize("q", [
    "How many complaints were recorded for line 9?",
    "Sa për qind e udhëtimeve ishin në kohë në linjën 12 në javën që fillon më 2026-10-12?",
    "Koliko procenata vožnji je bilo na vreme na liniji 3 u nedelji koja počinje 2025-03-03?",
    "What is the population of zone Z8?",
    "Sa është popullsia e zonës së re Foobar Jug?",
    "Koliko pritužbi ima za stanicu Foobar Centar?",
    "How many vehicles were counted at the junction Rrethi i Veternikut on 2026-12-24?",
    "How many complaints were filed in January?",
    "How many passengers use line 5 each day?",
    "Sa pasagjerë hipën në stacionin Gërmia javën e kaluar?",
    "Колико путника је ушло на станици Универзитет?",
    "What do people say about line 3 on Twitter?",
    "Какво је расположење грађана на Фејсбуку о линији 2?",
    "What is the ticket revenue of line 1?",
])
def test_things_the_data_does_not_hold_get_the_cityqa_abstention(q):
    res = ask(q)
    assert abstained(res), res
    assert res["route"].startswith("planner:abstain") and all({"source_id", "locator", "claim"} <= set(e) for e in res["evidence"])
    assert not numbers(res["answer"])


@pytest.mark.parametrize("q", [
    "Hello", "What is the weather in Pristina?", "Tell me about line 5.",
    "How many complaints per day on average?",
    "What was the highest vehicle count at the Hajvalia entrance junction?",   # not a junction name in the data
    "Show the complaints recorded for line 5", "What is the on-time share of line 2?",   # no week named
])
def test_unclear_questions_return_none_so_the_cityqa_engine_answers(q):
    assert ask(q) is None


# ---------------------------------------------------------------- evidence and helpers
def test_evidence_rows_are_real_and_cite_file_and_row():
    res = ask("How many complaints were recorded for line 5 between 2026-11-01 and 2026-11-30?")
    sel = COMP[(COMP.line_id == "L5") & (COMP.date >= "2026-11-01") & (COMP.date <= "2026-11-30")]
    assert has_number(res["answer"], len(sel))
    cited = [e for e in res["evidence"] if e["locator"].startswith("row ")]
    assert cited and all(e["source_id"] == "complaints.csv" for e in cited)
    for e in cited:
        r = COMP.iloc[int(e["locator"].split()[1]) - 1]
        assert f"complaint_id={r.complaint_id}" in e["claim"] and r.line_id == "L5"


def test_answers_follow_the_question_language_and_keep_names_unchanged():
    cy = ask("Колико притужби има за станицу Sheshi Nëna Terezë?")
    assert "притужби" in cy["answer"] and "Sheshi Nëna Terezë" in cy["answer"]
    assert "ankesa" in ask("Sa ankesa janë regjistruar për linjën 2?")["answer"]
    assert "complaints" in ask("How many complaints for line 2?")["answer"]
    assert "pritužbi" in ask("Koliko je pritužbi evidentirano za liniju 2?")["answer"]


def test_name_folding_and_dates():
    assert fold("Čaglavica Ђурђево Gërmia") == "caglavica djurdjevo germia"
    assert name_key("Шеши Нена Терезе") == name_key("Sheshi Nëna Terezë")
    assert name_key("Çagllavica") == name_key("Čaglavica")
    assert parse_dates("od 16.11.2026 do 2026-11-30 i 3 november 2026") == ["2026-11-16", "2026-11-30", "2026-11-03"]


def test_never_raises_and_handles_empty_input():
    assert ask("") is None and ask("   ") is None
    assert answer_planner("How many complaints?", DATA / "missing") is None


# ================================================================ general capabilities (held-out gaps)
# Expected values below are computed from the data with pandas; the phrasings are written for these tests only.
ROUTES = rd("routes.txt")
PN = PUNCT.assign(on=PUNCT.on_time_share.astype(float), delay=PUNCT.mean_delay_min.astype(float),
                  line=PUNCT.route_id.str[1:].astype(int))
TN = TRAF.assign(veh=TRAF.vehicles.astype(int), speed=TRAF.avg_speed_kmh.astype(float), h=TRAF.hour.astype(int))
JV = "Rrethi i Veternikut"


def line_name(n: int) -> str:
    return ROUTES[ROUTES.route_short_name == str(n)].route_long_name.iloc[0]


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def hour_in(text: str, h: int) -> bool:
    return re.search(rf"(?<![\d.]){h}(?![\d.])", text) is not None


# ---------------------------------------------------------------- gap 1: superlatives over groups
LINE_MEANS = PN.groupby("line").on.mean()
DELAY_MEANS = PN.groupby("line").delay.mean()


@pytest.mark.parametrize("q,line,val,is_pct", [
    ("Which line has the worst on-time share?", LINE_MEANS.idxmin(), LINE_MEANS.min(), False),
    ("Which line had the best on-time percentage overall?", LINE_MEANS.idxmax(), LINE_MEANS.max(), True),
    ("Cila linjë ka përqindjen më të keqe në kohë?", LINE_MEANS.idxmin(), LINE_MEANS.min(), True),
    ("Cila linjë ka përqindjen më të mirë në kohë?", LINE_MEANS.idxmax(), LINE_MEANS.max(), True),
    ("Koja linija ima najlošiji procenat vožnji na vreme?", LINE_MEANS.idxmin(), LINE_MEANS.min(), True),
    ("Koja linija ima najbolji udeo vožnji na vreme?", LINE_MEANS.idxmax(), LINE_MEANS.max(), False),
    ("Која линија има најгори проценат вожњи на време?", LINE_MEANS.idxmin(), LINE_MEANS.min(), True),
    ("Која линија има најбољи проценат вожњи на време?", LINE_MEANS.idxmax(), LINE_MEANS.max(), True),
    ("Which line has the lowest on-time share? Give its full name.", LINE_MEANS.idxmin(), LINE_MEANS.min(), False),
])
def test_worst_and_best_line_by_on_time_share_returns_the_full_line_name(q, line, val, is_pct):
    res = ask(q)
    assert res and res["route"] == "planner:punctuality_line_extreme", res
    assert line_name(line) in res["answer"] and has_number(res["answer"], round(val * 100, 1), 0.06)
    if is_pct:
        assert pct(val) in res["answer"]
    assert any(e["source_id"] == "routes.txt" for e in res["evidence"])


@pytest.mark.parametrize("q,line,val", [
    ("Which line has the worst average delay?", DELAY_MEANS.idxmax(), DELAY_MEANS.max()),         # worst delay = max
    ("Which line has the highest average delay?", DELAY_MEANS.idxmax(), DELAY_MEANS.max()),
    ("Which line has the best average delay across all weeks?", DELAY_MEANS.idxmin(), DELAY_MEANS.min()),
    ("Cila linjë ka vonesën mesatare më të madhe?", DELAY_MEANS.idxmax(), DELAY_MEANS.max()),
    ("Koja linija ima najveće prosečno kašnjenje?", DELAY_MEANS.idxmax(), DELAY_MEANS.max()),
    ("Која линија има најмање просечно кашњење?", DELAY_MEANS.idxmin(), DELAY_MEANS.min()),
])
def test_delay_superlatives_worst_is_the_largest_delay(q, line, val):
    res = ask(q)
    assert res and line_name(line) in res["answer"] and has_number(res["answer"], val, 0.006)


def test_worst_delay_and_worst_on_time_within_one_week_point_in_opposite_directions():
    wk = PN[PN.week_start == "2026-11-09"]
    worst_delay = wk.sort_values("delay").line.iloc[-1]
    worst_on_time = wk.sort_values("on").line.iloc[0]
    assert line_name(worst_delay) in ask("Which line had the worst delay in the week starting 2026-11-09?")["answer"]
    assert line_name(worst_on_time) in ask("Which line had the worst on-time share in the week starting 2026-11-09?")["answer"]


def test_top_three_lines_are_listed_in_order():
    worst3 = LINE_MEANS.sort_values().index[:3]
    ans = ask("Which are the three worst lines for on-time share?")["answer"]
    assert [ans.index(line_name(n)) for n in worst3] == sorted(ans.index(line_name(n)) for n in worst3)


TOTALS = TN.groupby("junction_name").veh.sum()
SPEED_BY_HOUR = TN[TN.junction_name == JV].groupby("h").speed.mean()
VEH_BY_HOUR = TN[TN.junction_name == JV].groupby("h").veh.mean()


@pytest.mark.parametrize("q,name", [
    ("Which junction is the busiest by total vehicles?", TOTALS.idxmax()),
    ("Cili kryqëzim është më i ngarkuar sipas numrit total të automjeteve?", TOTALS.idxmax()),
    ("Koja raskrsnica je najprometnija po ukupnom broju vozila?", TOTALS.idxmax()),
    ("Која раскрсница је најпрометнија по укупном броју возила?", TOTALS.idxmax()),
    ("Which junction is the quietest by total vehicles?", TOTALS.idxmin()),
])
def test_busiest_and_quietest_junction_by_total_vehicles(q, name):
    res = ask(q)
    assert res and name in res["answer"] and has_number(res["answer"], int(TOTALS[name]))


@pytest.mark.parametrize("q,hour,val", [
    (f"Which hour has the slowest traffic at the junction {JV}?", SPEED_BY_HOUR.idxmin(), SPEED_BY_HOUR.min()),
    (f"At which hour is the speed lowest at the junction {JV}?", SPEED_BY_HOUR.idxmin(), SPEED_BY_HOUR.min()),
    (f"Cila orë ka trafikun më të ngadaltë te kryqëzimi {JV}?", SPEED_BY_HOUR.idxmin(), SPEED_BY_HOUR.min()),
    (f"Koji sat ima najsporiji saobraćaj na raskrsnici {JV}?", SPEED_BY_HOUR.idxmin(), SPEED_BY_HOUR.min()),
    (f"Који сат има најспорији саобраћај на раскрсници {JV}?", SPEED_BY_HOUR.idxmin(), SPEED_BY_HOUR.min()),
    (f"Which hour has the fastest traffic at the junction {JV}?", SPEED_BY_HOUR.idxmax(), SPEED_BY_HOUR.max()),
    (f"Which hour has the most vehicles at the junction {JV}?", VEH_BY_HOUR.idxmax(), VEH_BY_HOUR.max()),
    (f"Cila është ora me më shumë automjete te kryqëzimi {JV}?", VEH_BY_HOUR.idxmax(), VEH_BY_HOUR.max()),
    (f"Koji čas ima najviše vozila na raskrsnici {JV}?", VEH_BY_HOUR.idxmax(), VEH_BY_HOUR.max()),
    (f"What is the quietest hour at the junction {JV}?", VEH_BY_HOUR.idxmin(), VEH_BY_HOUR.min()),
])
def test_hour_with_the_slowest_fastest_busiest_or_quietest_traffic_at_a_junction(q, hour, val):
    res = ask(q)
    assert res and res["route"] == "planner:traffic_extreme", res
    assert hour_in(res["answer"], int(hour)) and has_number(res["answer"], val)


# ---------------------------------------------------------------- gap 2: percent scale
@pytest.mark.parametrize("q,line", [
    ("What is the average on-time percentage of line 5?", 5),
    ("On average, what percent of trips on line 3 ran on time?", 3),
    ("Sa është mesatarisht përqindja në kohë e linjës 2?", 2),
    ("Prosečan procenat vožnji na vreme linije 7?", 7),
    ("Просечан проценат вожњи на време на линији 3?", 3),
])
def test_mean_percent_of_a_line_is_shown_as_a_percent_not_a_fraction(q, line):
    m = LINE_MEANS[line]
    res = ask(q)
    assert res and pct(m) in res["answer"], res
    assert f"{m:.2f}" not in res["answer"].replace(pct(m), "")


def test_a_share_question_shows_the_fraction_and_its_percent():
    m = LINE_MEANS[5]
    ans = ask("What is the average on-time share of line 5?")["answer"]
    assert f"{m:.3f}" in ans and pct(m) in ans


@pytest.mark.parametrize("q,line,low", [
    ("What was the worst week of line 4 for on-time share?", 4, True),
    ("Which week was the best for line 6 in on-time percentage?", 6, False),
    ("Cila ishte java më e keqe e linjës 2 sa i përket përqindjes në kohë?", 2, True),
    ("Koja je bila najlošija nedelja linije 7 po udelu vožnji na vreme?", 7, True),
    ("Која је била најлошија недеља линије 5 по тачности?", 5, True),
])
def test_worst_or_best_week_of_a_line(q, line, low):
    s = PN[PN.line == line].set_index("week_start").on
    wk = s.idxmin() if low else s.idxmax()
    res = ask(q)
    assert res and res["route"] == "planner:punctuality_week_extreme", res
    assert wk in res["answer"] and has_number(res["answer"], round(s[wk] * 100, 1), 0.06)


def test_best_week_across_all_lines_and_per_line_table():
    by_week = PN.groupby("week_start").on.mean()
    assert by_week.idxmin() in ask("Which week had the lowest on-time percentage across all lines?")["answer"]
    ans = ask("Average on-time percent per line")["answer"]
    assert all(f"{n}: {pct(LINE_MEANS[n])}" in ans for n in LINE_MEANS.index)


# ---------------------------------------------------------------- gap 3: aggregation word forms
J_SPEED = TN[TN.junction_name == JV].speed.mean()
J_VEH = TN[TN.junction_name == JV].veh.mean()


@pytest.mark.parametrize("q", [
    f"What is the averaged speed at the junction {JV}?",
    f"On average, what is the speed at the junction {JV}?",
    f"Sa është mesatarisht shpejtësia te kryqëzimi {JV}?",
    f"Kolika je prosečna brzina na raskrsnici {JV}?",
    f"Koja je brzina u proseku na raskrsnici {JV}?",
    f"Колика је просечна брзина на раскрсници {JV}?",
    f"Колико је просечно брзина на раскрсници {JV}?",
])
def test_aggregation_word_forms_all_mean_the_average(q):
    res = ask(q)
    assert res and res["route"] == "planner:traffic_speed_mean", res
    assert has_number(res["answer"], J_SPEED)


def test_average_vehicles_and_total_word_forms():
    assert has_number(ask(f"What is the average hourly vehicle count at the junction {JV}?")["answer"], J_VEH)
    assert has_number(ask(f"Sa automjete mesatarisht kalojnë në orë te kryqëzimi {JV}?")["answer"], J_VEH)
    tot = int(TN[TN.junction_name == JV].veh.sum())
    for q in (f"What is the combined vehicle count at the junction {JV}?",
              f"Sa automjete gjithsej ka te kryqëzimi {JV}?", f"Ukupan broj vozila na raskrsnici {JV}?"):
        assert has_number(ask(q)["answer"], tot), q


# ---------------------------------------------------------------- gap 4: complaints
COMP_N = COMP.assign(cat=COMP.category)


@pytest.mark.parametrize("q,codes", [
    ("How many complaints were written in Albanian?", ["sq"]),
    ("How many complaints are in English?", ["en"]),
    ("How many complaints are in Serbian?", ["sr-Latn", "sr-Cyrl"]),
    ("How many complaints are in Serbian Cyrillic?", ["sr-Cyrl"]),
    ("Sa ankesa janë shkruar në serbisht?", ["sr-Latn", "sr-Cyrl"]),
    ("Sa ankesa janë shkruar në anglisht?", ["en"]),
    ("Koliko pritužbi je napisano na albanskom jeziku?", ["sq"]),
    ("Koliko pritužbi je napisano na engleskom?", ["en"]),
    ("Колико притужби је написано на албанском?", ["sq"]),
    ("Колико притужби је на српском ћирилицом?", ["sr-Cyrl"]),
])
def test_complaints_filtered_by_a_language_name_in_any_language(q, codes):
    res = ask(q)
    assert res and res["route"] == "planner:complaints_count", res
    assert has_number(res["answer"], int(COMP.language.isin(codes).sum()))


@pytest.mark.parametrize("q,cat", [
    ("How many complaints about the condition of stops?", "stop_condition"),
    ("How many complaints are about stop condition?", "stop_condition"),
    ("Sa ankesa ka për gjendjen e stacioneve?", "stop_condition"),
    ("Koliko pritužbi se odnosi na stanje stanica?", "stop_condition"),
    ("Колико притужби се односи на стање станица?", "stop_condition"),
    ("How many complaints about dirty buses?", "cleanliness"),
    ("Sa ankesa ka për pastërtinë?", "cleanliness"),
    ("How many complaints say the buses are overcrowded?", "overcrowding"),
    ("Koliko pritužbi se odnosi na prepunjenost?", "overcrowding"),
    ("How many complaints are about rude drivers?", "driver_behaviour"),
    ("Sa ankesa ka për sjelljen e shoferëve?", "driver_behaviour"),
    ("How many complaints are about late buses?", "delay"),
    ("Koliko pritužbi se odnosi na kašnjenje?", "delay"),
    ("How many complaints mention safety?", "safety"),
    ("How many complaints are about long waiting times?", "frequency"),
])
def test_complaint_category_synonyms_map_to_the_category_values(q, cat):
    res = ask(q)
    assert res and res["route"] == "planner:complaints_count", res
    assert has_number(res["answer"], int((COMP.category == cat).sum()))
    assert cat in res["answer"]


def test_complaint_filters_combine_language_category_and_line():
    n = ((COMP.line_id == "L5") & (COMP.language == "sq")).sum()
    assert has_number(ask("How many complaints about line 5 are written in Albanian?")["answer"], int(n))
    n2 = ((COMP.category == "overcrowding") & (COMP.language == "en")).sum()
    assert has_number(ask("How many English complaints are about overcrowding?")["answer"], int(n2))


@pytest.mark.parametrize("q,num,den", [
    ("What percentage of complaints are about safety?", (COMP.category == "safety").sum(), len(COMP)),
    ("What percent of complaints were written in Albanian?", (COMP.language == "sq").sum(), len(COMP)),
    ("What share of complaints on line 5 are about delay?",
     ((COMP.line_id == "L5") & (COMP.category == "delay")).sum(), (COMP.line_id == "L5").sum()),
    ("Sa për qind e ankesave janë për vonesat?", (COMP.category == "delay").sum(), len(COMP)),
    ("Sa përqind e ankesave janë shkruar në shqip?", (COMP.language == "sq").sum(), len(COMP)),
    ("Koliki procenat pritužbi se odnosi na prepunjenost?", (COMP.category == "overcrowding").sum(), len(COMP)),
    ("Који проценат притужби је на енглеском?", (COMP.language == "en").sum(), len(COMP)),
    ("What share of complaints mention a stop?", (COMP.stop_id != "").sum(), len(COMP)),
])
def test_share_of_complaints_with_a_property(q, num, den):
    res = ask(q)
    assert res and res["route"] == "planner:complaints_share", res
    assert has_number(res["answer"], 100 * num / den, 0.06) and f"{num} " in res["answer"]


@pytest.mark.parametrize("q,line", [
    ("Which complaint categories were recorded for line 5?", "L5"),
    ("What kinds of complaints does line 3 have?", "L3"),
    ("Cilat kategori ankesash janë regjistruar për linjën 7?", "L7"),
    ("Koje kategorije pritužbi postoje za liniju 2?", "L2"),
    ("Које категорије притужби су забележене за линију 6?", "L6"),
])
def test_distinct_complaint_categories_of_a_line(q, line):
    have = set(COMP[COMP.line_id == line].category)
    res = ask(q)
    assert res and res["route"] == "planner:complaints_distinct_category", res
    assert {c for c in COMP.category.unique() if c in res["answer"]} == have


def test_count_of_distinct_categories_and_a_topic_the_texts_do_not_mention():
    n = COMP[COMP.line_id == "L2"].category.nunique()
    assert has_number(ask("How many different complaint categories does line 2 have?")["answer"], n)
    for q in ("How many complaints about ticket prices?", "Sa ankesa ka për çmimet e biletave?",
              "Koliko pritužbi je zbog cene karata?", "How many complaints were filed in German?",
              "How many complaints were resolved?"):
        assert abstained(ask(q)), q


# ---------------------------------------------------------------- gap 5: traffic hour ranges
JT = TN[TN.junction_name == JV]


@pytest.mark.parametrize("q,lo,hi", [
    (f"How many vehicles passed the junction {JV} between 8 and 9?", 8, 9),
    (f"How many vehicles passed the junction {JV} from 07:00 to 09:00?", 7, 9),
    (f"Sa automjete kanë kaluar te kryqëzimi {JV} nga ora 8 deri 9?", 8, 9),
    (f"Koliko vozila je prošlo kroz raskrsnicu {JV} između 8 i 9?", 8, 9),
    (f"Колико возила је прошло кроз раскрсницу {JV} између 8 и 9?", 8, 9),
    (f"How many vehicles were counted at the junction {JV} between 06:00 and 08:00?", 6, 8),
])
def test_hour_ranges_are_inclusive_and_not_just_the_last_number(q, lo, hi):
    want = int(JT[(JT.h >= lo) & (JT.h <= hi)].veh.sum())
    res = ask(q)
    assert res and has_number(res["answer"], want), res
    assert not has_number(res["answer"], int(JT[JT.h == hi].veh.sum())) or lo == hi


def test_hour_range_with_a_date_and_with_a_speed_measure():
    d = JT[(JT.date == "2026-11-20") & (JT.h >= 7) & (JT.h <= 9)]
    assert has_number(ask(f"How many vehicles passed {JV} between 07:00 and 09:00 on 2026-11-20?")["answer"],
                      int(d.veh.sum()))
    sp = JT[(JT.h >= 8) & (JT.h <= 9)].speed.mean()
    for q in (f"What is the average speed at the junction {JV} between 8 and 9?",
              f"Kolika je prosečna brzina na raskrsnici {JV} između 8 i 9?",
              f"Колика је просечна брзина на раскрсници {JV} између 8 и 9?"):
        assert has_number(ask(q)["answer"], sp), q


def test_group_by_junction_or_hour_inside_an_hour_range():
    rng = TN[(TN.h >= 8) & (TN.h <= 9)]
    best = rng.groupby("junction_name").veh.sum().idxmax()
    for q in ("Which junction had the most vehicles between 8 and 9?",
              "Cili kryqëzim ka më shumë automjete nga ora 8 deri 9?",
              "Koja raskrsnica ima najviše vozila između 8 i 9?"):
        assert best in ask(q)["answer"], q
    inner = JT[(JT.h >= 7) & (JT.h <= 9)].groupby("h").speed.mean()
    res = ask(f"Which hour between 7 and 9 has the slowest traffic at the junction {JV}?")
    assert hour_in(res["answer"], int(inner.idxmin())) and has_number(res["answer"], inner.min())


# ---------------------------------------------------------------- gap 6: zones, direction and negation
ZD = {z["zone_id"]: z for z in zone_distances(DATA)}


def zone_names_in(text: str) -> set[str]:
    return {z["name"] for z in ZD.values() if z["name"] in text}


@pytest.mark.parametrize("q,metres,far", [
    ("Which new zones are more than 500 m away from the nearest stop?", 500, True),
    ("Which zones are farther than 500 m from a stop?", 500, True),
    ("Cilat zona janë më larg se 500 m nga stacioni më i afërt?", 500, True),
    ("Koje zone su udaljene više od 500 m od najbliže stanice?", 500, True),
    ("Које зоне су удаљене више од 500 м од најближе станице?", 500, True),
    ("Which zones have no stop within 300 m?", 300, True),
    ("Which zones are within 300 m of a stop?", 300, False),
    ("Which zones are closer than 200 m to a stop?", 200, False),
    ("Cilat zona kanë stacion brenda 300 m?", 300, False),
    ("Koje zone imaju stanicu bliže od 300 m?", 300, False),
])
def test_zone_distance_direction_and_negation(q, metres, far):
    want = {z["name"] for z in ZD.values() if (z["nearest_m"] > metres) == far}
    res = ask(q)
    assert res and zone_names_in(res["answer"]) == want, res


@pytest.mark.parametrize("q,metres,far", [
    ("How many zones are farther than 500 m from a stop?", 500, True),
    ("How many zones have a stop within 400 m?", 400, False),
    ("Sa zona janë më larg se 500 m nga një stacion?", 500, True),
    ("Koliko zona ima stanicu u krugu od 300 m?", 300, False),
])
def test_count_of_zones_by_distance(q, metres, far):
    n = sum(1 for z in ZD.values() if (z["nearest_m"] > metres) == far)
    assert has_number(ask(q)["answer"], n), q


@pytest.mark.parametrize("q,metres", [
    ("What is the total population of the zones that are more than 400 m from any stop?", 400),
    ("How many people live in zones with no stop within 400 m?", 400),
    ("Sa banorë jetojnë në zonat pa stacion brenda 400 m?", 400),
    ("Koliko stanovnika ima u zonama bez stanice u krugu od 400 m?", 400),
    ("Колико становника живи у зонама без станице у кругу од 400 м?", 400),
])
def test_sum_of_population_over_the_selected_zones(q, metres):
    tot = sum(z["population"] for z in ZD.values() if z["nearest_m"] > metres)
    assert has_number(ask(q)["answer"], tot), q


def test_total_and_average_population_of_all_new_zones():
    tot = sum(z["population"] for z in ZD.values())
    for q in ("How many people live in the new zones?", "Total population of all new zones?",
              "Sa është popullsia totale e të gjitha zonave të reja?", "Koliko stanovnika ima u novim zonama ukupno?",
              "Колико становника живи у новим зонама?"):
        assert has_number(ask(q)["answer"], tot), q
    assert has_number(ask("What is the average population of the new zones?")["answer"], tot / len(ZD))
    assert has_number(ask("How many new zones are there?")["answer"], len(ZD))
    big = [z for z in ZD.values() if z["population"] > 3000]
    res = ask("How many zones have a population above 3000?")
    assert has_number(res["answer"], len(big)) and zone_names_in(res["answer"]) == {z["name"] for z in big}


# ---------------------------------------------------------------- gap 7: departures in a time window
FIRST = TIMES[TIMES.stop_sequence == "1"].merge(TRIPS, on="trip_id")


def departures(line: str | None, lo: str, hi: str, direction: str | None = None) -> int:
    f = FIRST if line is None else FIRST[FIRST.route_id == f"L{line}"]
    if direction is not None:
        f = f[f.direction_id == direction]
    return int(((f.departure_time >= lo) & (f.departure_time <= hi)).sum())


@pytest.mark.parametrize("q,line,lo,hi", [
    ("How many departures does line 5 have between 06:30 and 09:00?", "5", "06:30:00", "09:00:00"),
    ("How many buses of line 2 depart from 07:00 to 09:00?", "2", "07:00:00", "09:00:00"),
    ("How many trips does line 4 run between 6 and 8?", "4", "06:00:00", "08:00:00"),
    ("Sa nisje ka linja 5 midis 06:30 dhe 09:00?", "5", "06:30:00", "09:00:00"),
    ("Sa nisje ka linja 3 nga ora 7 deri 9?", "3", "07:00:00", "09:00:00"),
    ("Koliko polazaka ima linija 1 između 06:30 i 09:00?", "1", "06:30:00", "09:00:00"),
    ("Колико полазака има линија 7 од 07:00 до 09:00?", "7", "07:00:00", "09:00:00"),
])
def test_departures_of_a_line_in_a_time_window(q, line, lo, hi):
    res = ask(q)
    assert res and res["route"] == "planner:departures_in_window", res
    assert has_number(res["answer"], departures(line, lo, hi))
    assert all(e["source_id"] == "stop_times.txt" for e in res["evidence"])


def test_departures_in_a_window_by_direction_all_lines_and_busiest_line():
    assert has_number(ask("How many departures does line 3 have between 07:00 and 08:00 in direction 0?")["answer"],
                      departures("3", "07:00:00", "08:00:00", "0"))
    assert has_number(ask("How many departures are there in total between 06:30 and 09:00?")["answer"],
                      departures(None, "06:30:00", "09:00:00"))
    by_line = FIRST[(FIRST.departure_time >= "06:30:00") & (FIRST.departure_time <= "09:00:00")].route_id.value_counts()
    assert line_name(int(by_line.index[0][1:])) in ask("Which line has the most departures between 06:30 and 09:00?")["answer"]


# ---------------------------------------------------------------- gap 8: trap safety
@pytest.mark.parametrize("q", [
    # fleet size
    "How many buses are in the fleet?", "How many vehicles does the company own?", "How many buses does line 5 have?",
    "How many vehicles does line 5 operate?", "Sa autobusë ka flota e transportit publik?",
    "Koliko autobusa ima vozni park?", "Колико аутобуса има возни парк?",
    # vehicle age
    "What is the average age of the vehicles?", "How old is the oldest bus on line 3?",
    "Sa është mosha mesatare e autobusëve?", "Koliko su stari autobusi na liniji 3?",
    "Која линија има најстарије аутобусе?",
    # fuel, capacity, accidents, amenities, line length
    "How much fuel do the buses use on line 2?", "Sa naftë konsumojnë autobusët?", "Koliko goriva troše autobusi?",
    "What is the capacity of the buses on line 5?", "How many seats are there on line 5?",
    "How many accidents happened at the junction Rrethi i Veternikut?", "What is the CO2 emission at Rrethi i Veternikut?",
    "How many electric buses are there?", "What is the length of line 5 in kilometers?",
    # prices and tickets
    "What is the ticket price for line 4?", "Sa kushton bileta për linjën 4?", "Koliko košta karta?",
    "Kolika je cena karte na liniji 4?",
    # driver and staff numbers
    "How many drivers work on line 5?", "Sa shoferë punojnë në linjën 5?", "Koliko vozača radi na liniji 5?",
    "Колико возача ради на линији 5?",
    # traffic counts cannot be split by vehicle type or tied to a line
    "How many pedestrians crossed at the junction Rrethi i Veternikut?",
    "How many buses passed the junction Rrethi i Veternikut?", "What is the average speed of the buses?",
    "What is the average speed of buses on line 5?", "What is the average vehicle count per bus line?",
    # punctuality has no stop, hour or direction level
    "What is the on-time share at the stop Gërmia in the week starting 2026-10-12?",
    "What is the on-time share of line 3 during the morning peak in the week starting 2026-10-12?",
    # zones and complaints
    "What is the income of residents in zone Z1?", "How many complaints came with a refund?",
])
def test_quantities_the_data_does_not_hold_are_abstained_not_answered_from_a_nearby_column(q):
    res = ask(q)
    assert abstained(res), res
    assert res["route"].startswith("planner:abstain") and not numbers(res["answer"])


def test_the_word_vehicle_still_answers_real_traffic_questions():
    d = JT[JT.date == "2026-11-20"]
    assert has_number(ask(f"How many vehicles passed the junction {JV} on 2026-11-20?")["answer"], int(d.veh.sum()))
    assert has_number(ask(f"What is the highest hourly vehicle count at the junction {JV}?")["answer"], int(JT.veh.max()))
    assert ask("How many vehicles were in the fleet at the junction?") is not None and \
        abstained(ask("How many vehicles were in the fleet at the junction?"))


def test_one_sided_time_windows_and_serbian_delay_verbs():
    n = departures("1", "06:30:01", "23:59:59")
    assert has_number(ask("How many departures does line 1 have after 06:30?")["answer"], n)
    assert has_number(ask("How many departures does line 1 have before 07:00?")["answer"], departures("1", "00:00:00", "06:59:59"))
    late = JT[JT.h >= 17].veh.sum()
    assert has_number(ask(f"How many vehicles were counted at {JV} after 17:00?")["answer"], int(late))
    assert line_name(DELAY_MEANS.idxmax()) in ask("Koja linija najviše kasni u proseku?")["answer"]
    assert line_name(LINE_MEANS.idxmax()) in ask("Koja linija je najpunktualnija u proseku?")["answer"]


def test_stop_names_that_contain_a_topic_word_are_not_mistaken_for_an_absent_quantity():
    sid = STOPS[STOPS.stop_name == "Hajvalia Shkolla"].stop_id.iloc[0]
    res = ask("How many complaints were recorded for the stop Hajvalia Shkolla?")
    assert res and res["route"] == "planner:complaints_count" and has_number(res["answer"], int((COMP.stop_id == sid).sum()))


def test_albanian_decimal_word_is_not_the_month_december():
    q = "Sa ishte vonesa mesatare në minuta e linjës 4 në javën që fillon më 2026-09-21? (rrumbullakosur në një shifër dhjetore)"
    res = ask(q)
    assert res and res["route"] != "planner:abstain_punctuality_granularity", res
    assert has_number(res["answer"], float(punct("4", "2026-09-21").mean_delay_min))
