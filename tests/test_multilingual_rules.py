"""Rule layer in Albanian, Ukrainian, Macedonian and Serbian: the table route fires, the aggregation is the
right one, measure nouns link to columns across languages, traps abstain, percent scale, PDF tables.

The questions are written for this file in each language (not taken from any fixture)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from cityqa.lang import gloss, language, measure_terms
from cityqa.llm import LLM, MockBackend
from cityqa.pipeline import (CALC_WORDS, TEXT_CALC, Answerer, Question, agg_from_question, count_measure_gap,
                             ground_filters, measure_column, measure_mismatch, measure_words, op_from_question,
                             prune_filters, rank_group, ratio_column, unit_interval)
from cityqa.retrieval import Store
from cityqa.types import Chunk


def _agg(q: str) -> str | None:
    return agg_from_question(gloss(q))


# ---------------------------------------------------------------- 1. route words and aggregations per language

@pytest.mark.parametrize("q,agg", [
    # total / sum
    ("Sa pasagjerë janë regjistruar gjithsej në linjën 9?", "count"),
    ("Cili është totali i shpenzimeve për rrugët në vitin 2022?", "sum"),
    ("Яка сумарна довжина велосипедних доріжок у місті?", "sum"),
    ("Яка загальна вартість утеплення шкіл?", "sum"),
    ("Колку изнесува вкупниот трошок за автобуските линии?", "sum"),
    ("Kolika je ukupna potrošnja toplote u školama?", "sum"),
    ("Колика је укупна површина паркова?", "sum"),
    # mean
    ("Sa është kohëzgjatja mesatare e udhëtimit në linjën 3?", "mean"),
    ("Яка середня висота будівель у районі?", "mean"),
    ("Која е просечната должина на линиите?", "mean"),
    ("Kolika je prosečna starost vozila?", "mean"),
    ("Колика је просечна брзина на раскрсници?", "mean"),
    # count
    ("Скільки зупинок має маршрут 12?", "count"),
    ("Колку станици има на линијата 5?", "count"),
    ("Koliko autobusa ima u floti?", "count"),
    ("Колико школа има у општини?", "count"),
    ("Яка кількість шкіл у районі?", "count"),
    ("Sa ndërtesa ka në lagjen Dardania?", "count"),
    # max / min and superlatives
    ("Cila rrugë është më e gjata në qytet?", "max"),
    ("Cili objekt ka konsumin më të ulët të energjisë?", "min"),
    ("Яка лінія має найбільше рейсів?", "max"),
    ("Яка школа має найменше споживання тепла?", "min"),
    ("Која линија има најмногу патници?", "max"),
    ("Која општина има најмала површина?", "min"),
    ("Koja ulica je najduža?", "max"),
    ("Која зграда има највећу висину?", "max"),
    ("Која зграда има најмању висину?", "min"),
    # English forms
    ("What was the delay on line 7 on average?", "mean"),
    ("How much did the fleet cover, averaged over 2022?", "mean"),
    ("Which stop had the worst delay in March?", "max"),
])
def test_aggregation_in_every_language(q, agg):
    assert _agg(q) == agg, gloss(q)


@pytest.mark.parametrize("q", [
    "Sa pasagjerë janë regjistruar gjithsej në linjën 9?",
    "Яка середня висота будівель у районі?",
    "Скільки зупинок має маршрут 12?",
    "Која е просечната должина на линиите?",
    "Колку дрвја има во паркот?",
    "Koliko autobusa ima u floti?",
    "Која станица има најмногу пријави?",
    "Яка школа має найменше споживання тепла?",
    "Cila linjë kishte vonesën më të keqe?",
])
def test_calc_words_fire_on_glossed_questions(q):
    assert CALC_WORDS.search(gloss(q)), gloss(q)


@pytest.mark.parametrize("q", ["What was the average, on average?", "The averaged value", "worst case"])
def test_english_calc_words(q):
    assert CALC_WORDS.search(q)


def test_total_number_of_is_a_count_not_a_sum():
    assert agg_from_question("What is the total number of complaints?") == "count"
    assert _agg("Яка загальна кількість автобусів на лінії 5?") == "count"
    assert _agg("Cili është numri total i ankesave?") == "count"
    assert agg_from_question("What is the total cost of all repairs?") == "sum"


@pytest.mark.parametrize("q,op", [
    ("Cili ishte ndryshimi në përqindje i konsumit të energjisë mes 2021 dhe 2023?", "pct_change"),
    ("Me sa përqind u rrit numri i pasagjerëve nga 2020 në 2022?", "pct_change"),
    ("На скільки відсотків зросло споживання електроенергії між 2021 і 2023 роками?", "pct_change"),
    ("Яка зміна у відсотках кількості шкіл між 2019 і 2023?", "pct_change"),
    ("Која е промена во проценти на потрошувачката меѓу 2021 и 2023?", "pct_change"),
    ("Za koliko procenata je porasla potrošnja između 2020. i 2023.?", "pct_change"),
    ("Који је проценат смањења емисија између 2019. и 2023.?", "pct_change"),
    ("Cila është diferenca midis ngarkesës së linjës 2 dhe linjës 5?", "difference"),
    ("Яка різниця між площею школи і площею гімназії?", "difference"),
    ("Која е разликата меѓу бројот на ученици во 2020 и 2022?", "difference"),
    ("Яка частка шкіл серед усіх будівель?", "share"),
    ("Sa për qind e ndërtesave janë shkolla?", "share"),
    ("Кој процент од возилата се електрични?", "share"),
])
def test_percent_change_difference_and_share_in_every_language(q, op):
    g = gloss(q)
    assert op_from_question(g) == op, g
    assert TEXT_CALC.search(g), g


def test_content_words_survive_ukrainian_gloss():
    g = gloss("Скільки будівель на вулиці Бар?")
    assert g.startswith("how many") and "будівель на вулиці Бар" in g
    assert gloss("How many trees in Çair combined?") == "How many trees in Çair combined?"
    assert language(g) == "en"   # glossed text is not glossed again


def test_gloss_is_idempotent():
    for q in ("Яка загальна опалювана площа всіх шкіл?", "Колку дрвја вкупно има?", "Cili numërues ka mesataren më të lartë?"):
        assert gloss(gloss(q)) == gloss(q)


# ---------------------------------------------------------------- 2. group, then argmax / argmin

@pytest.mark.parametrize("q,expected", [
    ("Which district has the highest average number of trees per park?", ("max", "mean")),
    ("Which counter had the lowest total of bicycles?", ("min", "sum")),
    ("In which month was the median delay the largest?", ("max", "median")),
    ("Cili numërues ka mesataren ditore më të lartë të biçikletave?", ("max", "mean")),
    ("Яка лінія має найбільшу середню затримку?", ("max", "mean")),
    ("Која општина има најмалку дрвја вкупно?", ("min", "sum")),
    ("Koja linija ima najveće prosečno kašnjenje?", ("max", "mean")),
])
def test_rank_group_detects_group_then_pick(q, expected):
    assert rank_group(q) == expected


@pytest.mark.parametrize("q", [
    "Which bus drove the most kilometres in 2023, and how many?",
    "What is the average number of trees per park?",
    "What is the highest average speed recorded?",
    "Which line has the shortest headway?",
])
def test_rank_group_leaves_other_questions_alone(q):
    assert rank_group(q) is None


def _mock(spec: dict) -> LLM:
    return LLM(MockBackend(lambda m, s: json.dumps(spec)))


def test_group_then_argmax_end_to_end(tmp_path):
    f = tmp_path / "SRC_t__counts.csv"
    pd.DataFrame({"Counter": ["A"] * 3 + ["B"] * 3 + ["C"] * 3,
                  "Bikes": [10, 20, 30, 100, 200, 300, 5, 5, 5]}).to_csv(f, index=False)
    chunks = [Chunk("SRC_t", "row 2", "Counter: A | Bikes: 10", kind="table_row")]
    spec = {"relevant": True, "filters": [], "group_by": ["Counter"], "agg": {"func": "mean", "column": "Bikes"}}
    for text in ("Which counter has the highest average number of bikes?",
                 "Cili numërues ka mesataren e biçikletave më të lartë?"):
        a = Answerer(Store(chunks), _mock(spec), {"SRC_t": [f]}).answer(Question("Q", text, ["SRC_t"]))
        assert a.route == "table" and a.text.startswith("B: 200"), (a.route, a.text)
    spec["agg"]["func"] = "mean"
    low = Answerer(Store(chunks), _mock(spec), {"SRC_t": [f]}).answer(
        Question("Q", "Which counter has the lowest average number of bikes?", ["SRC_t"]))
    assert low.text.startswith("C: 5"), low.text


# ---------------------------------------------------------------- 3. measure nouns across languages

def test_measure_terms_cover_the_listed_measures():
    cases = {"area": ["площа", "sipërfaqja", "površina", "површина"], "length": ["довжина", "gjatësia", "dužina"],
             "population": ["населення", "popullsia", "stanovnika"], "tree": ["дрвја", "дерев", "pemët", "drveća"],
             "trip": ["поїздок", "udhëtimet", "putovanja"], "passenger": ["пасажирів", "udhëtarë", "patnika"],
             "vehicle": ["vozila", "возила", "mjete"], "cost": ["вартість", "kostoja", "трошоци"],
             "consumption": ["споживання", "konsumi", "потрошувачка"], "energy": ["енергія", "energjia"],
             "heat": ["тепла", "ngrohja", "топлина"], "electricity": ["електроенергія", "струја", "elektriciteti"],
             "emission": ["викидів", "emetimet", "емисии"], "height": ["висота", "lartësia", "висина"],
             "year": ["рік", "vitin", "godina"]}
    for canon, words in cases.items():
        for w in words:
            assert canon in measure_terms(w), (canon, w)
    assert measure_terms("centar") == [] and measure_terms("parking") == []


def test_measure_column_links_across_languages():
    trees = pd.DataFrame({"name": ["a", "b"], "trees": [10, 20], "area_m2": [5.0, 6.0]})
    assert measure_column(trees, measure_words(gloss("Колку дрвја вкупно има во паркот?"))) == "trees"
    assert measure_column(trees, measure_words(gloss("Скільки дерев є в парку?"))) == "trees"
    assert measure_column(trees, measure_words(gloss("Sa pemë ka në park?"))) == "trees"
    ua = pd.DataFrame({"Назва": ["x"], "Площа (м²)": [10.0], "Кількість дерев": [4]})
    assert measure_column(ua, measure_words("How many trees are there?")) == "Кількість дерев"
    area = pd.DataFrame({"Name": ["x"], "Area (m2)": [10.0]})
    assert measure_column(area, measure_words("How many square metres in total?"), quantity_ok=True) is None
    assert measure_column(area, ["площа"], quantity_ok=True) == "Area (m2)"
    assert measure_column(area, ["площа"]) is None   # a quantity of the thing, not a count of it


def test_candidate_ranking_reads_foreign_measure_words(tmp_path):
    import pandas as pd
    a, b = tmp_path / "SRC_t__a.csv", tmp_path / "SRC_t__b.csv"
    pd.DataFrame({"Bus": ["x"], "Trips": [3]}).to_csv(a, index=False)
    pd.DataFrame({"Name": ["x"], "Trees": [3]}).to_csv(b, index=False)
    ans = Answerer(Store([Chunk("SRC_t", "r", "x")]), _mock({}), {"SRC_t": [a, b]})
    first = ans._table_candidates(Question("Q", gloss("Колку дрвја има вкупно?"), ["SRC_t"]))[0]
    assert first[1].name == "SRC_t__b.csv"


def test_category_word_in_another_language_adds_the_filter():
    df = pd.DataFrame({"Тип": ["Школа", "Дитячий садок", "Лікарня"], "Площа": [100.0, 50.0, 400.0]})
    out = prune_filters(df, {"filters": [], "agg": {"func": "sum", "column": "Площа"}},
                        "Яка загальна площа всіх шкіл?", False)
    assert out["filters"] == [{"column": "Тип", "op": "==", "value": "Школа"}]
    gc = pd.DataFrame({"type": ["park", "park", "alley"], "trees": [1, 2, 3]})
    out = prune_filters(gc, {"filters": [], "agg": {"func": "sum", "column": "trees"}},
                        "Колку дрвја вкупно има во сите паркови?", False)
    assert out["filters"] == [{"column": "type", "op": "==", "value": "park"}]
    # a value written as a Cyrillic plural is repaired to the cell
    out = prune_filters(gc, {"filters": [{"column": "type", "op": "==", "value": "паркови"}],
                             "agg": {"func": "sum", "column": "trees"}}, "Колку дрвја има во паркови?", False)
    assert out["filters"] == [{"column": "type", "op": "==", "value": "park"}]


def test_named_multiword_value_becomes_the_filter():
    df = pd.DataFrame({"Counter": ["Ura e Tabakëve", "Parku i Madh", "Ura e Tabakëve", "Parku i Madh"],
                       "Bikes": [1, 2, 3, 4]})
    out = prune_filters(df, {"filters": [], "agg": {"func": "sum", "column": "Bikes"}},
                        "How many bikes were counted in total at Ura e Tabakëve?", False)
    assert out["filters"] == [{"column": "Counter", "op": "==", "value": "Ura e Tabakëve"}]
    both = prune_filters(df, {"filters": []}, "Compare Ura e Tabakëve and Parku i Madh in total bikes", False)
    assert both["filters"] == []   # two values of one column: the model's spec stands


def test_ground_filters_drops_invented_lists_and_dates():
    spec = {"agg": {"func": "max", "column": "Daily trips"}, "filters": [
        {"column": "Line", "op": "in", "value": ["2", "5", "8", "10", "12"]}]}
    assert ground_filters(spec, "Which of the five bus lines makes the most trips per day?")[0]["filters"] == []
    spec = {"agg": {"func": "sum", "column": "Bikes"}, "filters": [
        {"column": "Date", "op": "in", "value": "2023-05-01"}, {"column": "Date", "op": "in", "value": "2023-05-02"}]}
    assert ground_filters(spec, "How many bikes in total over the 14 days?")[0]["filters"] == []
    keep = {"agg": {"func": "count"}, "filters": [{"column": "Line", "op": "in", "value": ["2", "5"]}]}
    assert ground_filters(keep, "How many buses run on lines 2 and 5?")[0]["filters"]


# ---------------------------------------------------------------- 4. traps

def test_count_of_a_quantity_the_table_lacks_abstains(tmp_path):
    reg = pd.DataFrame({"Name": ["a", "b"], "Type": ["School", "Hospital"], "Heat use (kWh)": [10.0, 20.0],
                        "Area (m2)": [1.0, 2.0]})
    assert count_measure_gap("How many tonnes of CO2 did the hospital emit in 2023?", reg) == "tonnes"
    assert count_measure_gap("How many kilowatt hours of heat did the hospital use?", reg) is None   # kWh column
    assert count_measure_gap("How many schools are in the register?", reg) is None
    assert count_measure_gap("How many square metres of roof does the school have?", reg) is None   # area column
    assert count_measure_gap(gloss("Колку тони CO2 емитува болницата?"), reg) == "тони"
    # a table in another language is judged only when its numeric headers are all recognised
    ua = pd.DataFrame({"Назва": ["a"], "Площа (м²)": [10.0], "Теплоспоживання 2023 (кВт·год/м²)": [100.0]})
    assert count_measure_gap("How many tonnes of CO2 did the hospital emit through heating?", ua) == "tonnes"
    odd = pd.DataFrame({"Назва": ["a"], "Незнайомий показник": [10.0]})
    assert count_measure_gap("How many tonnes of CO2 did the hospital emit?", odd) is None

    f = tmp_path / "SRC_t__reg.csv"
    ua.to_csv(f, index=False)
    spec = {"relevant": True, "filters": [], "agg": {"func": "count", "column": "Назва"}}
    chunks = [Chunk("SRC_t", "row 2", "Назва: a", kind="table_row")]
    a = Answerer(Store(chunks), _mock(spec), {"SRC_t": [f]}).answer(
        Question("Q", "How many tonnes of CO2 did the Lviv hospital emit through heating in 2023?", ["SRC_t"]))
    assert not a.text.startswith("1 ") and "count of" not in a.text, a.text


def test_measure_mismatch_knows_foreign_measure_nouns():
    geo = pd.DataFrame({"name": ["p"], "trees": [5], "area_m2": [10.0]})
    assert measure_mismatch(gloss("Која е просечната висина на дрвјата во паркот?"), geo, "trees", True) == "висина"
    assert measure_mismatch(gloss("Која е просечната површина на паркот?"), geo, "area_m2", True) is None
    assert measure_mismatch(gloss("Яка середня висота дерев у парку?"), geo, "trees", True) == "висота"
    # an unknown foreign word is never judged
    assert measure_mismatch(gloss("Која е просечната дебелина на ѕидовите?"), geo, "trees", True) is None
    # English question over a table in another language
    ua = pd.DataFrame({"Назва": ["a"], "Площа (м²)": [10.0], "Висота (м)": [3.0]})
    assert measure_mismatch("What is the average height of the buildings?", ua, "Висота (м)") is None
    assert measure_mismatch("What is the average age of the buildings?", ua, "Площа (м²)") == "age"   # no such column
    # either noun of 'energy consumption' may name the column
    assert measure_mismatch("What is the total energy consumption of schools?",
                            pd.DataFrame({"Consumption": [1]}), "Consumption") is None


# ---------------------------------------------------------------- 5. percent scale

def test_unit_interval_and_ratio_column():
    d = pd.DataFrame({"Line": ["1", "2", "3", "4"], "Share on time": [0.91, 0.85, 0.78, 0.95], "Trips": [10, 20, 30, 40]})
    assert unit_interval(d["Share on time"]) and not unit_interval(d["Trips"])
    assert ratio_column(d, "What percentage of trips ran on time on line 2?") == "Share on time"
    assert ratio_column(d, "How many trips ran on time on line 2?") is None   # not a percent question
    assert ratio_column(pd.DataFrame({"Share": [10, 20, 30]}), "What percent is the share?") is None   # 0-100 scale


def test_zero_one_column_is_answered_as_a_percent(tmp_path):
    f = tmp_path / "SRC_t__punctuality.csv"
    pd.DataFrame({"Line": ["1", "2", "3", "4"], "Share on time": [0.91, 0.85, 0.78, 0.95]}).to_csv(f, index=False)
    chunks = [Chunk("SRC_t", "row 2", "Line: 1 | Share on time: 0.91", kind="table_row")]
    spec = {"relevant": True, "filters": [{"column": "Line", "op": "==", "value": "2"}],
            "agg": {"func": "mean", "column": "Share on time"}}
    a = Answerer(Store(chunks), _mock(spec), {"SRC_t": [f]}).answer(
        Question("Q", "What percentage of trips ran on time on line 2?", ["SRC_t"]))
    assert a.route == "table" and a.text.startswith("85%"), (a.route, a.text)
    b = Answerer(Store(chunks), _mock(spec), {"SRC_t": [f]}).answer(
        Question("Q", "Яка середня частка рейсів вчасно в відсотках на лінії 2?", ["SRC_t"]))
    assert b.text.startswith("85%"), b.text
    # without the percent wording the stored value is returned as it is
    c = Answerer(Store(chunks), _mock(spec), {"SRC_t": [f]}).answer(
        Question("Q", "What is the average share on time of line 2?", ["SRC_t"]))
    assert c.text.startswith("0.85"), c.text


# ---------------------------------------------------------------- 6. PDF tables

def test_pdf_table_chunks_are_table_sources():
    rows = "Line | Route length (km) | Stops | Daily trips\n2 | 11.2 | 21 | 96\n5 | 8.7 | 16 | 142\n11 | 6.3 | 12 | 188"
    chunks = [Chunk("SRC_p", "p. 2", "Table 1 gives route length and daily trips for each line.", file="SRC_p__brief.pdf"),
              Chunk("SRC_p", "p. 2, table 1", rows, kind="table", file="SRC_p__brief.pdf")]
    spec = {"relevant": True, "filters": [], "agg": {"func": "max", "column": "Daily trips"}}
    ans = Answerer(Store(chunks), _mock(spec), {})
    q = Question("Q", "Which of the lines makes the most trips per day, and how many?", ["SRC_p"])
    assert ans.route(q) == "table"
    a = ans.answer(q)
    assert a.route == "table" and a.text.startswith("Line 11: 188"), (a.route, a.text)
    assert a.evidence[0].source_id == "SRC_p" and "p. 2, table 1" in a.evidence[0].locator
    assert any(e.locator.startswith("p. 2, table 1, row 3") for e in a.evidence)
    # a PDF table that shares no word with the question leaves the text route alone
    other = Question("Q", "How many museums are there in the city centre?", ["SRC_p"])
    assert ans._table_candidates(other) == []


def test_ragged_or_one_row_pdf_tables_are_ignored():
    from cityqa.pipeline import _frame_from_rendered
    assert _frame_from_rendered("a | b", "p. 1, table 1") is None
    assert _frame_from_rendered("only one column\nx\ny", "p. 1, table 1") is None
    df = _frame_from_rendered("Name | Value\nx | 1\ny | 2", "p. 3, table 2")
    assert list(df["__locator__"]) == ["p. 3, table 2, row 1", "p. 3, table 2, row 2"]
