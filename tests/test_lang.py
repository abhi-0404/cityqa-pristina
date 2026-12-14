from cityqa.lang import gloss, language
from cityqa.pipeline import AGG_RULES, Chunk, measure_words, trim_evidence, unit_mismatch


def _first_agg(text: str) -> str | None:
    hits = [(m.start(), name) for name, rx in AGG_RULES for m in [rx.search(text)] if m]
    return min(hits)[1] if hits else None


def test_language_tags():
    assert language("Sa ankesa janë regjistruar për linjën 5?") == "sq"
    assert language("Koliko pritužbi ima kategoriju delay?") == "sr-Latn"
    assert language("Колико притужби има категорију delay?") == "sr-Cyrl"
    assert language("How many complaints were filed for line 5?") == "en"
    assert language("How many trees in Çair combined?") == "en"
    assert language("Скільки шкіл у місті?") == "uk"


def test_english_text_is_untouched_and_ukrainian_keeps_its_content_words():
    for q in ("Which line has the lowest share of trips on time, and in which week?",
              "How many trees in Çair combined?",
              "What is the length of Nëna Terezë Boulevard in metres?"):
        assert gloss(q) == q
    assert gloss("Скільки будівель на вулиці Бар?") == "how many будівель на вулиці Бар?"


def test_count_questions():
    assert _first_agg(gloss("Sa ankesa janë regjistruar gjithsej për linjën 5?")) == "count"
    assert _first_agg(gloss("Колико притужби има категорију delay?")) == "count"
    assert _first_agg(gloss("Koliko je pritužbi napisano na jeziku en?")) == "count"


def test_how_much_is_not_a_count():
    for q in ("Koliko je bilo prosečno kašnjenje u minutima na liniji 1?",
              "Sa ishte vonesa mesatare në minuta e linjës 4?",
              "Kolika je prosečna brzina na raskrsnici?",
              "Koliki je prosečan broj putnika?",
              "Колики је просечан број путника?"):
        assert _first_agg(gloss(q)) == "mean", gloss(q)
    assert _first_agg(gloss("Koliko košta mesečna karta?")) is None
    assert _first_agg(gloss("Sa kushton bileta mujore?")) is None


def test_percentage_and_extremes():
    assert gloss("Sa për qind e udhëtimeve ishin në kohë?").startswith("what percentage")
    assert _first_agg(gloss("Cila stacion ka numrin më të madh të ankesave?")) == "max"
    assert _first_agg(gloss("Која станица има највише притужби?")) == "max"
    assert _first_agg(gloss("Која општина има најголем број на дрвја?")) == "max"
    assert _first_agg(gloss("Cila linjë kishte përqindjen më të vogël të udhëtimeve në kohë?")) == "min"


def test_content_words_are_kept():
    assert "nëntor" in gloss("Sa ankesa u regjistruan në nëntor 2023?")
    assert "Nëna Terezë" in gloss("Sa ankesa ka për rrugën Nëna Terezë?")
    assert "preko puta" in gloss("Koliko stanica ima preko puta bolnice?")
    assert "ispod mosta" in gloss("Koliko stanica ima ispod mosta?")
    assert "telefona" in gloss("Navedi broj telefona dispečera.") and "number of" not in gloss("Navedi broj telefona.")
    assert "liniji broj 7" in gloss("Koliko autobusa vozi na liniji broj 7?")
    assert gloss("Cilat linja kanë interval mbi 15 minuta?").count("more than 15") == 1
    assert "flota? which" in gloss("Sa autobusë ka flota? Cilat linja ...")


def test_relative_pronoun_mid_sentence_is_kept():
    assert "koja počinje" in gloss("Koliko vožnji je bilo u nedelji koja počinje 2026-11-23?")


def test_counted_phrase_ends_at_local_verbs():
    assert measure_words(gloss("Sa autobusë ka linja 7?")) == ["autobusë"]
    assert measure_words(gloss("Koliko autobusa ima linija 7?")) == ["autobusa"]


def test_unit_mismatch_catches_neighbour_figure():
    q = "What was the annual heating cost in euros of School No. 5 in 2023?"
    assert unit_mismatch(q, "The annual heating cost of School No. 5 in 2023 was 189 kWh per m2.")
    for ok in ("EUR 41,200", "41,200 euros", "€2,400,000", "EUR2.4m", "41 200 євро"):
        assert not unit_mismatch(q, ok), ok
    assert not unit_mismatch("How long is the route in km?", "12.4km")
    assert not unit_mismatch("How long is the route in metres?", "2.5 km")
    assert not unit_mismatch("What is the area in m2?", "1,200 sq m")
    assert not unit_mismatch("How many trees in all?", "3,690")
    assert not unit_mismatch("What share of the budget in EUR went to roads?", "35%")
    assert not unit_mismatch("How many buses were bought in 2023 in Mitrovica?", "12 buses")
    assert not unit_mismatch(q, "The provided sources do not state it.")


def test_trim_evidence_prefers_the_passage_with_the_key_number():
    a = Chunk("S1", "p. 1", "In 2023 the school board met four times about budgets.")
    b = Chunk("S1", "p. 2", "The 2023 renovation plan covers windows and roofs.")
    c = Chunk("S1", "p. 3", "School No. 5 used 189 kWh per m2 in 2023 for heating.")
    kept = trim_evidence([a, b, c], "In 2023 School No. 5 used 189 kWh per m2")
    assert kept[0] is c and len(kept) == 2


def test_ukupno_adverb_stays_a_count():
    assert _first_agg(gloss("Колико је укупно притужби евидентирано за линију 8?")) == "count"
    assert _first_agg(gloss("Koliko je ukupno pritužbi za liniju 8?")) == "count"
    assert _first_agg(gloss("Kolika je ukupna dužina linije 8?")) == "sum"
