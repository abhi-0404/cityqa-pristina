import math

import pytest

from cityqa.numbers import (cagr, convert, fmt_number, fmt_with_exact, parse_number,
                            pct_change, share)


@pytest.mark.parametrize("text,expected", [
    ("1,234.5", 1234.5),
    ("1.234,5", 1234.5),
    ("1 234,5", 1234.5),
    ("1\u00a0234,5", 1234.5),
    ("1\u202f234,5", 1234.5),
    ("1\u2009234.5", 1234.5),
    ("1,234", 1234.0),
    ("1,5", 1.5),
    ("0,123", 0.123),
    ("1,234,567", 1234567.0),
    ("1.234.567", 1234567.0),
    ("1.234", 1.234),
    ("12%", 12.0),
    ("-3.2", -3.2),
    ("\u22123.2", -3.2),
    ("(3.2)", -3.2),
    ("1.5k", 1500.0),
    ("2 mln", 2e6),
    ("2.5 million", 2.5e6),
    ("3 bn", 3e9),
    ("2.5M", 2.5e6),
    ("EUR 1,200", 1200.0),
    ("\u20ac1.200,50", 1200.5),
    ("\u20b4 5 000", 5000.0),
    ("UAH 12 500,75", 12500.75),
    ("1 500 MKD", 1500.0),
    ("2000 \u0434\u0435\u043d", 2000.0),
    ("$ -5", -5.0),
    ("-\u20ac5", -5.0),
    ("120m2", 120.0),
    ("35 kWh/m\u00b2", 35.0),
    ("120 m", 120.0),
    (".5", 0.5),
    ("1,234.", 1234.0),
    ("1.2e3", 1200.0),
    (42, 42.0),
])
def test_parse_number(text, expected):
    assert parse_number(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "abc", None, "n/a", "-", float("nan")])
def test_parse_number_none(text):
    assert parse_number(text) is None


def test_km_is_not_thousand():
    assert parse_number("5 km") == 5.0
    assert parse_number("5 kWh") == 5.0


def test_dot_thousands_flag():
    assert parse_number("1.234", dot_thousands=True) == 1234.0
    assert parse_number("1,250") == 1250.0                         # English thousands in text
    assert parse_number("1,250", dot_thousands=True) == 1250.0     # text is never read as 1.25
    assert parse_number("1,234,567", dot_thousands=True) == 1234567.0


def test_convert_area_length():
    assert convert(1, "ha", "m2") == pytest.approx(10000)
    assert convert(2.5, "km\u00b2", "ha") == pytest.approx(250)
    assert convert(1000, "sq ft", "m\u00b2") == pytest.approx(92.90304)
    assert convert(1, "mi", "km") == pytest.approx(1.609344)
    assert convert(100, "FT", "m") == pytest.approx(30.48)


def test_convert_energy_power_mass():
    assert convert(1, "MWh", "kWh") == pytest.approx(1000)
    assert convert(1, "GWh", "MWh") == pytest.approx(1000)
    assert convert(1, "toe", "kWh") == pytest.approx(11630, rel=1e-3)
    assert convert(3.6, "GJ", "MWh") == pytest.approx(1.0)
    assert convert(3600, "MJ", "kWh") == pytest.approx(1000)
    assert convert(1500, "W", "kW") == pytest.approx(1.5)
    assert convert(2, "tonnes", "kg") == pytest.approx(2000)
    assert convert(1500, "kgCO2", "tCO2") == pytest.approx(1.5)
    assert convert(1, "t CO2", "kg CO2") == pytest.approx(1000)


def test_convert_misc():
    assert convert(2, "m3", "l") == pytest.approx(2000)
    assert convert(90, "min", "h") == pytest.approx(1.5)
    assert convert(2, "year", "day") == pytest.approx(730.5)
    assert convert(12, "%", "fraction") == pytest.approx(0.12)
    assert convert(0.5, "fraction", "percent") == pytest.approx(50)


def test_convert_rates():
    # 35 kWh/m2 -> MWh/ha : 35 kWh per m2 = 350 MWh per ha
    assert convert(35, "kWh/m2", "MWh/ha") == pytest.approx(350)


def test_convert_errors():
    with pytest.raises(ValueError):
        convert(1, "m2", "kWh")
    with pytest.raises(ValueError):
        convert(1, "kg", "tCO2")
    with pytest.raises(ValueError):
        convert(1, "furlong", "m")
    with pytest.raises(ValueError):
        convert(1, "kWh/m2", "kWh")


def test_fmt_number():
    assert fmt_number(1234567) == "1,234,567"
    assert fmt_number(1234.0) == "1,234"
    assert fmt_number(1234.5678) == "1,234.57"
    assert fmt_number(12.5) == "12.5"
    assert fmt_number(0.01234) == "0.012"
    assert fmt_number(1234.5678, 1, "m\u00b2") == "1,234.6 m\u00b2"
    assert fmt_number(5, 2) == "5.00"
    assert fmt_number(12.34, 0) == "12"
    assert fmt_number(12.3, 1, "%") == "12.3%"
    assert fmt_number(-0.001, 1) == "0.0"
    assert fmt_number(-1234.5) == "-1,234.5"


def test_fmt_with_exact():
    assert fmt_with_exact(1234.567, 1, "m\u00b2") == "1,234.6 m\u00b2 (exact 1,234.567)"
    assert fmt_with_exact(1234.5, 1, "m") == "1,234.5 m"
    assert fmt_with_exact(10.0, 2) == "10.00"
    assert fmt_with_exact(1234.5678) == "1,234.57 (exact 1,234.5678)"


def test_percent_helpers():
    assert pct_change(100, 125) == pytest.approx(25)
    assert pct_change(200, 150) == pytest.approx(-25)
    assert pct_change(-100, -50) == pytest.approx(50)
    assert share(25, 200) == pytest.approx(12.5)
    assert cagr(100, 121, 2) == pytest.approx(10)
    with pytest.raises(ValueError):
        pct_change(0, 5)
    with pytest.raises(ValueError):
        share(1, 0)
    with pytest.raises(ValueError):
        cagr(0, 5, 2)
    with pytest.raises(ValueError):
        cagr(5, 5, 0)
    assert not math.isnan(cagr(1, 0, 3))
