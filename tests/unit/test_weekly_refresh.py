"""Tests for the free weekly refresh: index-close parser and day walk."""

from datetime import date

from scripts.weekly_refresh import parse_index_closes, weekdays_after

# Shape of NSE's ind_close_all_DDMMYYYY.csv (values from the 22-07-2026 file).
_CSV = b"""\
Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,Points Change,Change(%),Volume,Turnover (Rs. Cr.),P/E,P/B,Div Yield
Nifty 50,22-07-2026,24150.45,24166.3,23961.4,23996.25,-191.45,-.79,304745142,25211.83,20.48,2.99,1.2
Nifty Next 50,22-07-2026,72860.1,72862.75,72196.7,72296.65,-480.45,-.66,212597740,10420.07,18.75,3.41,1.24
Nifty 500,22-07-2026,22611.3,22611.3,22440.5,22470.9,-151.55,-.67,1503283172,61543.24,21.9,3.26,1.14
India VIX,22-07-2026,12.6,13.425,11.725,13.29,0.69,5.5,-,-,-,-,-
"""


class TestParseIndexCloses:
    def test_maps_nse_index_names_to_db_symbols(self):
        rows = parse_index_closes(_CSV)

        assert rows["NIFTY"] == (24150.45, 24166.3, 23961.4, 23996.25, 304745142)

    def test_vix_has_no_volume_and_is_stored_as_zero(self):
        rows = parse_index_closes(_CSV)

        assert rows["INDIA VIX"] == (12.6, 13.425, 11.725, 13.29, 0)

    def test_other_indices_are_ignored(self):
        # "Nifty 500" / "Nifty Next 50" must not leak in as NIFTY.
        assert set(parse_index_closes(_CSV)) == {"NIFTY", "INDIA VIX"}

    def test_file_without_tracked_indices_gives_nothing(self):
        header_only = _CSV.splitlines(keepends=True)[0]

        assert parse_index_closes(header_only) == {}


class TestWeekdaysAfter:
    def test_walks_from_day_after_last_to_today_skipping_weekends(self):
        # Thu 1-Oct stored; Sat 3 / Sun 4 skipped; today (Tue 6-Oct) included.
        assert weekdays_after(date(2026, 10, 1), date(2026, 10, 6)) == [
            date(2026, 10, 2),
            date(2026, 10, 5),
            date(2026, 10, 6),
        ]

    def test_nothing_to_do_when_already_current(self):
        assert weekdays_after(date(2026, 10, 9), date(2026, 10, 9)) == []
