import pandas as pd

from blackjack import casino_study


def test_edge_writes_one_row_per_true_count(tmp_path):
    casino_study.main(["--results-dir", str(tmp_path), "edge", "--hands", "20000"])
    table = pd.read_csv(tmp_path / "casino" / "edge_by_count.csv")
    assert len(table) == 11 and list(table["true_count"]) == list(range(-5, 6))
    assert table["hands"].sum() == 20000 and (table["hands"] > 0).all()


def test_calibrate_writes_the_three_configurations(tmp_path):
    casino_study.main(["--results-dir", str(tmp_path), "calibrate", "--sessions", "20"])
    table = pd.read_csv(tmp_path / "casino" / "calibration.csv")
    assert list(table["policy"]) == ["flat_bettor", "naive_counter", "naive_counter"]
    assert list(table["rate"]) == [0.2, 0.0, 0.2]
    assert table["caught_rate"][0] == 0 and table["caught_rate"][1] == 0
    assert table["mean_hands_played"][2] < 300
