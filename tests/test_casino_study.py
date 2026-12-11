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


def test_disguise_decoy_lowers_suspicion():
    # sem isca, apostar 8 só no +5 e 0 no resto é pego; com muita isca, a correlação cai
    plain = casino_study.disguise_summary((8, 5, 0, 0.0), sessions=30, seed=0)
    decoyed = casino_study.disguise_summary((8, 5, 0, 0.5), sessions=30, seed=0)
    assert plain["caught_rate"] > decoyed["caught_rate"]
    assert decoyed["mean_hands_played"] > plain["mean_hands_played"]


def test_disguise_writes_sorted_table(tmp_path):
    casino_study.main(["--results-dir", str(tmp_path), "disguise", "--sessions", "3", "--jobs", "2",
                       "--thresholds", "0.3", "1.0"])
    table = pd.read_csv(tmp_path / "casino" / "disguise.csv")
    assert len(table) == 2 * len(casino_study.DISGUISE_GRID)
    for threshold, rows in table.groupby("threshold"):
        assert rows["mean_profit"].is_monotonic_decreasing
    # correlação nunca passa de 1: com threshold 1 ninguém é expulso
    assert (table[table.threshold == 1.0]["caught_rate"] == 0).all()
