import math

import pandas as pd
import pytest

from blackjack import analysis
from blackjack.analysis import (
    always_stands,
    compare,
    count_differences,
    count_hits,
    curve_speed,
    double_fraction,
    env_reachable_states,
    exact_value,
    majority_policy,
    max_win_rate,
    mean_ci,
    optimal_table,
    solve_stacked_deck,
    t_quantile,
    verdict,
)
from blackjack.optimal_policy import OPTIMAL, solve
from blackjack.run_all import FinalRun


@pytest.mark.parametrize("df, expected", [(4, 2.7764), (8, 2.3060), (30, 2.0423)])
def test_t_quantile_matches_published_tables(df, expected):
    assert t_quantile(df) == pytest.approx(expected, abs=1e-4)


def test_mean_ci():
    mean, low, high = mean_ci([1, 2, 3, 4, 5])
    assert mean == 3
    assert high - mean == pytest.approx(2.7764 * math.sqrt(2.5 / 5), abs=1e-3)
    assert mean - low == pytest.approx(high - mean)


def test_compare_ci_excludes_zero_exactly_when_significant():
    far = compare([1.0, 1.1, 0.9, 1.0, 1.05], [2.0, 2.1, 1.9, 2.0, 2.05])
    near = compare([1.0, 1.1, 0.9, 1.0, 1.05], [1.02, 1.1, 0.9, 1.0, 1.05])
    assert far["diff"] == pytest.approx(1.0) and far["p"] < 0.05 and far["low"] > 0
    assert near["p"] > 0.05 and near["low"] < 0 < near["high"]


def test_verdicts():
    up, down = compare([0, 0.1, 0.2], [5, 5.1, 5.2]), compare([5, 5.1, 5.2], [0, 0.1, 0.2])
    noise = compare([0, 1, 2], [0.1, 1.1, 2.1])
    assert [verdict(r, "higher") for r in (up, down, noise)] == ["confirmada", "refutada", "dentro do ruído"]
    assert verdict(down, "lower") == "confirmada"
    assert verdict(up, "same") == "refutada"
    assert verdict(noise, "same").startswith("dentro do ruído")


def test_reachable_states_by_env():
    assert len(list(env_reachable_states("original"))) == 280
    assert len(list(env_reachable_states("card_counting"))) == 280 * 11
    states = set(env_reachable_states("double_down"))
    assert len(states) == 270 + 250  # primeira decisão + decisões seguintes
    assert (21, 5, 0, 1) not in states and (4, 5, 0, 0) not in states and (12, 5, 1, 0) not in states


def test_policy_metrics_on_the_optimal_policy():
    for env in analysis.FINAL_ENVS:
        table = optimal_table(env)
        assert count_differences(table, table) == 0
        assert not always_stands(table, env)
    # A previsão da programação dinâmica para a Tarefa A: 18 estados passam de pedir carta para parar.
    assert count_hits(optimal_table("original"), "original") - count_hits(optimal_table("hit_penalty"), "hit_penalty") == 18
    # Tarefa B: a política ótima é a mesma.
    assert optimal_table("original") == optimal_table("dealer_h17")
    assert double_fraction(optimal_table("double_down")) == 1.0


def test_majority_policy():
    votes = [{(1,): 2, (2,): 1}, {(1,): 2, (2,): 0}, {(1,): 0, (2,): 1}]
    assert majority_policy(votes) == {(1,): 2, (2,): 1}
    assert majority_policy([{(1,): 1}, {(1,): 0}]) == {(1,): 0}


def test_stacked_deck_solution_leaves_the_original_untouched():
    before = solve()
    policy_0, value_0 = solve_stacked_deck(0)
    policy, value = solve_stacked_deck(0.5)
    assert value_0 == pytest.approx(before[1]) and policy_0 == optimal_table("original")
    assert value < value_0  # menos cartas 10 favorecem o dealer
    assert sum(policy.values()) >= sum(policy_0.values())  # e compensa pedir mais
    assert solve() == before


@pytest.mark.parametrize("env", sorted(OPTIMAL))
def test_exact_value_of_the_optimal_policy_matches_the_solver(env):
    result = exact_value(optimal_table(env), env)
    penalty = OPTIMAL[env].get("hit_penalty", 0.0)
    assert result["game"] + penalty * result["hits"] == pytest.approx(solve(**OPTIMAL[env])[1], abs=1e-12)


def test_exact_value_of_always_standing():
    result = exact_value({state: 0 for state in env_reachable_states("original")}, "original")
    assert result["hits"] == 0
    assert result["game"] == pytest.approx(-0.1827, abs=0.002)  # retorno medido de "parar sempre" (hiperparametros.md)


def test_max_win_rate_is_below_the_tutorial_claim():
    # A política ótima ganha ~43,3%; procurar só vitórias rende pouco mais, e nunca os 49% do tutorial.
    assert max_win_rate() == pytest.approx(0.4351, abs=1e-4)


def test_curve_speed_requires_staying_close():
    curve = pd.DataFrame({
        "timesteps": [10000, 20000, 30000, 40000],
        "mean_return": [-0.05, -0.09, -0.06, -0.05],
        "reference": [-0.045] * 4,
    })
    assert curve_speed(curve, 0.02) == 30000  # o primeiro ponto está perto, mas a curva volta a sair
    assert curve_speed(curve, 0.01) == 40000
    assert curve_speed(curve, 0.001) is None


def test_doubling_after_the_first_decision_counts_as_a_hit(tmp_path):
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies" / "double_down_ppo_s0.csv").write_text(
        "player_sum,dealer_card,usable_ace,can_double,action\n11,5,0,0,2\n11,5,0,1,2\n12,5,0,0,0\n", encoding="utf-8"
    )
    policy = analysis.load_policy(tmp_path, FinalRun("double_down", "ppo", 0))
    assert policy == {(11, 5, 0, 0): 1, (11, 5, 0, 1): 2, (12, 5, 0, 0): 0}


def test_tuning_files_never_enter_the_comparison(tmp_path):
    # Só há ficheiros do ajuste: falta o treino final, e a leitura tem de falhar em vez de os usar.
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "original_ppo_s0_tune-default.csv").write_text("env,mean_return\noriginal,-0.05\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        analysis.load_evaluations(tmp_path, ["original"], 1)
