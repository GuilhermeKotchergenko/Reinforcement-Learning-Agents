import sys

import pytest

from blackjack import evaluate
from blackjack.basic_strategy import basic_strategy_action
from blackjack.evaluate import evaluate_basic
from blackjack.optimal_policy import solve


def test_original_policy_is_the_basic_strategy():
    policy, _ = solve()
    assert len(policy) == 2 * 280  # 280 estados alcançáveis × can_double
    for (player_sum, dealer_card, ace, _), action in policy.items():
        assert action == basic_strategy_action(player_sum, dealer_card, ace)


@pytest.mark.parametrize(
    "kwargs, value",
    [
        ({}, -0.0431),
        ({"dealer_hits_soft_17": True}, -0.0453),
        ({"allow_double": True}, -0.0306),
        ({"natural": True}, -0.0257),
        ({"allow_double": True, "natural": True}, -0.0132),
    ],
)
def test_game_values_match_the_audit(kwargs, value):
    assert solve(**kwargs)[1] == pytest.approx(value, abs=0.001)


def test_original_value_is_slightly_negative_and_matches_simulation(tmp_path):
    value = solve()[1]
    assert -0.10 < value < 0.0
    metrics = evaluate_basic("original", episodes=200_000, results_dir=tmp_path, policy_name="optimal")
    assert metrics["mean_return"] == pytest.approx(value, abs=0.01)


def test_double_down_improves_and_doubles_eleven():
    policy, value = solve(allow_double=True)
    assert value > solve()[1]
    assert policy[(11, 6, 0, 1)] == 2
    assert policy[(11, 6, 0, 0)] == 1


def test_hit_penalty_only_makes_the_policy_stand_earlier():
    original, penalized = solve()[0], solve(hit_penalty=-0.1)[0]
    changed = [state for state in original if state[3] == 0 and original[state] != penalized[state]]
    assert len(changed) == 18
    assert all(original[state] == 1 and penalized[state] == 0 for state in changed)


def test_hit_penalty_real_return_matches_audit(tmp_path):
    # retorno real (sem a penalidade) da política com penalidade: -0,0523 na auditoria
    metrics = evaluate_basic("hit_penalty", episodes=200_000, results_dir=tmp_path, policy_name="optimal")
    assert metrics["mean_return"] == pytest.approx(-0.0523, abs=0.01)


def test_optimal_cli_runs_on_double_down(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--env", "double_down", "--policy", "optimal", "--episodes", "2000"])
    evaluate.main()
    assert (tmp_path / "results" / "eval" / "double_down_optimal.csv").exists()


def test_optimal_is_refused_on_finite_deck(tmp_path):
    with pytest.raises(ValueError):
        evaluate_basic("finite_deck", episodes=10, results_dir=tmp_path, policy_name="optimal")
