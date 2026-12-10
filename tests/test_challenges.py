import csv

import pytest
from gymnasium.envs.toy_text.blackjack import is_bust, sum_hand

from blackjack.challenges import CHALLENGES
from blackjack.envs import ENVS
from blackjack.evaluate import evaluate_basic, evaluate_model
from blackjack.train import train


def rollout(env, hands=2000, seed=0):
    """Joga `hands` mãos pedindo carta abaixo de 15.

    Devolve tudo o que o ambiente mostrou (observações e recompensas) e, por mão,
    o par (recompensa final, game_reward).
    """
    history, finals = [], []
    obs, _ = env.reset(seed=seed)
    for _ in range(hands):
        history.append(obs.tobytes())
        terminated = False
        while not terminated:
            action = int(sum_hand(env.unwrapped.player) < 15)
            obs, reward, terminated, _, info = env.step(action)
            history.append((obs.tobytes(), reward))
        finals.append((reward, info.get("game_reward")))
        obs, _ = env.reset()
    return history, finals


@pytest.mark.parametrize("name", CHALLENGES)
def test_p_zero_matches_original(name):
    original, _ = rollout(ENVS["original"]())
    challenge, finals = rollout(CHALLENGES[name](0.0))
    assert challenge == original
    assert all(reward == game_reward for reward, game_reward in finals)


def dealer_bust_rate(p, hands=20_000):
    env = CHALLENGES["cheating_dealer"](p)
    env.reset(seed=0)
    busts = 0
    for _ in range(hands):
        env.step(0)
        busts += is_bust(env.unwrapped.dealer)
        env.reset()
    return busts / hands


def test_cheating_dealer_busts_less():
    # Original: o dealer estoura em ~28% das mãos. Erro padrão em 20 mil mãos: ~0,3 ponto.
    assert dealer_bust_rate(1.0) < dealer_bust_rate(0.0) - 0.05


def test_push_never_happens_with_p_one():
    env = CHALLENGES["push_loses"](1.0)
    env.reset(seed=0)
    for _ in range(5000):
        game_reward = env.step(0)[4]["game_reward"]
        assert game_reward != 0
        env.reset()


def test_stacked_deck_has_fewer_tens():
    env = CHALLENGES["stacked_deck"](1.0).unwrapped
    env.reset(seed=0)
    tens = sum(env._draw() == 10 for _ in range(20_000)) / 20_000
    assert tens == pytest.approx(2 / 11, abs=0.01)  # 4/13 no original


def test_invalid_p_is_rejected():
    with pytest.raises(ValueError):
        CHALLENGES["push_loses"](1.5)


def test_basic_with_p_zero_matches_no_challenge(tmp_path):
    plain = evaluate_basic("original", episodes=2000, results_dir=tmp_path)
    for name in CHALLENGES:
        assert evaluate_basic("original", episodes=2000, results_dir=tmp_path, challenge=name, p=0.0) == plain
    assert (tmp_path / "eval" / "original_basic_cheating_dealer_p0.csv").exists()


def test_evaluate_model_on_challenge(tmp_path):
    train(env_name="original", algo_name="ppo", seed=0, timesteps=1000, results_dir=tmp_path)

    evaluate_model("original", "ppo", seed=0, episodes=500, results_dir=tmp_path)
    evaluate_model("original", "ppo", seed=0, episodes=500, results_dir=tmp_path,
                   challenge="cheating_dealer", p=0.25)

    path = tmp_path / "eval" / "original_ppo_s0_cheating_dealer_p0.25.csv"
    with path.open(encoding="utf-8") as file:
        row, = csv.DictReader(file)
    assert row["challenge"] == "cheating_dealer"
    assert float(row["p"]) == 0.25

    # A avaliação sem desafio continua no próprio ficheiro, com as colunas vazias.
    with (tmp_path / "eval" / "original_ppo_s0.csv").open(encoding="utf-8") as file:
        row, = csv.DictReader(file)
    assert row["challenge"] == "" and row["p"] == ""


def test_challenge_rejects_other_observations(tmp_path):
    train(env_name="double_down", algo_name="ppo", seed=0, timesteps=1000, results_dir=tmp_path)
    with pytest.raises(ValueError):
        evaluate_model("double_down", "ppo", seed=0, episodes=100, results_dir=tmp_path,
                       challenge="push_loses", p=0.5)
