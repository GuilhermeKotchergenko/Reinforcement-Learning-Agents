import pytest

from blackjack.envs import ENVS
from blackjack.hit_penalty import make_hit_penalty_env

HIT, STAND = 1, 0


def test_registered_in_envs():
    assert ENVS["hit_penalty"] is make_hit_penalty_env


def test_hit_without_bust_gets_penalty():
    env = make_hit_penalty_env()
    found = False
    for seed in range(200):
        env.reset(seed=seed)
        _, reward, terminated, _, _ = env.step(HIT)
        if not terminated:
            assert reward == pytest.approx(-0.1)
            found = True
            break
    assert found


def test_final_step_reports_game_reward():
    env = make_hit_penalty_env()
    env.reset(seed=0)
    rng = env.action_space
    rng.seed(0)
    for _ in range(300):
        done = False
        while not done:
            action = rng.sample()
            _, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        game_reward = info["game_reward"]
        assert game_reward in (-1, 0, 1)
        if action == HIT:
            assert game_reward == -1  # só estourando o episódio acaba num hit
            assert reward == pytest.approx(game_reward - 0.1)
        else:
            assert reward == game_reward
        env.reset()


def test_zero_penalty_matches_original():
    original = ENVS["original"]()
    shaped = make_hit_penalty_env(penalty=0)
    obs_a, _ = original.reset(seed=3)
    obs_b, _ = shaped.reset(seed=3)
    assert (obs_a == obs_b).all()
    original.action_space.seed(1)
    for _ in range(300):
        action = original.action_space.sample()
        a = original.step(action)
        b = shaped.step(action)
        assert (a[0] == b[0]).all()
        assert a[1:4] == b[1:4]
        if a[2] or a[3]:
            obs_a, _ = original.reset()
            obs_b, _ = shaped.reset()
            assert (obs_a == obs_b).all()
