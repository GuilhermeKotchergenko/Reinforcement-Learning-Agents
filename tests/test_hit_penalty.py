import pytest

from blackjack.envs import ENVS
from blackjack.evaluate import enumerate_observations, play_episodes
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


def test_wrapper_inside_flatten_keeps_original_space():
    # A tabela de política enumera env.env.observation_space: precisa ser o Tuple original.
    states, observations = enumerate_observations(make_hit_penalty_env())
    assert len(states) == 704
    assert observations.shape == (704, 45)


def test_evaluation_measures_game_reward_not_penalty():
    # Pedir carta sempre: a recompensa de treino seria -1 menos 0,1 por carta,
    # mas a avaliação mede o resultado real, -1 em toda mão.
    returns = play_episodes(make_hit_penalty_env(), lambda obs: HIT, episodes=200, seed=10000)
    assert set(returns) == {-1.0}
