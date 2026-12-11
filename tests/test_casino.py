import pytest

from blackjack.casino import BETS, CasinoEnv, flat_bettor, naive_counter, run_session
from blackjack.envs import ENVS

PHASE = 5


def test_casino_envs_are_registered():
    assert {"casino", "casino_hidden"} <= ENVS.keys()
    assert ENVS["casino_hidden"]().observation_space.shape[0] == ENVS["casino"]().observation_space.shape[0] - 5


def test_phase_alternates_between_bet_and_play():
    env = CasinoEnv(rate=0)
    obs, _ = env.reset(seed=0)
    for _ in range(50):
        assert obs[PHASE] == 0 and obs[:4] == (0, 0, 0, 0)
        obs, reward, *_ = env.step(BETS.index(1))
        assert obs[PHASE] == 1 and obs[3] == 1 and reward == 0
        done_hand = False
        while not done_hand:
            obs, _, _, _, info = env.step(1)  # pede carta até estourar
            done_hand = "game_reward" in info
            assert obs[PHASE] == (0 if done_hand else 1)


def test_zero_bet_skips_the_hand_but_the_shoe_moves():
    env = CasinoEnv()
    env.reset(seed=0)
    cards = len(env.shoe.cards)
    obs, reward, _, _, info = env.step(BETS.index(0))
    assert reward == 0 and info["game_reward"] == 0 and obs[PHASE] == 0
    assert len(env.shoe.cards) <= cards - 4 and env.hands_played == 1


def test_double_ends_the_hand_with_doubled_bet():
    env = CasinoEnv(rate=0)
    results = set()
    for seed in range(300):
        env.reset(seed=seed)
        env.step(BETS.index(4))
        if env.player == [1, 10] or env.player == [10, 1]:
            continue  # dobrar com natural é permitido, mas aqui só interessa o ×2
        _, reward, _, _, info = env.step(2)
        assert info["game_reward"] == reward
        results.add(reward)
    assert results == {-8, 0, 8}


def test_late_double_counts_as_hit():
    env = CasinoEnv(rate=0)
    env.reset(seed=1)
    env.step(BETS.index(1))
    env.player, env.dealer = [2, 3], [10, 7]
    env.step(1)
    obs, _, _, _, info = env.step(2)  # já não é a primeira decisão
    assert len(env.player) == 4 and ("game_reward" not in info or abs(info["game_reward"]) == 1)


def test_winning_natural_pays_three_to_two():
    env = CasinoEnv()
    env.reset(seed=0)
    env.step(BETS.index(2))
    env.player, env.dealer = [1, 10], [10, 7]
    assert env.step(0)[4]["game_reward"] == 3.0


def test_flat_bettor_is_never_caught():
    env = CasinoEnv()
    env.reset(seed=0)
    for _ in range(10):
        _, hands, caught = run_session(env, flat_bettor)
        assert not caught and hands == 300


def test_naive_counter_is_caught_in_most_sessions():
    env = CasinoEnv()
    env.reset(seed=0)
    assert sum(run_session(env, naive_counter)[2] for _ in range(50)) >= 25


def test_nobody_is_caught_with_zero_rate():
    env = CasinoEnv(rate=0)
    env.reset(seed=0)
    assert not any(run_session(env, naive_counter)[2] for _ in range(10))


def test_time_limit_truncates_and_expulsion_terminates():
    env = CasinoEnv(max_hands=3)
    env.reset(seed=0)
    for hand in range(3):
        _, _, terminated, truncated, _ = env.step(0)
        assert not terminated and truncated == (hand == 2)

    env = CasinoEnv(rate=1e9, threshold=-1)  # chance de expulsão 1 assim que a correlação existir
    obs, _ = env.reset(seed=0)
    terminated = truncated = False
    while not (terminated or truncated):
        obs, _, terminated, truncated, info = env.step(naive_counter(obs))
    assert terminated and not truncated and info["caught"]


def test_caught_penalty_is_charged_on_expulsion():
    env = CasinoEnv(rate=1e9, threshold=-1, caught_penalty=5)
    obs, _ = env.reset(seed=0)
    terminated = False
    while not terminated:
        obs, reward, terminated, _, info = env.step(naive_counter(obs))
    assert reward == pytest.approx(info["game_reward"] - 5)


def test_same_seed_same_session():
    a, b = CasinoEnv(), CasinoEnv()
    assert run_session(a, naive_counter, seed=3) == run_session(b, naive_counter, seed=3)
