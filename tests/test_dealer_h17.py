from blackjack.dealer_h17 import DealerH17Env, make_dealer_h17_env
from blackjack.envs import ENVS
from gymnasium.envs.toy_text.blackjack import BlackjackEnv

STAND = 0


def make_env_with_dealer(dealer_hand, seed=0):
    env = DealerH17Env()
    env.reset(seed=seed)
    env.dealer = list(dealer_hand)
    env.player = [10, 9]  # 19, sem natural
    return env


def test_registered_in_envs():
    assert ENVS["dealer_h17"] is make_dealer_h17_env


def test_dealer_hits_soft_17():
    env = make_env_with_dealer([1, 6])
    env.step(STAND)
    assert len(env.dealer) > 2


def test_dealer_stands_on_hard_17():
    env = make_env_with_dealer([10, 7])
    _, _, _, _, info = env.step(STAND)
    assert env.dealer == [10, 7]
    assert info["game_reward"] == 1.0  # 19 contra 17


def test_same_result_as_original_without_soft_17():
    # Mesma seed, mão em que o dealer nunca chega a 17 soft: resultado idêntico.
    compared = 0
    for seed in range(300):
        h17, orig = DealerH17Env(), BlackjackEnv()
        h17.reset(seed=seed)
        orig.reset(seed=seed)
        a, b = h17.step(STAND), orig.step(STAND)
        soft_17 = any(
            sum(h17.dealer[:i]) + 10 == 17 and 1 in h17.dealer[:i]
            for i in range(2, len(h17.dealer) + 1)
        )
        if not soft_17:
            assert a[1] == b[1] and h17.dealer == orig.dealer
            compared += 1
    assert compared > 100
