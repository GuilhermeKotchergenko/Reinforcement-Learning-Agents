from gymnasium.envs.toy_text.blackjack import BlackjackEnv

from blackjack.double_down import DOUBLE, HIT, STAND, DoubleDownEnv, make_double_down_env
from blackjack.envs import ENVS


def test_registered_in_envs():
    assert ENVS["double_down"] is make_double_down_env


def test_flat_observation_has_47_positions():
    obs, _ = make_double_down_env().reset(seed=0)
    assert obs.shape == (47,)


def test_double_on_first_decision_ends_episode():
    env = DoubleDownEnv()
    seen = set()
    for seed in range(300):
        env.reset(seed=seed)
        _, reward, terminated, _, info = env.step(DOUBLE)
        assert terminated
        assert reward in (-2.0, 0.0, 2.0)
        assert info["game_reward"] == reward
        assert len(env.player) >= 3  # recebeu exatamente 1 carta
        seen.add(reward)
    assert seen == {-2.0, 0.0, 2.0}


def test_can_double_flag():
    env = DoubleDownEnv()
    for seed in range(50):
        obs, _ = env.reset(seed=seed)
        assert obs[3] == 1
        obs, _, terminated, _, _ = env.step(HIT)
        if not terminated:
            assert obs[3] == 0
            return
    raise AssertionError("nenhuma mão sem estourar")


def test_double_after_hit_behaves_as_hit():
    compared = 0
    for seed in range(200):
        a, b = DoubleDownEnv(), DoubleDownEnv()
        a.reset(seed=seed)
        b.reset(seed=seed)
        _, _, term, _, _ = a.step(HIT)
        b.step(HIT)
        if term:
            continue
        ra = a.step(DOUBLE)
        rb = b.step(HIT)
        assert ra[0] == rb[0] and ra[1:4] == rb[1:4]
        assert a.player == b.player
        compared += 1
    assert compared > 50


def test_only_stand_and_hit_match_original():
    for seed in range(300):
        new, orig = DoubleDownEnv(), BlackjackEnv()
        new.reset(seed=seed)
        orig.reset(seed=seed)
        # Política fixa: pede carta até somar 15 ou mais, depois para.
        done = False
        while not done:
            action = HIT if sum(orig.player) < 15 else STAND
            a, b = new.step(action), orig.step(action)
            assert a[0][:3] == b[0] and a[1:4] == b[1:4]
            done = b[2]
        assert new.player == orig.player and new.dealer == orig.dealer
