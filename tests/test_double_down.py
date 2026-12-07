import sys
import types
import warnings

import numpy as np
from gymnasium.envs.toy_text import blackjack as gym_blackjack
from gymnasium.envs.toy_text.blackjack import BlackjackEnv

from blackjack.double_down import DOUBLE, HIT, STAND, DoubleDownEnv, make_double_down_env
from blackjack.envs import ENVS


class FixedCards:
    """Gerador falso: toda carta sorteada tem o mesmo valor."""

    def __init__(self, card):
        self.card = card

    def choice(self, deck, *args, **kwargs):
        return self.card


def make_original():
    return ENVS["original"]().unwrapped


def test_registered_in_envs():
    assert ENVS["double_down"] is make_double_down_env


def test_flat_observation_has_47_positions():
    obs, _ = make_double_down_env().reset(seed=0)
    assert obs.shape == (47,)


def test_same_rules_as_original():
    # O original é gym.make("Blackjack-v1"), com sab=True; a classe crua usa sab=False.
    new, orig = make_double_down_env().unwrapped, make_original()
    assert (new.sab, new.natural) == (orig.sab, orig.natural)
    assert BlackjackEnv().sab != orig.sab  # por isso a comparação é com ENVS, não com a classe


def test_natural_beats_dealer_multi_card_21_like_original():
    # Natural do jogador contra 21 de três cartas do dealer: com sab=True, o jogador ganha.
    for env in (make_double_down_env().unwrapped, make_original()):
        env.reset(seed=0)
        env.player, env.dealer = [1, 10], [10, 6]
        env._np_random = FixedCards(5)  # o dealer tira 5 e chega a 21
        _, reward, terminated, _, _ = env.step(STAND)
        assert terminated and reward == 1.0
        assert env.dealer == [10, 6, 5]


def test_double_on_first_decision_ends_episode():
    env = DoubleDownEnv()
    seen = set()
    for seed in range(300):
        env.reset(seed=seed)
        _, reward, terminated, _, info = env.step(DOUBLE)
        assert terminated
        assert reward in (-2.0, 0.0, 2.0)
        assert info["game_reward"] == reward
        assert len(env.player) == 3  # recebeu exatamente 1 carta
        seen.add(reward)
    assert seen == {-2.0, 0.0, 2.0}


def test_double_bust_loses_two():
    env = DoubleDownEnv()
    env.reset(seed=0)
    env.player, env.dealer = [10, 6], [10, 7]
    env._np_random = FixedCards(10)  # 16 + 10 estoura
    obs, reward, terminated, _, info = env.step(DOUBLE)
    assert terminated and reward == -2.0 and info["game_reward"] == -2.0
    assert env.player == [10, 6, 10] and env.dealer == [10, 7]  # o dealer nem joga
    assert obs[3] == 0


def test_can_double_flag():
    env = DoubleDownEnv()
    checked = 0
    for seed in range(50):
        obs, _ = env.reset(seed=seed)
        assert obs[3] == 1
        obs, _, terminated, _, _ = env.step(HIT)
        if not terminated:
            assert obs[3] == 0
            checked += 1
        obs, _ = env.reset(seed=seed)
        obs, _, _, _, _ = env.step(DOUBLE)
        assert obs[3] == 0
    assert checked > 10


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
    for seed in range(1000):
        new, orig = DoubleDownEnv(), make_original()
        obs_a, _ = new.reset(seed=seed)
        obs_b, _ = orig.reset(seed=seed)
        assert obs_a[:3] == obs_b
        # Política fixa: pede carta até somar 15 ou mais (soma da observação), depois para.
        done = False
        while not done:
            action = HIT if obs_b[0] < 15 else STAND
            a, b = new.step(action), orig.step(action)
            obs_b = b[0]
            assert a[0][:3] == b[0] and a[1:4] == b[1:4]
            done = b[2]
        assert new.player == orig.player and new.dealer == orig.dealer


def test_render_with_four_field_observation(monkeypatch):
    # O render do BlackjackEnv desempacota 3 campos. Sem pygame instalado, usamos um falso.
    fake_pygame = types.SimpleNamespace(
        display=types.SimpleNamespace(init=lambda: None),
        Surface=lambda size: object(),
        time=types.SimpleNamespace(Clock=lambda: object()),
        surfarray=types.SimpleNamespace(pixels3d=lambda screen: np.zeros((2, 2, 3))),
    )
    drawn = []
    monkeypatch.setitem(sys.modules, "pygame", fake_pygame)
    monkeypatch.setattr(gym_blackjack, "draw_table", lambda screen, *args: drawn.append(args))

    env = DoubleDownEnv(render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    frame = env.render()
    assert frame.shape == (2, 2, 3)
    assert drawn[-1][:3] == obs[:3]
    assert env._get_obs() == obs  # depois do render, a observação volta a ter 4 campos


def test_render_without_mode_warns_and_monitor_has_env_id(tmp_path):
    from stable_baselines3.common.monitor import Monitor

    env = DoubleDownEnv()
    env.reset(seed=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert env.render() is None  # o original só avisa; sem spec, quebrava num assert
    assert any("render" in str(w.message) for w in caught)

    monitor = Monitor(make_double_down_env(), filename=str(tmp_path / "run"))
    monitor.close()
    assert '"env_id": "BlackjackDoubleDown-v0"' in (tmp_path / "run.monitor.csv").read_text()


def test_render_rgb_array_with_real_pygame(monkeypatch):
    # Com pygame instalado (gymnasium[toy-text]); sem ele, o teste é pulado.
    import pytest
    pytest.importorskip("pygame")
    # Sem ecrã (ex.: via SSH), o pygame derruba o processo inteiro; o driver "dummy" evita isso.
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    env = DoubleDownEnv(render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    assert env.render().shape == (376, 384, 3)
    env.step(DOUBLE)
    assert env.render().shape == (376, 384, 3)
    assert len(env._get_obs()) == 4
