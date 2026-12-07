import warnings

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


class FixedCards:
    """Gerador falso: toda carta sorteada tem o mesmo valor."""

    def __init__(self, card):
        self.card = card

    def choice(self, deck):
        return self.card


def test_same_rules_as_original():
    # O original é gym.make("Blackjack-v1"), com sab=True; a classe crua usa sab=False.
    h17, orig = make_dealer_h17_env().unwrapped, ENVS["original"]().unwrapped
    assert (h17.sab, h17.natural) == (orig.sab, orig.natural)
    assert BlackjackEnv().sab != orig.sab  # por isso a comparação é com ENVS, não com a classe


def test_natural_beats_dealer_multi_card_21_like_original():
    # Natural do jogador contra 21 de três cartas do dealer: com sab=True, o jogador ganha.
    for env in (make_dealer_h17_env().unwrapped, ENVS["original"]().unwrapped):
        env.reset(seed=0)
        env.player, env.dealer = [1, 10], [10, 6]
        env._np_random = FixedCards(5)  # o dealer tira 5 e chega a 21
        _, reward, terminated, _, _ = env.step(STAND)
        assert terminated and reward == 1.0
        assert env.dealer == [10, 6, 5]


def test_same_result_as_original_without_soft_17():
    # Mesma seed, mão em que o dealer nunca chega a 17 soft: resultado idêntico ao original.
    compared = 0
    for seed in range(1000):
        h17, orig = make_dealer_h17_env().unwrapped, ENVS["original"]().unwrapped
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
    assert compared > 500


def test_render_without_mode_warns_and_monitor_has_env_id(tmp_path):
    from stable_baselines3.common.monitor import Monitor

    env = DealerH17Env()
    env.reset(seed=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert env.render() is None  # o original só avisa; sem spec, quebrava num assert
    assert any("render" in str(w.message) for w in caught)

    monitor = Monitor(make_dealer_h17_env(), filename=str(tmp_path / "run"))
    monitor.close()
    assert '"env_id": "BlackjackDealerH17-v0"' in (tmp_path / "run.monitor.csv").read_text()


def test_render_rgb_array(monkeypatch):
    # Com pygame instalado (gymnasium[toy-text]); sem ele, o teste é pulado.
    import pytest
    pytest.importorskip("pygame")
    # Sem ecrã (ex.: via SSH), o pygame derruba o processo inteiro; o driver "dummy" evita isso.
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    env = DealerH17Env(render_mode="rgb_array")
    env.reset(seed=0)
    assert env.render().shape == (376, 384, 3)
