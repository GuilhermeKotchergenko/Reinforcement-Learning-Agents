from collections import Counter

import numpy as np

from blackjack.card_counting import Shoe


def test_single_deck_composition():
    shoe = Shoe(rng=np.random.default_rng(42), n_decks=1)

    drawn_cards = [shoe.draw() for _ in range(52)]

    expected = {value: 4 for value in range(1,10)}
    expected[10] = 16

    assert Counter(drawn_cards) == expected
    assert len(shoe.cards) == 0


def test_running_count_tracks_revealed_cards():
    shoe = Shoe(rng=np.random.default_rng(42))

    assert shoe.running_count == 0

    # Pares (carta revelada, contagem esperada depois dessa carta)
    for card, expected_count in [(5,1), (8,1), (10,0), (3,1), (1,0)]:
        shoe.reveal(card)
        assert shoe.running_count == expected_count


def test_hidden_card_only_counts_when_revealed():
    shoe = Shoe(rng=np.random.default_rng(42))
    shoe.cards[-1] = 2

    hidden_card = shoe.draw()
    assert shoe.running_count == 0

    shoe.reveal(hidden_card)
    assert shoe.running_count == 1


def test_true_count():
    shoe = Shoe(rng=np.random.default_rng(42), n_decks=2)
    shoe.running_count = 3

    for _ in range(26):
        shoe.draw()

    assert shoe.true_count == 2

    for _ in range(52):
        shoe.draw()

    assert shoe.true_count == 5

def test_true_count_rounds_half_away_from_zero():
    shoe = Shoe(rng=np.random.default_rng(42), n_decks=2)  # 104 cartas = 2 baralhos

    # Pares (contagem corrida, true count esperada); com 2 baralhos, contagem/2 dá .5.
    # O round() do Python daria 2, 2, -2 e -2 nos quatro primeiros.
    for running, expected in [(5, 3), (3, 2), (-5, -3), (-3, -2), (7, 4), (1, 1), (-1, -1)]:
        shoe.running_count = running
        assert shoe.true_count == expected


def test_true_count_is_clipped_to_five():
    shoe = Shoe(rng=np.random.default_rng(42), n_decks=2)
    shoe.running_count = -40
    assert shoe.true_count == -5
    shoe.running_count = 40
    assert shoe.true_count == 5


def test_needs_shuffle_after_penetration():
    # Corte a 50% para o atingir antes da reserva mínima.
    shoe = Shoe(rng=np.random.default_rng(42), n_decks=2, penetration=0.5)
    for _ in range(52):
        shoe.draw()
    assert len(shoe.cards) == 52 and not shoe.needs_shuffle
    shoe.draw()
    assert len(shoe.cards) == 51 and shoe.needs_shuffle


def test_shuffle_restores_cards_and_resets_count():
    shoe = Shoe(rng=np.random.default_rng(42), n_decks=2)
    for _ in range(50):
        shoe.reveal(shoe.draw())
    shoe.shuffle()
    assert len(shoe.cards) == 104
    assert shoe.running_count == 0
    assert Counter(shoe.cards) == {**{v: 8 for v in range(1, 10)}, 10: 32}


# ---------------------------------------------------------------- ambiente

import warnings

import pytest
from gymnasium.envs.toy_text.blackjack import BlackjackEnv

from blackjack.card_counting import CardCountingEnv, hi_lo_value, make_card_counting_env
from blackjack.envs import ENVS

STAND, HIT = 0, 1


def hit_below_15(obs):
    """Política fixa: pede carta até somar 15 ou mais, depois para."""
    return HIT if obs[0] < 15 else STAND


def play_hand(env, policy=hit_below_15):
    """Joga uma mão até ao fim e devolve (recompensa final, info final)."""
    obs = env._get_obs()
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        done = terminated or truncated
    return reward, info


def test_registered_in_envs():
    assert ENVS["card_counting"] is make_card_counting_env
    assert ENVS["finite_deck"]().unwrapped.show_count is False
    assert ENVS["card_counting"]().unwrapped.show_count is True


def test_flat_observation_sizes():
    obs, _ = ENVS["card_counting"]().reset(seed=0)
    assert obs.shape == (56,)  # 45 do original + 11 da true count
    obs, _ = ENVS["finite_deck"]().reset(seed=0)
    assert obs.shape == (45,)


def test_same_rules_as_original():
    # O original é gym.make("Blackjack-v1"), com sab=True; a classe crua usa sab=False.
    new, orig = CardCountingEnv(), ENVS["original"]().unwrapped
    assert (new.sab, new.natural) == (orig.sab, orig.natural)
    assert BlackjackEnv().sab != orig.sab


def test_cards_remaining_drop_by_cards_dealt():
    env = CardCountingEnv(n_decks=2)
    env.reset(seed=0)
    dealt = 0
    for hand in range(10):
        if hand:
            env.reset()
        play_hand(env)
        dealt += len(env.player) + len(env.dealer)
        assert len(env.shoe.cards) == 104 - dealt  # sem reembaralhar
    assert dealt < 0.85 * 104


def test_running_count_matches_hi_lo_of_seen_cards():
    env = CardCountingEnv(n_decks=2)
    env.action_space.seed(0)
    env.reset(seed=1)
    seen_before_hand = 0  # Hi-Lo das mãos anteriores, já terminadas
    hands = 0
    while True:
        # Durante a mão: cartas do jogador e só a carta aberta do dealer.
        visible = env.player + env.dealer[:1]
        assert env.shoe.running_count == seen_before_hand + sum(map(hi_lo_value, visible))
        done = False
        while not done:
            _, _, done, _, info = env.step(env.action_space.sample())
            if not done:
                visible = env.player + env.dealer[:1]
                assert env.shoe.running_count == seen_before_hand + sum(map(hi_lo_value, visible))
        # Fim da mão: a mão inteira do dealer conta, também quando o jogador estoura.
        seen_before_hand += sum(map(hi_lo_value, env.player + env.dealer))
        assert env.shoe.running_count == seen_before_hand
        assert info["true_count"] == env.shoe.true_count
        hands += 1
        if env.shoe.needs_shuffle:
            break
        env.reset()
    assert hands > 5


def test_reshuffles_after_penetration_and_count_restarts():
    env = CardCountingEnv(n_decks=2, penetration=0.5)
    env.reset(seed=0)
    play_hand(env)
    while not env.shoe.needs_shuffle:
        env.reset()
        play_hand(env)
    assert len(env.shoe.cards) < 52

    env.reset()
    # Sapato novo: só faltam as 4 cartas desta mão e a contagem só tem as 3 à vista.
    assert len(env.shoe.cards) == 104 - 4
    assert env.shoe.running_count == sum(map(hi_lo_value, env.player + env.dealer[:1]))


def test_shoe_persists_between_hands():
    env = CardCountingEnv(n_decks=2)
    env.reset(seed=0)
    shoe = env.shoe
    play_hand(env)
    env.reset()
    assert env.shoe is shoe and len(shoe.cards) < 100


def hands_played(env, seed, n_hands):
    env.reset(seed=seed)
    hands = []
    for hand in range(n_hands):
        if hand:
            env.reset()
        reward, info = play_hand(env)
        hands.append((list(env.player), list(env.dealer), reward, info["true_count"]))
    return hands


def test_same_seed_same_hands():
    # 60 mãos atravessam pelo menos um reembaralhamento (cerca de 5,4 cartas por mão).
    a = hands_played(CardCountingEnv(), seed=7, n_hands=60)
    b = hands_played(CardCountingEnv(), seed=7, n_hands=60)
    assert a == b
    assert a != hands_played(CardCountingEnv(), seed=8, n_hands=60)

    # reset(seed=...) num ambiente já usado recomeça com um sapato novo, igual ao de um ambiente novo.
    used = CardCountingEnv()
    hands_played(used, seed=3, n_hands=5)
    assert hands_played(used, seed=7, n_hands=60) == a


def test_control_group_plays_the_same_game():
    with_count = CardCountingEnv(show_count=True)
    without = CardCountingEnv(show_count=False)
    obs_a, info_a = with_count.reset(seed=5)
    obs_b, info_b = without.reset(seed=5)
    for hand in range(40):
        if hand:
            obs_a, info_a = with_count.reset()
            obs_b, info_b = without.reset()
        assert obs_a[:3] == obs_b and len(obs_b) == 3
        assert obs_a[3] == info_b["true_count"] + 5 == info_a["true_count"] + 5
        done = False
        while not done:
            action = hit_below_15(obs_b)
            obs_a, ra, done, _, info_a = with_count.step(action)
            obs_b, rb, _, _, info_b = without.step(action)
            assert obs_a[:3] == obs_b and ra == rb and info_a == info_b


def test_info_has_true_count_every_step_and_game_reward_at_end():
    env = CardCountingEnv(show_count=False)
    _, info = env.reset(seed=0)
    assert "true_count" in info
    for _ in range(30):
        done = False
        while not done:
            obs, reward, done, truncated, info = env.step(hit_below_15(env._get_obs()))
            assert "true_count" in info and not truncated
            assert ("game_reward" in info) == done
        assert info["game_reward"] == reward and reward in (-1.0, 0.0, 1.0)
        env.reset()


def test_reset_reserves_a_whole_hand_before_dealing(monkeypatch):
    env = CardCountingEnv(n_decks=1, penetration=1.0)
    env.reset(seed=0)
    shoe = env.shoe
    shoe.cards = [10, 10, 10, 10]  # suficientes para distribuir, mas não para jogar
    shoe.running_count = 4

    class OrderedShuffle:
        def shuffle(self, cards):
            # Dealer 6 e 10 tapado; jogador 2 e 5. Seguem-se um 10 e um 4.
            deal = [6, 10, 2, 5, 10, 4]
            for card in deal:
                cards.remove(card)
            cards.extend(reversed(deal))

    monkeypatch.setattr(shoe, "rng", OrderedShuffle())
    env.reset()
    assert env.dealer == [6, 10] and env.player == [2, 5]
    assert shoe.running_count == 3  # 6, 2 e 5 à vista
    assert not env.step(HIT)[2]
    assert shoe.running_count == 2  # saiu um 10
    _, reward, terminated, truncated, info = env.step(STAND)
    assert terminated and not truncated and reward == info["game_reward"] == -1
    assert env.dealer == [6, 10, 4] and env.player == [2, 5, 10]
    assert shoe.running_count == 2  # 10 tapado (-1) e 4 (+1)
    assert Counter(shoe.cards) == {1: 4, 2: 3, 3: 4, 4: 3, 5: 3, 6: 3,
                                   7: 4, 8: 4, 9: 4, 10: 14}


def test_invalid_parameters():
    with pytest.raises(ValueError):
        CardCountingEnv(n_decks=0)
    with pytest.raises(ValueError):
        CardCountingEnv(penetration=0)


def test_render_without_mode_warns_and_monitor_has_env_id(tmp_path):
    from stable_baselines3.common.monitor import Monitor

    env = CardCountingEnv()
    env.reset(seed=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert env.render() is None
    assert any("render" in str(w.message) for w in caught)

    for name, env_id in [("card_counting", "BlackjackCardCounting-v0"), ("finite_deck", "BlackjackFiniteDeck-v0")]:
        monitor = Monitor(ENVS[name](), filename=str(tmp_path / name))
        monitor.close()
        assert f'"env_id": "{env_id}"' in (tmp_path / f"{name}.monitor.csv").read_text()


def test_render_rgb_array_with_real_pygame(monkeypatch):
    pytest.importorskip("pygame")
    # Sem ecrã, o pygame derruba o processo; o driver "dummy" evita isso.
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    env = CardCountingEnv(render_mode="rgb_array")
    env.reset(seed=0)
    assert env.render().shape == (376, 384, 3)
    assert len(env._get_obs()) == 4  # depois do render, a observação volta a ter a true count
