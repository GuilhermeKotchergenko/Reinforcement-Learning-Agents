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
    # 2 baralhos e 85%: reembaralha quando restarem menos de 15,6 cartas, ou seja, 15 ou menos.
    shoe = Shoe(rng=np.random.default_rng(42), n_decks=2, penetration=0.85)
    for _ in range(104 - 16):
        shoe.draw()
    assert len(shoe.cards) == 16 and not shoe.needs_shuffle
    shoe.draw()
    assert len(shoe.cards) == 15 and shoe.needs_shuffle


def test_shuffle_restores_cards_and_resets_count():
    shoe = Shoe(rng=np.random.default_rng(42), n_decks=2)
    for _ in range(50):
        shoe.reveal(shoe.draw())
    shoe.shuffle()
    assert len(shoe.cards) == 104
    assert shoe.running_count == 0
    assert Counter(shoe.cards) == {**{v: 8 for v in range(1, 10)}, 10: 32}


def test_empty_shoe_reshuffles_instead_of_failing():
    shoe = Shoe(rng=np.random.default_rng(42), n_decks=1)
    for _ in range(52):
        shoe.reveal(shoe.draw())
    assert shoe.cards == [] and shoe.running_count == 0  # um baralho inteiro soma 0

    shoe.running_count = 3
    card = shoe.draw()  # sapato vazio: rebaralha um sapato novo
    assert 1 <= card <= 10
    assert len(shoe.cards) == 51 and shoe.running_count == 0
