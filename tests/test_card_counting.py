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