import pytest

from blackjack.optimal_policy import CARD_PROBABILITIES, add_card, dealer_distribution

def test_card_probability():
    assert sum(CARD_PROBABILITIES.values()) == pytest.approx(1.0)


def test_add_card():
    assert add_card(18, True, 5) == (13, False)
    assert add_card(10, False, 1) == (21, True)
    assert add_card(19, False, 5) == (24, False)
    assert add_card(13, True, 8) == (21, True)


def test_dealer_stands():
    assert dealer_distribution(20, False) == {20: 1.0}


def test_dealer_bust():
    assert dealer_distribution(22, False) == {0: 1.0}


def test_dealer_distribution():
    distribution = dealer_distribution(16, False)

    assert sum(distribution.values()) == pytest.approx(1.0)
    assert distribution[0] == pytest.approx(32/52)

    for total in range(17, 22):
        assert distribution[total] == pytest.approx(4/52)


def test_dealer_hits_soft_17():
    assert dealer_distribution(17, True, False) == {17: 1.0}
    assert dealer_distribution(17, True, True) != {17: 1.0}
    assert dealer_distribution(17, False, True) == {17: 1.0}