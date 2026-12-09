import numpy as np

class Shoe:
    """Conjunto de baralhos de blackjack do qual se retiram cartas sem reposição"""

    def __init__(self, rng: np.random.Generator, n_decks: int = 2):
        if n_decks < 1:
            raise ValueError("n_decks must be at least 1")

        one_deck = list(range(1,10)) * 4 + [10] * 16
        self.cards = one_deck * n_decks
        rng.shuffle(self.cards)
        self.running_count = 0

    def draw(self) -> int:
        """Retira e devolve a próxima carta no sapato."""
        return self.cards.pop()

    def reveal(self, card:int) -> None:
        """Atualiza a contagem Hi-Lo quando uma carta é revelada ao jogador."""
        if 2 <= card <= 6:
            self.running_count += 1
        elif card in (1,10):
            self.running_count -= 1

    @property
    def true_count(self) -> int:
        """"""

        if not self.cards:
            return 0

        decks_remaining = len(self.cards) / 52
        count = round(self.running_count / decks_remaining)
        return max(-5, min(5, count))