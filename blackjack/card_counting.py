import math

import numpy as np

CARDS_PER_DECK = 52
MAX_TRUE_COUNT = 5


def hi_lo_value(card: int) -> int:
    """Valor Hi-Lo de uma carta: 2–6 valem +1, 7–9 valem 0, 10 e ás valem -1."""
    if 2 <= card <= 6:
        return 1
    if card in (1, 10):
        return -1
    return 0


def round_half_away_from_zero(x: float) -> int:
    """Arredonda ao inteiro mais próximo; os casos .5 afastam-se do zero (2,5 → 3, -2,5 → -3).

    O round() do Python arredonda .5 para o par (2,5 → 2, 3,5 → 4), o que não é simétrico.
    """
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


class Shoe:
    """Conjunto de baralhos de blackjack do qual se retiram cartas sem reposição.

    Guarda também a contagem Hi-Lo das cartas reveladas. Tirar uma carta (`draw`) e
    revelá-la (`reveal`) são passos separados, porque a segunda carta do dealer só é
    vista no fim da mão.
    """

    def __init__(self, rng: np.random.Generator, n_decks: int = 2, penetration: float = 0.85):
        if n_decks < 1:
            raise ValueError("n_decks must be at least 1")
        if not 0 < penetration <= 1:
            raise ValueError("penetration must be in (0, 1]")

        self.rng = rng
        self.n_decks = n_decks
        self.penetration = penetration
        self.shuffle()

    def shuffle(self) -> None:
        """Junta todas as cartas num sapato novo, baralha-o e põe a contagem a 0."""
        one_deck = list(range(1, 10)) * 4 + [10] * 16
        self.cards = one_deck * self.n_decks
        self.rng.shuffle(self.cards)
        self.running_count = 0

    @property
    def needs_shuffle(self) -> bool:
        """Verdadeiro quando já saiu mais do que `penetration` do sapato (padrão: restam < 15%)."""
        total = CARDS_PER_DECK * self.n_decks
        return len(self.cards) < (1 - self.penetration) * total

    def draw(self) -> int:
        """Retira e devolve a próxima carta do sapato.

        Se o sapato esvaziar a meio de uma mão, rebaralha um sapato novo (a contagem volta
        a 0) em vez de parar o treino. Com os valores por omissão isto quase nunca acontece:
        cada mão começa com pelo menos 16 cartas no sapato.
        """
        if not self.cards:
            self.shuffle()
        return self.cards.pop()

    def reveal(self, card: int) -> None:
        """Atualiza a contagem Hi-Lo quando uma carta é revelada ao jogador."""
        self.running_count += hi_lo_value(card)

    @property
    def true_count(self) -> int:
        """Contagem corrida a dividir pelos baralhos que restam no sapato.

        A mesma contagem corrida pesa mais quando restam poucas cartas, por isso
        divide-se pelo número de baralhos restantes. O resultado é arredondado (.5
        afasta-se do zero) e limitado a [-5, 5], para caber num `Discrete(11)`.
        """
        if not self.cards:
            return 0

        decks_remaining = len(self.cards) / CARDS_PER_DECK
        count = round_half_away_from_zero(self.running_count / decks_remaining)
        return max(-MAX_TRUE_COUNT, min(MAX_TRUE_COUNT, count))
