import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec
from gymnasium.envs.toy_text.blackjack import (
    BlackjackEnv,
    cmp,
    is_bust,
    is_natural,
    score,
    sum_hand,
)
from gymnasium.wrappers import FlattenObservation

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
        # Antes de um hit, o jogador tem até 21 pontos e as duas cartas do
        # dealer somam até 20 (ases a valer 1). Durante a vez do dealer, o
        # limite é ainda menor: 21 + 16. Reservamos a maior quantidade de
        # cartas que cabe em 41 pontos, mais a carta da última compra.
        budget = 41
        self.hand_reserve = 1
        for rank in range(1, 11):
            available = (16 if rank == 10 else 4) * n_decks
            count = min(available, budget // rank)
            self.hand_reserve += count
            budget -= count * rank
        self.shuffle()

    def shuffle(self) -> None:
        """Junta todas as cartas num sapato novo, baralha-o e põe a contagem a 0."""
        one_deck = list(range(1, 10)) * 4 + [10] * 16
        self.cards = one_deck * self.n_decks
        self.rng.shuffle(self.cards)
        self.running_count = 0

    @property
    def needs_shuffle(self) -> bool:
        """Indica se o corte ou a reserva mínima exigem rebaralhar antes da próxima mão."""
        total = CARDS_PER_DECK * self.n_decks
        return len(self.cards) < max(self.hand_reserve, (1 - self.penetration) * total)

    def draw(self) -> int:
        """Retira uma carta do sapato preparado no reset."""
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


class CardCountingEnv(BlackjackEnv):
    """Blackjack com um sapato finito de `n_decks` baralhos, que persiste entre mãos.

    Com `show_count=True` a observação é (soma do jogador, carta do dealer, ás usável,
    true_count + 5). Com `show_count=False` é a observação original e o jogo é idêntico:
    é o grupo de controlo, que joga com o mesmo sapato mas sem ver a contagem.
    `info["true_count"]` aparece em todos os passos, com ou sem `show_count`.
    """

    def __init__(
        self,
        render_mode: str | None = None,
        natural: bool = False,
        sab: bool = True,
        show_count: bool = True,
        n_decks: int = 2,
        penetration: float = 0.85,
    ):
        # sab=True por omissão, como o gym.make("Blackjack-v1") do original. O padrão da classe
        # BlackjackEnv é sab=False, que muda a regra do natural e o retorno em ~0,35 ponto.
        super().__init__(render_mode=render_mode, natural=natural, sab=sab)
        if n_decks < 1:
            raise ValueError("n_decks must be at least 1")
        if not 0 < penetration <= 1:
            raise ValueError("penetration must be in (0, 1]")

        self.show_count = show_count
        self.n_decks = n_decks
        self.penetration = penetration
        self.shoe: Shoe | None = None
        self._hole_card_revealed = False

        # Instanciado diretamente (sem gym.make), o ambiente não teria spec: o render sem
        # render_mode falhava num assert e o Monitor gravava env_id "None".
        self.spec = EnvSpec(
            id="BlackjackCardCounting-v0" if show_count else "BlackjackFiniteDeck-v0",
            entry_point="blackjack.card_counting:CardCountingEnv",
            kwargs={
                "render_mode": render_mode,
                "natural": natural,
                "sab": sab,
                "show_count": show_count,
                "n_decks": n_decks,
                "penetration": penetration,
            },
        )

        if show_count:
            self.observation_space = spaces.Tuple(
                (
                    spaces.Discrete(32),
                    spaces.Discrete(11),
                    spaces.Discrete(2),
                    spaces.Discrete(2 * MAX_TRUE_COUNT + 1),
                )
            )

    def _draw(self, visible: bool = True) -> int:
        """Tira uma carta do sapato e, se ficar à vista, conta-a no Hi-Lo."""
        card = self.shoe.draw()
        if visible:
            self.shoe.reveal(card)
        return card

    def _reveal_hole_card(self) -> None:
        """Conta a carta escondida do dealer, uma só vez, quando a mão acaba."""
        if not self._hole_card_revealed:
            self.shoe.reveal(self.dealer[1])
            self._hole_card_revealed = True

    def _get_obs(self):
        base_obs = super()._get_obs()
        if not self.show_count:
            return base_obs
        return (*base_obs, self.shoe.true_count + MAX_TRUE_COUNT)

    def _info(self) -> dict:
        return {"true_count": self.shoe.true_count}

    def reset(self, seed: int | None = None, options: dict | None = None):
        # gym.Env.reset trata da seed; o reset do BlackjackEnv tiraria cartas com draw_card.
        gym.Env.reset(self, seed=seed)

        # O sapato persiste entre mãos. Com uma seed nova, o gerador é outro, e o sapato é
        # recriado a partir dele: a mesma seed dá sempre a mesma sequência de mãos.
        if self.shoe is None or seed is not None:
            self.shoe = Shoe(self.np_random, n_decks=self.n_decks, penetration=self.penetration)
        elif self.shoe.needs_shuffle:
            self.shoe.shuffle()

        # Mesma ordem do original: primeiro o dealer (a segunda carta fica escondida), depois o jogador.
        self.dealer = [self._draw(), self._draw(visible=False)]
        self.player = [self._draw(), self._draw()]
        self._hole_card_revealed = False

        # Naipe e figura da carta aberta do dealer, só para o render (como no original).
        dealer_card_value = self.dealer[0]
        self.dealer_top_card_suit = self.np_random.choice(["C", "D", "H", "S"])
        if dealer_card_value == 1:
            self.dealer_top_card_value_str = "A"
        elif dealer_card_value == 10:
            self.dealer_top_card_value_str = self.np_random.choice(["J", "Q", "K"])
        else:
            self.dealer_top_card_value_str = str(dealer_card_value)

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._info()

    def step(self, action):
        assert self.action_space.contains(action)
        if action:  # pedir carta: igual ao original, mas do sapato
            self.player.append(self._draw())
            if is_bust(self.player):
                terminated = True
                reward = -1.0
            else:
                terminated = False
                reward = 0.0
        else:  # parar: o dealer joga até 17, com as cartas do sapato
            terminated = True
            self._reveal_hole_card()
            while sum_hand(self.dealer) < 17:
                self.dealer.append(self._draw())
            reward = cmp(score(self.player), score(self.dealer))
            if self.sab and is_natural(self.player) and not is_natural(self.dealer):
                reward = 1.0
            elif (
                not self.sab
                and self.natural
                and is_natural(self.player)
                and reward == 1.0
            ):
                reward = 1.5

        info = {}
        if terminated:
            # A mão acabou: a mão inteira do dealer fica à vista (também quando o jogador estoura).
            self._reveal_hole_card()
            # Sem modelação de recompensa: o resultado real é a própria recompensa.
            info["game_reward"] = reward
        info.update(self._info())

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, terminated, False, info

    def render(self):
        # O render do BlackjackEnv desempacota a observação em 3 campos.
        show_count, self.show_count = self.show_count, False
        try:
            return super().render()
        finally:
            self.show_count = show_count


def make_card_counting_env(
    show_count: bool = True,
    n_decks: int = 2,
    penetration: float = 0.85,
    **kwargs,
) -> gym.Env:
    """Blackjack com sapato finito, pronto para o SB3 (com FlattenObservation).

    Com `show_count=True` o vetor tem 56 posições (45 + 11 da true count); com
    `show_count=False` tem as 45 do original.
    """
    env = CardCountingEnv(
        show_count=show_count, n_decks=n_decks, penetration=penetration, **kwargs
    )
    return FlattenObservation(env)
