"""Blackjack com sapato finito e contagem Hi-Lo, como ambiente Gymnasium pronto a usar no SB3."""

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
    """Devolver o valor Hi-Lo de uma carta, para somar à contagem corrida.

    2–6 valem +1, 7–9 valem 0, 10 e ás valem -1.

    Args:
        card (int): Valor da carta, com o ás a valer 1 e o 10 e as figuras a valer 10.
            Unidade: pontos de carta. Intervalo: inteiro em [1, 10]; outro valor devolve 0.

    Returns:
        int: +1, 0 ou -1.
    """
    if 2 <= card <= 6:
        return 1
    if card in (1, 10):
        return -1
    return 0


def round_half_away_from_zero(x: float) -> int:
    """Arredondar ao inteiro mais próximo, com os casos .5 a afastarem-se do zero.

    Exemplos: 2,5 → 3 e -2,5 → -3. O `round()` do Python arredonda .5 para o par
    (2,5 → 2, 3,5 → 4), o que não é simétrico em torno do zero.

    Args:
        x (float): Valor a arredondar. Unidade: sem unidade. Intervalo: qualquer real finito.

    Returns:
        int: Inteiro mais próximo de `x`.
    """
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


class Shoe:
    """Sapato de vários baralhos de blackjack, do qual se tiram cartas sem reposição.

    Guarda também a contagem Hi-Lo das cartas reveladas. Tirar uma carta (`draw`) e
    revelá-la (`reveal`) são passos separados, porque a segunda carta do dealer só é
    vista no fim da mão. As cartas valem de 1 (ás) a 10 (10 e figuras).

    Attributes:
        rng (np.random.Generator): Gerador usado para baralhar. Não deve ser alterado
            depois da criação.
        n_decks (int): Número de baralhos do sapato (≥ 1). Não deve ser alterado depois
            da criação.
        penetration (float): Fração do sapato, em (0, 1], jogada antes de rebaralhar.
            Não deve ser alterado depois da criação.
        hand_reserve (int): Mínimo de cartas que têm de restar para jogar uma mão inteira:
            o maior número de cartas que cabe em 41 pontos, mais uma. Não deve ser alterado
            depois da criação.
        cards (list[int]): Cartas que restam no sapato; a próxima a sair é a última da
            lista. Atualizado por `shuffle` e `draw`.
        running_count (int): Contagem Hi-Lo corrida das cartas reveladas desde o último
            baralhar. Atualizado por `shuffle` e `reveal`.
        needs_shuffle (bool): Se é preciso rebaralhar antes da próxima mão. Só de leitura.
        true_count (int): Contagem verdadeira, em [-5, 5]. Só de leitura.
    """

    def __init__(self, rng: np.random.Generator, n_decks: int = 2, penetration: float = 0.85):
        """Criar o sapato, calcular a reserva mínima de cartas por mão e baralhá-lo.

        Args:
            rng (np.random.Generator): Gerador usado para baralhar. Unidade: sem unidade.
                Intervalo: qualquer gerador do NumPy.
            n_decks (int): Número de baralhos. Unidade: baralhos de 52 cartas.
                Intervalo: inteiro ≥ 1.
            penetration (float): Fração do sapato jogada antes de rebaralhar. Unidade:
                fração do sapato. Intervalo: real em (0, 1].

        Raises:
            ValueError: Se `n_decks` < 1 ou se `penetration` não estiver em (0, 1].
        """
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
        """Repor todas as cartas no sapato, baralhá-lo e pôr a contagem corrida a 0."""
        one_deck = list(range(1, 10)) * 4 + [10] * 16
        self.cards = one_deck * self.n_decks
        self.rng.shuffle(self.cards)
        self.running_count = 0

    @property
    def needs_shuffle(self) -> bool:
        """Indicar se é preciso rebaralhar antes da próxima mão.

        É verdade quando restam menos cartas do que `hand_reserve` ou do que a parte do
        sapato que fica por jogar (`1 - penetration` vezes o total de cartas).

        Returns:
            bool: True se o sapato tem de ser baralhado antes da próxima mão.
        """
        total = CARDS_PER_DECK * self.n_decks
        return len(self.cards) < max(self.hand_reserve, (1 - self.penetration) * total)

    def draw(self) -> int:
        """Tirar a carta do topo do sapato, sem a contar no Hi-Lo (isso cabe a `reveal`).

        Returns:
            int: Valor da carta. Unidade: pontos de carta. Intervalo: inteiro em [1, 10]
                (1 = ás).

        Raises:
            IndexError: Se o sapato estiver vazio.
        """
        return self.cards.pop()

    def reveal(self, card: int) -> None:
        """Somar à contagem corrida o valor Hi-Lo de uma carta que ficou à vista do jogador.

        Args:
            card (int): Valor da carta revelada. Unidade: pontos de carta. Intervalo:
                inteiro em [1, 10] (1 = ás).
        """
        self.running_count += hi_lo_value(card)

    @property
    def true_count(self) -> int:
        """Devolver a contagem corrida a dividir pelos baralhos que restam no sapato.

        A mesma contagem corrida pesa mais quando restam poucas cartas, por isso
        divide-se pelo número de baralhos restantes (cartas restantes / 52, que pode ser
        fracionário). O resultado é arredondado (.5 afasta-se do zero) e limitado a
        [-5, 5], para caber num `Discrete(11)`.

        Returns:
            int: Contagem verdadeira. Unidade: pontos Hi-Lo por baralho. Intervalo: inteiro
                em [-5, 5]; 0 se o sapato estiver vazio.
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

    Attributes:
        show_count (bool): Se a true count faz parte da observação. Não deve ser alterado
            depois da criação (o `render` muda-o só durante a chamada e repõe-no).
        n_decks (int): Número de baralhos do sapato. Não deve ser alterado depois da criação.
        penetration (float): Fração do sapato jogada antes de rebaralhar. Não deve ser
            alterado depois da criação.
        shoe (Shoe | None): Sapato em uso; None até ao primeiro `reset`. Atualizado por
            `reset`.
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
        """Criar o ambiente, validar os parâmetros do sapato e definir o spec e as observações.

        O sapato só é criado no primeiro `reset`.

        Args:
            render_mode (str | None): Modo de render, passado ao `BlackjackEnv`. Unidade: sem
                unidade. Intervalo: None, "human" ou "rgb_array".
            natural (bool): Se um natural que ganha paga 1,5 (só conta com `sab=False`).
                Unidade: sem unidade. Intervalo: True ou False.
            sab (bool): Regras de Sutton & Barto: um natural contra um dealer sem natural
                ganha sempre 1. Por omissão True, como em `gym.make("Blackjack-v1")`.
                Unidade: sem unidade. Intervalo: True ou False.
            show_count (bool): Se a observação inclui a true count (True) ou é a original
                (False). Unidade: sem unidade. Intervalo: True ou False.
            n_decks (int): Número de baralhos do sapato. Unidade: baralhos de 52 cartas.
                Intervalo: inteiro ≥ 1.
            penetration (float): Fração do sapato jogada antes de rebaralhar. Unidade:
                fração do sapato. Intervalo: real em (0, 1].

        Raises:
            ValueError: Se `n_decks` < 1 ou se `penetration` não estiver em (0, 1].
        """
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
        """Tirar uma carta do sapato e, se ficar à vista, contá-la no Hi-Lo.

        Args:
            visible (bool): Se a carta fica à vista (True) ou escondida, como a segunda
                carta do dealer (False). Unidade: sem unidade. Intervalo: True ou False.

        Returns:
            int: Valor da carta. Unidade: pontos de carta. Intervalo: inteiro em [1, 10]
                (1 = ás).
        """
        card = self.shoe.draw()
        if visible:
            self.shoe.reveal(card)
        return card

    def _reveal_hole_card(self) -> None:
        """Contar a carta escondida do dealer no Hi-Lo, uma só vez por mão, quando a mão acaba."""
        if not self._hole_card_revealed:
            self.shoe.reveal(self.dealer[1])
            self._hole_card_revealed = True

    def _get_obs(self):
        """Devolver a observação atual, com a true count no fim se `show_count` estiver ativo.

        Returns:
            tuple[int, ...]: (soma do jogador, carta aberta do dealer, ás usável) e, com
                `show_count=True`, também true_count + 5, inteiro em [0, 10].
        """
        base_obs = super()._get_obs()
        if not self.show_count:
            return base_obs
        return (*base_obs, self.shoe.true_count + MAX_TRUE_COUNT)

    def _info(self) -> dict:
        """Devolver o dicionário de info com a true count atual.

        Returns:
            dict: `{"true_count": int}`, com a true count em [-5, 5].
        """
        return {"true_count": self.shoe.true_count}

    def reset(self, seed: int | None = None, options: dict | None = None):
        """Começar uma mão nova no sapato atual, criando-o ou rebaralhando-o quando é preciso.

        Sobrepõe o `reset` do `BlackjackEnv`, que tiraria cartas de um baralho infinito. O
        sapato é criado no primeiro reset e sempre que vem uma `seed`, a partir do gerador
        novo: a mesma seed dá sempre a mesma sequência de mãos. Sem seed, o sapato continua
        e só é rebaralhado quando `Shoe.needs_shuffle` o exige. O dealer recebe uma carta
        aberta e uma escondida (ainda não contada) e o jogador duas cartas à vista.

        Args:
            seed (int | None): Semente do gerador aleatório. Unidade: sem unidade.
                Intervalo: inteiro ≥ 0, ou None para manter o gerador e o sapato atuais.
            options (dict | None): Ignorado; existe só pela interface do Gymnasium.
                Unidade: sem unidade. Intervalo: qualquer valor.

        Returns:
            tuple[tuple[int, ...], dict]: Observação inicial (ver `_get_obs`) e info com
                `"true_count"`.
        """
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
        """Aplicar a ação do jogador (parar ou pedir carta) com cartas tiradas do sapato.

        Sobrepõe o `step` do `BlackjackEnv`, com as mesmas regras e recompensas, mas as
        cartas saem do sapato e as que ficam à vista entram na contagem. Ao parar, o dealer
        revela a carta escondida e pede até ter 17 ou mais. Quando a mão acaba, a carta
        escondida do dealer é contada, também quando o jogador estoura.

        Args:
            action (int): 0 = parar, 1 = pedir carta. Unidade: sem unidade. Intervalo: {0, 1}.

        Returns:
            tuple: (observação, recompensa, terminated, truncated, info). A recompensa está
                em unidades de aposta: -1, 0 ou 1, ou 1,5 por um natural que ganha com
                `natural=True` e `sab=False`. `truncated` é sempre False. `info` traz
                sempre `"true_count"` e, no fim da mão, `"game_reward"` (igual à recompensa).

        Raises:
            AssertionError: Se `action` não pertencer ao espaço de ações (`Discrete(2)`).
        """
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
        """Desenhar a mesa com o render do `BlackjackEnv`, sem a contagem na observação.

        O render do `BlackjackEnv` desempacota a observação em 3 campos, por isso
        `show_count` fica a False durante a chamada e é reposto no fim.

        Returns:
            np.ndarray | None: Imagem RGB da mesa (altura × largura × 3) com
                `render_mode="rgb_array"`; None nos outros modos (com `render_mode=None`
                só emite um aviso).

        Raises:
            DependencyNotInstalled: Se o pygame não estiver instalado e `render_mode` não
                for None.
        """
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
    """Criar o Blackjack com sapato finito, já pronto a usar no SB3 (com FlattenObservation).

    Args:
        show_count (bool): Se a observação inclui a true count. Unidade: sem unidade.
            Intervalo: True ou False.
        n_decks (int): Número de baralhos do sapato. Unidade: baralhos de 52 cartas.
            Intervalo: inteiro ≥ 1.
        penetration (float): Fração do sapato jogada antes de rebaralhar. Unidade: fração do
            sapato. Intervalo: real em (0, 1].
        **kwargs: Argumentos passados a `CardCountingEnv`: `render_mode`, `natural` e `sab`.

    Returns:
        gym.Env: `CardCountingEnv` dentro de `FlattenObservation`: observação one-hot de 56
            posições (45 do original + 11 da true count) com `show_count=True`, ou de 45 com
            `show_count=False`.

    Raises:
        ValueError: Se `n_decks` < 1 ou se `penetration` não estiver em (0, 1].
    """
    env = CardCountingEnv(
        show_count=show_count, n_decks=n_decks, penetration=penetration, **kwargs
    )
    return FlattenObservation(env)
