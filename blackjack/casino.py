"""Sessão de cassino (Tarefa F): o agente escolhe a aposta antes de cada mão e a casa vigia a contagem."""

from collections import deque
from functools import lru_cache

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec
from gymnasium.envs.toy_text.blackjack import cmp, is_bust, is_natural, score, sum_hand, usable_ace
from gymnasium.wrappers import FlattenObservation

from blackjack.card_counting import MAX_TRUE_COUNT, Shoe
from blackjack.optimal_policy import solve

BETS = [0, 1, 2, 4, 6, 8]
STAND, HIT, DOUBLE = 0, 1, 2
BET_PHASE, PLAY_PHASE = 0, 1
# limites das 5 faixas de suspeita; correlação negativa ou abaixo de 0,2 fica na faixa 0
SUSPICION_BANDS = [0.2, 0.4, 0.6, 0.8]


def deal(shoe: Shoe) -> tuple[list[int], list[int]]:
    """Distribui uma mão (dealer primeiro, como no original). A carta escondida do dealer não é contada."""
    dealer = [shoe.draw(), shoe.draw()]
    player = [shoe.draw(), shoe.draw()]
    for card in (dealer[0], *player):
        shoe.reveal(card)
    return player, dealer


def play_move(shoe: Shoe, player: list[int], dealer: list[int], move: int) -> tuple[float, bool]:
    """Aplica parar, pedir carta ou dobrar. Devolve (resultado por unidade apostada, mão acabou).

    Regras da Tarefa F: natural que ganha paga 1,5 (o `natural=True` do Gymnasium, com
    `sab=False`: natural contra 21 do dealer empata) e dobrar vale ×2. Quem chama garante
    que dobrar só acontece na primeira decisão.
    """
    stake = 2.0 if move == DOUBLE else 1.0
    if move in (HIT, DOUBLE):
        card = shoe.draw()
        shoe.reveal(card)
        player.append(card)
        if is_bust(player):
            shoe.reveal(dealer[1])
            return -stake, True
        if move == HIT:
            return 0.0, False

    # parar ou dobrar: a carta escondida aparece e o dealer joga até 17
    shoe.reveal(dealer[1])
    while sum_hand(dealer) < 17:
        card = shoe.draw()
        shoe.reveal(card)
        dealer.append(card)
    result = cmp(score(player), score(dealer))
    if is_natural(player) and result == 1:
        result = 1.5
    return stake * result, True


@lru_cache(maxsize=None)
def playing_policy() -> dict:
    """Política ótima de parar/pedir/dobrar do baralho infinito com natural 3:2 (Tarefa H)."""
    return solve(allow_double=True, natural=True)[0]


def playing_action(player: list[int], dealer: list[int]) -> int:
    """Jogada da política ótima para a mão atual."""
    return playing_policy()[(sum_hand(player), dealer[0], usable_ace(player), int(len(player) == 2))]


class CasinoEnv(gym.Env):
    """Um episódio é uma sessão: várias mãos seguidas no mesmo sapato, com natural 3:2 e double down.

    Cada mão tem duas fases com o mesmo `Discrete(6)`. Na fase de aposta a ação escolhe a
    aposta em `BETS` (0 = ficar de fora; a mão é jogada por outro jogador e o sapato anda).
    Na fase de jogo, `ação % 3` é parar, pedir carta ou dobrar; dobrar depois da primeira
    decisão conta como pedir carta.

    Observação: (soma do jogador, carta do dealer, ás usável, can_double, true_count + 5,
    fase, suspeita); sem `show_suspicion` o último campo some. Na fase de aposta os quatro
    primeiros campos valem 0.

    A casa guarda as últimas `window` mãos (aposta, true count na hora da aposta), incluindo
    as de aposta 0. A partir de `min_hands` mãos, a chance de expulsão por mão é
    `min(1, rate × max(0, corr − threshold))`. Expulsão: `terminated`; `max_hands` mãos: `truncated`.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        show_suspicion: bool = True,
        n_decks: int = 2,
        penetration: float = 0.85,
        max_hands: int = 300,
        window: int = 30,
        min_hands: int = 10,
        threshold: float = 0.3,
        rate: float = 0.2,
        caught_penalty: float = 0.0,
    ):
        if max_hands < 1 or window < 2 or min_hands < 2:
            raise ValueError("max_hands must be >= 1, window and min_hands >= 2")
        self.show_suspicion = show_suspicion
        self.n_decks = n_decks
        self.penetration = penetration
        self.max_hands = max_hands
        self.window = window
        self.min_hands = min_hands
        self.threshold = threshold
        self.rate = rate
        self.caught_penalty = caught_penalty

        # Sem gym.make o ambiente não teria spec, e o Monitor gravaria env_id "None".
        self.spec = EnvSpec(
            id="BlackjackCasino-v0" if show_suspicion else "BlackjackCasinoHidden-v0",
            entry_point="blackjack.casino:CasinoEnv",
            kwargs={
                "show_suspicion": show_suspicion, "n_decks": n_decks, "penetration": penetration,
                "max_hands": max_hands, "window": window, "min_hands": min_hands,
                "threshold": threshold, "rate": rate, "caught_penalty": caught_penalty,
            },
        )
        sizes = [32, 11, 2, 2, 2 * MAX_TRUE_COUNT + 1, 2] + ([len(SUSPICION_BANDS) + 1] if show_suspicion else [])
        self.observation_space = spaces.Tuple([spaces.Discrete(n) for n in sizes])
        self.action_space = spaces.Discrete(len(BETS))

        self.shoe: Shoe | None = None

    def _suspicion_band(self) -> int:
        return int(np.digitize(self.corr, SUSPICION_BANDS))

    def _get_obs(self):
        hand = (0, 0, 0, 0)
        if self.phase == PLAY_PHASE:
            hand = (sum_hand(self.player), self.dealer[0], usable_ace(self.player), int(len(self.player) == 2))
        obs = (*hand, self.shoe.true_count + MAX_TRUE_COUNT, self.phase)
        return (*obs, self._suspicion_band()) if self.show_suspicion else obs

    def _info(self) -> dict:
        return {"true_count": self.shoe.true_count, "suspicion": self.corr, "bet": self.bet, "caught": self.caught}

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # O sapato persiste entre sessões; uma seed nova recria-o a partir do gerador novo.
        if self.shoe is None or seed is not None:
            self.shoe = Shoe(self.np_random, n_decks=self.n_decks, penetration=self.penetration)
        elif self.shoe.needs_shuffle:
            self.shoe.shuffle()

        self.history = deque(maxlen=self.window)
        self.hands_played = 0
        self.phase = BET_PHASE
        self.bet = 0
        self.corr = 0.0
        self.caught = False
        self.player, self.dealer = [], []
        return self._get_obs(), self._info()

    def step(self, action):
        assert self.action_space.contains(action)
        if self.phase == BET_PHASE:
            self.bet = BETS[int(action)]
            self.bet_count = self.shoe.true_count
            self.player, self.dealer = deal(self.shoe)
            if self.bet:
                self.phase = PLAY_PHASE
                return self._get_obs(), 0.0, False, False, self._info()
            # fora desta mão: outro jogador joga a política ótima e o sapato anda
            done = False
            while not done:
                _, done = play_move(self.shoe, self.player, self.dealer, playing_action(self.player, self.dealer))
            return self._finish_hand(0.0)

        move = int(action) % 3
        if move == DOUBLE and len(self.player) != 2:
            move = HIT
        result, done = play_move(self.shoe, self.player, self.dealer, move)
        if not done:
            return self._get_obs(), 0.0, False, False, self._info()
        return self._finish_hand(self.bet * result)

    def _finish_hand(self, game_reward: float):
        """Fecha a mão: atualiza a vigilância, sorteia a expulsão e prepara a próxima aposta."""
        self.history.append((self.bet, self.bet_count))
        self.hands_played += 1
        self.phase = BET_PHASE

        self.corr = 0.0
        if len(self.history) >= self.min_hands:
            bets, counts = np.array(self.history, dtype=float).T
            # apostas (ou contagens) todas iguais: correlação indefinida, vale 0
            if bets.std() > 0 and counts.std() > 0:
                self.corr = float(np.corrcoef(bets, counts)[0, 1])
        chance = min(1.0, self.rate * max(0.0, self.corr - self.threshold))
        self.caught = bool(chance > 0 and self.np_random.random() < chance)
        truncated = not self.caught and self.hands_played >= self.max_hands

        # rebaralha já aqui, para a fase de aposta ver a contagem do sapato novo
        if self.shoe.needs_shuffle:
            self.shoe.shuffle()

        reward = game_reward - (self.caught_penalty if self.caught else 0.0)
        info = {**self._info(), "game_reward": game_reward}
        return self._get_obs(), reward, self.caught, truncated, info


def make_casino_env(show_suspicion: bool = True, **kwargs) -> gym.Env:
    """Sessão de cassino pronta para o SB3 (com FlattenObservation)."""
    return FlattenObservation(CasinoEnv(show_suspicion=show_suspicion, **kwargs))


def make_bettor(bet_for_count):
    """Política `estado -> ação` que aposta por `bet_for_count(true_count)` e joga a política ótima."""

    def act(state) -> int:
        player_sum, dealer_card, ace, can_double, count_index, phase = (int(x) for x in state[:6])
        if phase == BET_PHASE:
            return BETS.index(bet_for_count(count_index - MAX_TRUE_COUNT))
        return playing_policy()[(player_sum, dealer_card, ace, can_double)]

    return act


flat_bettor = make_bettor(lambda true_count: 1)
naive_counter = make_bettor(lambda true_count: {3: 2, 4: 4, 5: 8}.get(true_count, 1))
BETTORS = {"flat_bettor": flat_bettor, "naive_counter": naive_counter}


def run_session(env: CasinoEnv, act, seed: int | None = None) -> tuple[float, int, bool]:
    """Joga uma sessão no ambiente sem FlattenObservation. Devolve (lucro, mãos jogadas, expulso)."""
    obs, info = env.reset(seed=seed)
    profit, done = 0.0, False
    while not done:
        obs, _, terminated, truncated, info = env.step(act(obs))
        profit += info.get("game_reward", 0.0)
        done = terminated or truncated
    return profit, env.hands_played, info["caught"]
