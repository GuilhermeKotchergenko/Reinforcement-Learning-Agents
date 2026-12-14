"""Sessão de casino (Tarefa F): o agente aposta antes de cada mão e a casa vigia a contagem."""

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
    """Distribuir uma mão nova a partir do sapato, para começar a jogada.

    Tira as cartas pela ordem do original (duas do dealer, depois duas do jogador) e conta
    no Hi-Lo a carta aberta do dealer e as do jogador. A carta escondida do dealer só é
    contada quando é revelada, em `play_move`.

    Args:
        shoe (Shoe): Sapato de onde saem as cartas; a contagem corrida é atualizada.
            Unidade: sem unidade. Intervalo: sapato com pelo menos 4 cartas.

    Returns:
        tuple[list[int], list[int]]: (mão do jogador, mão do dealer), cada uma com 2 cartas
            de 1 (ás) a 10; a segunda carta do dealer é a escondida.
    """
    dealer = [shoe.draw(), shoe.draw()]
    player = [shoe.draw(), shoe.draw()]
    for card in (dealer[0], *player):
        shoe.reveal(card)
    return player, dealer


def play_move(shoe: Shoe, player: list[int], dealer: list[int], move: int) -> tuple[float, bool]:
    """Aplicar parar, pedir carta ou dobrar a uma mão e, se ela acabar, jogar a vez do dealer.

    Regras da Tarefa F: natural que ganha paga 1,5 (o `natural=True` do Gymnasium, com
    `sab=False`: natural contra 21 do dealer empata) e dobrar tira uma só carta e vale ×2.
    Ao parar ou dobrar sem estourar, o dealer revela a carta escondida e pede até ter 17 ou
    mais; se o jogador estourar, a carta escondida também é contada. Quem chama garante
    que dobrar só acontece na primeira decisão. Altera `player`, `dealer` e o sapato.

    Args:
        shoe (Shoe): Sapato de onde saem as cartas e onde se faz a contagem. Unidade: sem
            unidade. Intervalo: sapato com cartas suficientes para acabar a mão.
        player (list[int]): Mão do jogador; recebe as cartas pedidas. Unidade: cartas, de
            1 (ás) a 10. Intervalo: mão que ainda não estourou.
        dealer (list[int]): Mão do dealer, com a carta aberta em `dealer[0]` e a escondida
            em `dealer[1]`; recebe as cartas que o dealer pede. Unidade: cartas, de 1 (ás)
            a 10. Intervalo: pelo menos 2 cartas.
        move (int): STAND (0), HIT (1) ou DOUBLE (2). Unidade: sem unidade. Intervalo:
            {0, 1, 2}; outro valor é tratado como parar.

    Returns:
        tuple[float, bool]: (resultado, mão acabou). O resultado é por unidade apostada:
            0 se a mão continua; no fim, -1, 0, 1 ou 1,5 (natural), ou -2, 0 ou 2 ao dobrar.
            Intervalo: [-2, 2].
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
    """Devolver a política ótima (parar/pedir/dobrar) do baralho infinito com natural 3:2.

    É a política da Tarefa H, calculada uma só vez com
    `solve(allow_double=True, natural=True)` e guardada em cache.

    Returns:
        dict: `(soma do jogador, carta do dealer, ás usável, can_double) -> ação`, com a
            ação 0 = parar, 1 = pedir carta ou 2 = dobrar.
    """
    return solve(allow_double=True, natural=True)[0]


def playing_action(player: list[int], dealer: list[int]) -> int:
    """Escolher a jogada da política ótima para a mão atual.

    Args:
        player (list[int]): Mão do jogador. Unidade: cartas, de 1 (ás) a 10. Intervalo: pelo
            menos 2 cartas, sem estourar.
        dealer (list[int]): Mão do dealer; só conta a carta aberta `dealer[0]`. Unidade:
            cartas, de 1 (ás) a 10. Intervalo: pelo menos 1 carta.

    Returns:
        int: 0 = parar, 1 = pedir carta, 2 = dobrar (só com 2 cartas na mão).

    Raises:
        KeyError: Se a mão do jogador já tiver estourado (soma > 21).
    """
    return playing_policy()[(sum_hand(player), dealer[0], usable_ace(player), int(len(player) == 2))]


class CasinoEnv(gym.Env):
    """Sessão de casino: várias mãos seguidas no mesmo sapato, com natural 3:2 e double down.

    Um episódio é uma sessão. Cada mão tem duas fases com o mesmo `Discrete(6)`. Na fase de
    aposta a ação escolhe a aposta em `BETS` (0 = ficar de fora: a mão é jogada por outro
    jogador com a política ótima e o sapato avança). Na fase de jogo, `ação % 3` é parar,
    pedir carta ou dobrar; dobrar depois da primeira decisão conta como pedir carta.

    Observação: (soma do jogador, carta do dealer, ás usável, can_double, true_count + 5,
    fase, suspeita); sem `show_suspicion` o último campo desaparece. Na fase de aposta os
    quatro primeiros campos valem 0.

    A casa guarda as últimas `window` mãos (aposta, true count no momento da aposta),
    incluindo as de aposta 0. A partir de `min_hands` mãos, a probabilidade de expulsão por
    mão é `min(1, rate × max(0, corr − threshold))`. Expulsão: `terminated`; `max_hands`
    mãos: `truncated`.

    Attributes:
        show_suspicion (bool): Se a faixa de suspeita entra na observação. Não deve ser
            alterado depois da criação.
        n_decks (int): Número de baralhos do sapato. Não deve ser alterado depois da criação.
        penetration (float): Fração do sapato jogada antes de rebaralhar. Não deve ser
            alterado depois da criação.
        max_hands (int): Mãos por sessão até `truncated`. Não deve ser alterado depois da
            criação.
        window (int): Número de mãos recentes que a casa guarda. Não deve ser alterado
            depois da criação.
        min_hands (int): Mãos guardadas a partir das quais a casa calcula a correlação. Não
            deve ser alterado depois da criação.
        threshold (float): Correlação acima da qual há risco de expulsão. Não deve ser
            alterado depois da criação.
        rate (float): Probabilidade de expulsão por unidade de correlação acima de
            `threshold`. Não deve ser alterado depois da criação.
        caught_penalty (float): Valor, em unidades de aposta, subtraído à recompensa na mão
            da expulsão. Não deve ser alterado depois da criação.
        shoe (Shoe | None): Sapato em uso; None até ao primeiro `reset`. Atualizado por
            `reset`.
        history (deque[tuple[int, int]]): Últimas `window` mãos, como (aposta, true count no
            momento da aposta). Atualizado por `reset` e `_finish_hand`.
        hands_played (int): Mãos terminadas na sessão, incluindo as de aposta 0. Atualizado
            por `reset` e `_finish_hand`.
        phase (int): Fase atual, BET_PHASE (0) ou PLAY_PHASE (1). Atualizado por `reset`,
            `step` e `_finish_hand`.
        bet (int): Aposta da mão atual ou da última, em unidades de aposta (valor de
            `BETS`). Atualizado por `reset` e `step`.
        bet_count (int): True count, em [-5, 5], no momento da última aposta. Atualizado
            por `step`.
        corr (float): Correlação de Pearson entre as apostas e as true counts de `history`,
            em [-1, 1]; 0 com menos de `min_hands` mãos ou se as apostas ou as contagens
            forem todas iguais. Atualizado por `reset` e `_finish_hand`.
        caught (bool): Se o jogador foi expulso na última mão. Atualizado por `reset` e
            `_finish_hand`.
        player (list[int]): Mão do jogador, cartas de 1 (ás) a 10. Atualizado por `reset` e
            `step`.
        dealer (list[int]): Mão do dealer, cartas de 1 (ás) a 10. Atualizado por `reset` e
            `step`.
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
        """Criar a sessão de casino e definir o spec e os espaços de observação e de ação.

        O sapato só é criado no primeiro `reset`; é aí que `n_decks` e `penetration` são
        validados.

        Args:
            show_suspicion (bool): Se a faixa de suspeita entra na observação. Unidade: sem
                unidade. Intervalo: True ou False.
            n_decks (int): Número de baralhos do sapato. Unidade: baralhos de 52 cartas.
                Intervalo: inteiro ≥ 1.
            penetration (float): Fração do sapato jogada antes de rebaralhar. Unidade:
                fração do sapato. Intervalo: real em (0, 1].
            max_hands (int): Mãos por sessão até `truncated`. Unidade: mãos. Intervalo:
                inteiro ≥ 1.
            window (int): Número de mãos recentes que a casa guarda. Unidade: mãos.
                Intervalo: inteiro ≥ 2.
            min_hands (int): Mãos guardadas a partir das quais a casa calcula a correlação.
                Unidade: mãos. Intervalo: inteiro ≥ 2; acima de `window` a correlação nunca
                é calculada (fica 0).
            threshold (float): Correlação acima da qual há risco de expulsão. Unidade: sem
                unidade (coeficiente de correlação). Intervalo: qualquer real; útil em
                [-1, 1).
            rate (float): Probabilidade de expulsão por unidade de correlação acima de
                `threshold`. Unidade: probabilidade por mão. Intervalo: real ≥ 0; 0 desliga
                a expulsão.
            caught_penalty (float): Valor subtraído à recompensa na mão da expulsão.
                Unidade: unidades de aposta. Intervalo: qualquer real; positivo penaliza.

        Raises:
            ValueError: Se `max_hands` < 1, `window` < 2 ou `min_hands` < 2.
        """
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
        """Converter a correlação atual na faixa de suspeita que entra na observação.

        Returns:
            int: Faixa em [0, 4]: 0 abaixo de 0,2 (incluindo correlação negativa), e mais
                uma por cada limite de `SUSPICION_BANDS` (0,2; 0,4; 0,6; 0,8) atingido.
        """
        return int(np.digitize(self.corr, SUSPICION_BANDS))

    def _get_obs(self):
        """Devolver a observação atual; na fase de aposta os campos da mão valem 0.

        Returns:
            tuple[int, ...]: (soma do jogador, carta aberta do dealer, ás usável,
                can_double, true_count + 5 em [0, 10], fase 0 = aposta ou 1 = jogo) e, com
                `show_suspicion`, a faixa de suspeita em [0, 4].
        """
        hand = (0, 0, 0, 0)
        if self.phase == PLAY_PHASE:
            hand = (sum_hand(self.player), self.dealer[0], usable_ace(self.player), int(len(self.player) == 2))
        obs = (*hand, self.shoe.true_count + MAX_TRUE_COUNT, self.phase)
        return (*obs, self._suspicion_band()) if self.show_suspicion else obs

    def _info(self) -> dict:
        """Devolver o dicionário de info com a contagem, a vigilância e a aposta atuais.

        Returns:
            dict: `"true_count"` (int em [-5, 5]), `"suspicion"` (correlação, float em
                [-1, 1]), `"bet"` (aposta em unidades de aposta) e `"caught"` (bool).
        """
        return {"true_count": self.shoe.true_count, "suspicion": self.corr, "bet": self.bet, "caught": self.caught}

    def reset(self, seed: int | None = None, options: dict | None = None):
        """Começar uma sessão nova, com a vigilância a zero, no sapato da sessão anterior.

        O sapato persiste entre sessões: é criado no primeiro reset e sempre que vem uma
        `seed`, a partir do gerador novo; sem seed só é rebaralhado se `Shoe.needs_shuffle`
        o exigir. O histórico da casa, as mãos jogadas, a correlação e a expulsão voltam a
        zero e a sessão começa na fase de aposta.

        Args:
            seed (int | None): Semente do gerador aleatório. Unidade: sem unidade.
                Intervalo: inteiro ≥ 0, ou None para manter o gerador e o sapato atuais.
            options (dict | None): Ignorado; existe só pela interface do Gymnasium.
                Unidade: sem unidade. Intervalo: qualquer valor.

        Returns:
            tuple[tuple[int, ...], dict]: Observação inicial, na fase de aposta (ver
                `_get_obs`), e info (ver `_info`).

        Raises:
            ValueError: No reset que cria o sapato, se `n_decks` < 1 ou se `penetration`
                não estiver em (0, 1].
        """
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
        """Avançar a sessão um passo: escolher a aposta ou fazer uma jogada na mão atual.

        Na fase de aposta, a aposta é `BETS[action]` e as cartas são distribuídas. Com
        aposta 0, outro jogador joga a mão com a política ótima e ela fecha-se no mesmo
        passo; senão passa-se à fase de jogo. Na fase de jogo, `action % 3` é parar, pedir
        carta ou dobrar (dobrar com mais de 2 cartas conta como pedir). Quando a mão acaba,
        `_finish_hand` atualiza a vigilância.

        Args:
            action (int): Índice em `BETS` na fase de aposta; jogada (`action % 3`) na fase
                de jogo. Unidade: sem unidade. Intervalo: inteiro em [0, 5].

        Returns:
            tuple: (observação, recompensa, terminated, truncated, info). A recompensa é 0
                até a mão acabar; no fim é aposta × resultado (de -16 a 16 unidades de
                aposta), menos `caught_penalty` se houver expulsão. `terminated` indica
                expulsão e `truncated` que se chegou a `max_hands` mãos. No fim da mão,
                `info` traz também `"game_reward"`.

        Raises:
            AssertionError: Se `action` não pertencer ao espaço de ações (`Discrete(6)`).
        """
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
        """Fechar a mão: atualizar a vigilância, sortear a expulsão e preparar a próxima aposta.

        Regista (aposta, true count na aposta) no histórico, recalcula a correlação quando
        há pelo menos `min_hands` mãos e sorteia a expulsão com probabilidade
        `min(1, rate × max(0, corr − threshold))`. Se for preciso, rebaralha já aqui, para a
        fase de aposta ver a contagem do sapato novo.

        Args:
            game_reward (float): Resultado da mão para o jogador (aposta × resultado).
                Unidade: unidades de aposta. Intervalo: real em [-16, 16]; 0 quando o
                jogador fica de fora.

        Returns:
            tuple: (observação, recompensa, terminated, truncated, info). A recompensa é
                `game_reward` menos `caught_penalty` se houver expulsão; `terminated` é a
                expulsão; `truncated` é True ao chegar a `max_hands` mãos sem expulsão;
                `info` é o de `_info` mais `"game_reward"`.
        """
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
    """Criar a sessão de casino, já pronta a usar no SB3 (com FlattenObservation).

    Args:
        show_suspicion (bool): Se a faixa de suspeita entra na observação. Unidade: sem
            unidade. Intervalo: True ou False.
        **kwargs: Argumentos passados a `CasinoEnv`, ex. `max_hands`, `threshold`, `rate`,
            `caught_penalty`.

    Returns:
        gym.Env: `CasinoEnv` dentro de `FlattenObservation`: observação one-hot de 65
            posições com `show_suspicion=True`, ou de 60 sem ela.

    Raises:
        ValueError: Se `max_hands` < 1, `window` < 2 ou `min_hands` < 2.
    """
    return FlattenObservation(CasinoEnv(show_suspicion=show_suspicion, **kwargs))


def make_bettor(bet_for_count):
    """Criar uma política fixa que aposta segundo a true count e joga a política ótima.

    Na fase de aposta aposta `bet_for_count(true_count)`; na fase de jogo segue
    `playing_policy`. A política recebe a observação em tuplo, sem FlattenObservation.

    Args:
        bet_for_count (Callable[[int], int]): Função que recebe a true count (inteiro em
            [-5, 5]) e devolve a aposta. Unidade: unidades de aposta. Intervalo: tem de
            devolver um valor de `BETS` (0, 1, 2, 4, 6 ou 8).

    Returns:
        Callable[[tuple], int]: Política `estado -> ação` para `CasinoEnv` sem
            FlattenObservation.
    """

    def act(state) -> int:
        """Escolher a ação para um estado: o índice da aposta ou a jogada da política ótima.

        Args:
            state (tuple[int, ...]): Observação do `CasinoEnv` sem FlattenObservation; só
                os 6 primeiros campos são usados. Unidade: sem unidade. Intervalo:
                observação válida do ambiente.

        Returns:
            int: Índice em `BETS` na fase de aposta; 0 = parar, 1 = pedir carta ou
                2 = dobrar na fase de jogo.

        Raises:
            ValueError: Se `bet_for_count` devolver um valor que não está em `BETS`.
        """
        player_sum, dealer_card, ace, can_double, count_index, phase = (int(x) for x in state[:6])
        if phase == BET_PHASE:
            return BETS.index(bet_for_count(count_index - MAX_TRUE_COUNT))
        return playing_policy()[(player_sum, dealer_card, ace, can_double)]

    return act


flat_bettor = make_bettor(lambda true_count: 1)
naive_counter = make_bettor(lambda true_count: {3: 2, 4: 4, 5: 8}.get(true_count, 1))
BETTORS = {"flat_bettor": flat_bettor, "naive_counter": naive_counter}


def run_session(env: CasinoEnv, act, seed: int | None = None) -> tuple[float, int, bool]:
    """Jogar uma sessão inteira com uma política fixa, para medir o lucro e a expulsão.

    O lucro soma o `info["game_reward"]` de cada mão, sem `caught_penalty`.

    Args:
        env (CasinoEnv): Ambiente sem FlattenObservation. Unidade: sem unidade. Intervalo:
            qualquer `CasinoEnv`.
        act (Callable[[tuple], int]): Política `estado -> ação`, ex. de `make_bettor`.
            Unidade: sem unidade. Intervalo: tem de devolver ações inteiras em [0, 5].
        seed (int | None): Semente passada a `env.reset`. Unidade: sem unidade. Intervalo:
            inteiro ≥ 0, ou None para continuar o gerador e o sapato atuais.

    Returns:
        tuple[float, int, bool]: (lucro em unidades de aposta, mãos jogadas em
            [1, `max_hands`], se foi expulso).
    """
    obs, info = env.reset(seed=seed)
    profit, done = 0.0, False
    while not done:
        obs, _, terminated, truncated, info = env.step(act(obs))
        profit += info.get("game_reward", 0.0)
        done = terminated or truncated
    return profit, env.hands_played, info["caught"]
