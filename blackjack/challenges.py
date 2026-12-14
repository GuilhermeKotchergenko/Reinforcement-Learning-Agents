"""Desafios que mudam as regras do Blackjack com intensidade `p`, para testar modelos treinados."""

import gymnasium as gym
from gymnasium.envs.toy_text.blackjack import (
    BlackjackEnv,
    cmp,
    deck,
    draw_card,
    is_bust,
    is_natural,
    score,
    sum_hand,
)
from gymnasium.wrappers import FlattenObservation


class ChallengeEnv(BlackjackEnv):
    """Blackjack original com ganchos no sorteio das cartas e no resultado da mão.

    As subclasses mudam o jogo sem aviso ao agente, sobrepondo `_draw`, `_draw_dealer` ou
    `_outcome`. Com `p = 0` as cartas e as recompensas são as mesmas do `BlackjackEnv` original
    com a mesma seed, sorteio a sorteio: nenhum número aleatório a mais é consumido.

    Attributes:
        p (float): Intensidade do desafio, em [0, 1]; o significado depende da subclasse.
            Não deve ser alterado depois da criação.
    """

    def __init__(self, p: float = 0.0, render_mode: str | None = None, natural: bool = False, sab: bool = True):
        """Criar o ambiente de desafio com intensidade `p` e as regras do Blackjack original.

        Args:
            p (float): Intensidade do desafio (probabilidade ou fração, conforme a subclasse).
                Unidade: sem unidade. Intervalo: real em [0, 1]; 0 deixa o jogo igual ao original.
            render_mode (str | None): Modo de desenho passado ao `BlackjackEnv`. Unidade: sem
                unidade. Intervalo: None, "human" ou "rgb_array".
            natural (bool): Se True, um natural vencedor paga 1,5 unidades de aposta; só tem efeito
                com `sab=False`. Unidade: sem unidade. Intervalo: True ou False.
            sab (bool): Se True (por omissão, como no `gym.make("Blackjack-v1")`), segue as regras
                de Sutton e Barto: o natural ganha +1, salvo se o dealer também tiver natural, e
                `natural` é ignorado. Unidade: sem unidade. Intervalo: True ou False.

        Raises:
            ValueError: Se `p` estiver fora de [0, 1] (ou for NaN).
        """
        # sab=True por padrão, como o gym.make("Blackjack-v1") do original.
        super().__init__(render_mode=render_mode, natural=natural, sab=sab)
        if not 0 <= p <= 1:
            raise ValueError(f"p must be between 0 and 1, got {p}")
        self.p = p

    def _draw(self) -> int:
        """Sortear uma carta do baralho infinito, para o jogador e (por omissão) para o dealer.

        Usado quando o jogador pede carta e, através de `_draw_dealer`, quando o dealer joga.
        A mão inicial vem do `reset` do `BlackjackEnv`, exceto no `StackedDeckEnv`.

        Returns:
            int: Valor da carta. Unidade: pontos. Intervalo: inteiro em [1, 10] (1 = ás).
        """
        return draw_card(self.np_random)

    def _draw_dealer(self) -> int:
        """Sortear a carta que o dealer pede depois de o jogador parar; por omissão usa `_draw`.

        Returns:
            int: Valor da carta. Unidade: pontos. Intervalo: inteiro em [1, 10] (1 = ás).
        """
        return self._draw()

    def _outcome(self, reward: float) -> float:
        """Aplicar as regras do desafio ao resultado de uma mão em que o jogador parou.

        Por omissão devolve o resultado sem alterações.

        Args:
            reward (float): Resultado da mão pelas regras do original. Unidade: unidades de
                aposta. Intervalo: -1, 0, 1 ou 1,5.

        Returns:
            float: Resultado final da mão. Unidade: unidades de aposta.
        """
        return reward

    def step(self, action):
        """Avançar uma decisão do jogador, usando os ganchos do desafio para cartas e resultado.

        Pedir carta usa `_draw`; parar faz o dealer pedir com `_draw_dealer` até ter 17 ou mais e
        passa o resultado por `_outcome`.

        Args:
            action (int): Ação do jogador: 0 = parar, 1 = pedir carta. Unidade: sem unidade.
                Intervalo: 0 ou 1.

        Returns:
            tuple: `(obs, reward, terminated, truncated, info)`, em que `obs` é
                (soma do jogador, carta aberta do dealer em [1, 10], ás usável 0/1); `reward`
                está em unidades de aposta (0 ou -1 ao pedir carta; ao parar, o valor devolvido
                por `_outcome`); `truncated` é sempre False; `info` é `{"game_reward": reward}`
                quando a mão termina e `{}` caso contrário.

        Raises:
            AssertionError: Se `action` não pertencer a `action_space` (0 ou 1).
        """
        assert self.action_space.contains(action)
        if action:  # pedir carta
            self.player.append(self._draw())
            terminated = is_bust(self.player)
            reward = -1.0 if terminated else 0.0
        else:  # parar: o dealer joga até 17
            terminated = True
            while sum_hand(self.dealer) < 17:
                self.dealer.append(self._draw_dealer())
            reward = cmp(score(self.player), score(self.dealer))
            if self.sab and is_natural(self.player) and not is_natural(self.dealer):
                reward = 1.0
            elif not self.sab and self.natural and is_natural(self.player) and reward == 1.0:
                reward = 1.5
            reward = self._outcome(reward)

        if self.render_mode == "human":
            self.render()

        info = {"game_reward": reward} if terminated else {}
        return self._get_obs(), reward, terminated, False, info


class CheatingDealerEnv(ChallengeEnv):
    """Com probabilidade `p`, cada carta que o dealer pede sai de duas e ele fica com a melhor.

    "Melhor" é a que dá maior `score` à mão do dealer, ou seja, a que a deixa mais perto de 21
    sem estourar (`score` vale 0 no estouro); em empate fica a primeira. A mão inicial não é
    alterada: o agente continua a ver a carta aberta de sempre.
    """

    def _draw_dealer(self) -> int:
        """Sortear a carta do dealer, que com probabilidade `p` escolhe a melhor de duas.

        Returns:
            int: Valor da carta. Unidade: pontos. Intervalo: inteiro em [1, 10] (1 = ás).
        """
        if self.p > 0 and self.np_random.random() < self.p:
            cards = [draw_card(self.np_random), draw_card(self.np_random)]
            return max(cards, key=lambda card: score(self.dealer + [card]))
        return draw_card(self.np_random)


class StackedDeckEnv(ChallengeEnv):
    """Baralho viciado: as cartas de valor 10 (10, J, Q, K) saem menos, para todos.

    O peso de cada carta de valor 10 no sorteio passa de 1 para `1 - 0.5 * p`; as outras mantêm
    peso 1. Com `p = 1` a probabilidade de sair uma carta de valor 10 desce de 4/13 para 2/11.
    """

    def _draw(self) -> int:
        """Sortear uma carta com o baralho viciado (o mesmo para o jogador e para o dealer).

        Returns:
            int: Valor da carta. Unidade: pontos. Intervalo: inteiro em [1, 10] (1 = ás).
        """
        if self.p == 0:
            return draw_card(self.np_random)
        weights = [1 - 0.5 * self.p if card == 10 else 1.0 for card in deck]
        total = sum(weights)
        return int(self.np_random.choice(deck, p=[w / total for w in weights]))

    def reset(self, seed: int | None = None, options: dict | None = None):
        """Recomeçar a mão e, com `p > 0`, voltar a dar as quatro cartas com o baralho viciado.

        O `reset` do `BlackjackEnv` corre primeiro (e sorteia uma mão normal); com `p > 0` essa
        mão é descartada e substituída por cartas de `_draw`.

        Args:
            seed (int | None): Semente do gerador aleatório; None não volta a semear. Unidade:
                sem unidade. Intervalo: inteiro não negativo ou None.
            options (dict | None): Passado ao `reset` do `BlackjackEnv`, que o ignora. Unidade:
                sem unidade. Intervalo: qualquer dicionário ou None.

        Returns:
            tuple: `(obs, info)`, em que `obs` é (soma do jogador, carta aberta do dealer em
                [1, 10], ás usável 0/1) da mão final e `info` é o dicionário do reset original.
        """
        obs, info = super().reset(seed=seed, options=options)
        if self.p > 0:  # refaz a mão inicial com o baralho viciado
            self.dealer = [self._draw(), self._draw()]
            self.player = [self._draw(), self._draw()]
            obs = self._get_obs()
        return obs, info


class PushLosesEnv(ChallengeEnv):
    """Com probabilidade `p`, um empate passa a derrota (-1)."""

    def _outcome(self, reward: float) -> float:
        """Transformar um empate em derrota com probabilidade `p`; o resto fica igual.

        Args:
            reward (float): Resultado da mão pelas regras do original. Unidade: unidades de
                aposta. Intervalo: -1, 0, 1 ou 1,5.

        Returns:
            float: -1.0 se o empate passar a derrota; caso contrário, `reward`. Unidade:
                unidades de aposta.
        """
        if reward == 0 and self.p > 0 and self.np_random.random() < self.p:
            return -1.0
        return reward


def _maker(cls):
    """Devolver uma fábrica que cria o desafio `cls` já pronto a usar no SB3.

    Args:
        cls (type[ChallengeEnv]): Classe do desafio a instanciar. Unidade: sem unidade.
            Intervalo: subclasse de `ChallengeEnv`.

    Returns:
        Callable[..., FlattenObservation]: Função `(p, **kwargs)` que cria `cls(p, **kwargs)`
            dentro de `FlattenObservation` (observação one-hot de 45 posições); lança
            ValueError se `p` estiver fora de [0, 1].
    """
    return lambda p, **kwargs: FlattenObservation(cls(p, **kwargs))


# Não entram em ENVS: desafios não são ambientes de treino.
CHALLENGES = {
    "cheating_dealer": _maker(CheatingDealerEnv),
    "stacked_deck": _maker(StackedDeckEnv),
    "push_loses": _maker(PushLosesEnv),
}
