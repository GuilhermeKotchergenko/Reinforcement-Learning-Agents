"""Criar o Blackjack com a ação extra de dobrar a aposta (double down), pronto a treinar no SB3."""

from contextlib import contextmanager

import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec
from gymnasium.envs.toy_text.blackjack import (
    BlackjackEnv,
    cmp,
    draw_card,
    is_bust,
    is_natural,
    score,
    sum_hand,
)
from gymnasium.wrappers import FlattenObservation

STAND, HIT, DOUBLE = 0, 1, 2


class DoubleDownEnv(BlackjackEnv):
    """Blackjack com a ação extra de dobrar a aposta (double down).

    Ações: 0 = parar, 1 = pedir carta, 2 = dobrar.
    Observação: (soma do jogador, carta aberta do dealer, ás usável, can_double).
    Dobrar só vale na primeira decisão; depois disso a ação 2 conta como pedir carta.

    Attributes:
        can_double (bool): Se o jogador ainda pode dobrar (True só antes da primeira ação da
            mão). Atualizado por `reset` (passa a True) e por `step` (passa a False ao pedir
            carta ou dobrar).
        spec (EnvSpec): Especificação "BlackjackDoubleDown-v0" com os argumentos da criação.
            Não deve ser alterado depois da criação.
        action_space (spaces.Discrete): `Discrete(3)` (parar, pedir carta, dobrar). Não deve
            ser alterado depois da criação.
        observation_space (spaces.Tuple): `Tuple(Discrete(32), Discrete(11), Discrete(2),
            Discrete(2))`. Não deve ser alterado depois da criação.
    """

    def __init__(self, render_mode: str | None = None, natural: bool = False, sab: bool = True):
        """Criar o ambiente com 3 ações, observação de 4 campos e uma `spec` própria.

        Args:
            render_mode (str | None): Modo de desenho passado ao `BlackjackEnv`. Unidade: sem
                unidade. Intervalo: None, "human" ou "rgb_array".
            natural (bool): Se True, um natural vencedor paga 1,5 unidades de aposta; só tem efeito
                com `sab=False`. Unidade: sem unidade. Intervalo: True ou False.
            sab (bool): Se True (por omissão, como no `gym.make("Blackjack-v1")`), segue as regras
                de Sutton e Barto: o natural ganha +1, salvo se o dealer também tiver natural, e
                `natural` é ignorado. Unidade: sem unidade. Intervalo: True ou False.
        """
        # sab=True por padrão, como o gym.make("Blackjack-v1") do original. O padrão da classe
        # BlackjackEnv é sab=False, que muda a regra do natural e o retorno em ~0,35 ponto.
        super().__init__(render_mode=render_mode, natural=natural, sab=sab)
        # Instanciado direto (sem gym.make), o ambiente não teria spec: o render sem render_mode
        # quebrava num assert e o Monitor gravava env_id "None".
        self.spec = EnvSpec(
            id="BlackjackDoubleDown-v0",
            entry_point="blackjack.double_down:DoubleDownEnv",
            kwargs={"render_mode": render_mode, "natural": natural, "sab": sab},
        )
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Tuple(
            (
                spaces.Discrete(32),
                spaces.Discrete(11),
                spaces.Discrete(2),
                spaces.Discrete(2),
            )
        )
        self.can_double = True
        self._base_obs_only = False

    @contextmanager
    def _three_field_obs(self):
        """Fazer `_get_obs` devolver só os 3 campos originais enquanto corre código da classe base.

        O `reset` e o `render` do `BlackjackEnv` desempacotam a observação em 3 campos.
        Guarda o valor anterior e repõe-no à saída, porque o `render` é chamado de dentro do
        `reset`.

        Yields:
            None: Nada; dentro do bloco `with`, `_get_obs` devolve 3 campos.
        """
        previous = self._base_obs_only
        self._base_obs_only = True
        try:
            yield
        finally:
            self._base_obs_only = previous

    def _get_obs(self):
        """Devolver a observação atual, com `can_double` acrescentado à do `BlackjackEnv`.

        Returns:
            tuple[int, ...]: (soma do jogador em pontos, carta aberta do dealer em [1, 10],
                ás usável 0/1, can_double 0/1); dentro de `_three_field_obs`, só os 3 primeiros
                campos.
        """
        base_obs = super()._get_obs()
        if self._base_obs_only:
            return base_obs
        return (*base_obs, int(self.can_double))

    def reset(self, seed: int | None = None, options: dict | None = None):
        """Recomeçar a mão: repor `can_double` a True e dar as cartas com o reset do original.

        Args:
            seed (int | None): Semente do gerador aleatório; None não volta a semear. Unidade:
                sem unidade. Intervalo: inteiro não negativo ou None.
            options (dict | None): Passado ao `reset` do `BlackjackEnv`, que o ignora. Unidade:
                sem unidade. Intervalo: qualquer dicionário ou None.

        Returns:
            tuple: `(obs, info)`, em que `obs` é a observação de 4 campos (com can_double = 1) e
                `info` é sempre `{}`.
        """
        self.can_double = True
        with self._three_field_obs():
            super().reset(seed=seed, options=options)
        return self._get_obs(), {}

    def render(self):
        """Desenhar a mesa com o `render` do `BlackjackEnv`, que só lê a observação de 3 campos.

        Returns:
            numpy.ndarray | None: Imagem RGB (376 × 384 × 3) com `render_mode="rgb_array"`;
                None com "human" ou sem `render_mode` (neste caso só emite um aviso).

        Raises:
            DependencyNotInstalled: Se houver `render_mode` e o pygame não estiver instalado.
        """
        with self._three_field_obs():
            return super().render()

    def _play_dealer_and_score(self) -> float:
        """Jogar a mão do dealer até 17 e devolver a recompensa simples (regras do original).

        Returns:
            float: Resultado da mão com aposta simples. Unidade: unidades de aposta.
                Intervalo: -1, 0, 1 ou 1,5 (1,5 só com `sab=False` e `natural=True`).
        """
        while sum_hand(self.dealer) < 17:
            self.dealer.append(draw_card(self.np_random))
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
        return reward

    def step(self, action):
        """Avançar uma decisão do jogador: parar, pedir carta ou dobrar a aposta.

        Dobrar dá exatamente uma carta ao jogador, faz o dealer jogar e duplica o resultado.
        Se `can_double` for False, a ação 2 é tratada como pedir carta (o SB3 não tem máscara
        de ações).

        Args:
            action (int): 0 = parar, 1 = pedir carta, 2 = dobrar. Unidade: sem unidade.
                Intervalo: inteiro em [0, 2].

        Returns:
            tuple: `(obs, reward, terminated, truncated, info)`, em que `obs` é a observação de
                4 campos; `reward` está em unidades de aposta (pedir: 0 ou -1; parar: -1, 0, 1
                ou 1,5; dobrar: -2, 0 ou 2); `truncated` é sempre False; `info` é
                `{"game_reward": reward}` quando a mão termina e `{}` caso contrário.

        Raises:
            AssertionError: Se `action` não pertencer a `action_space` (0, 1 ou 2).
        """
        assert self.action_space.contains(action)
        if action == DOUBLE and not self.can_double:
            action = HIT  # ação inválida: o SB3 não tem máscara, então vira "pedir"

        if action == DOUBLE:
            # Exatamente uma carta, depois o dealer joga; a aposta vale o dobro.
            self.player.append(draw_card(self.np_random))
            self.can_double = False
            terminated = True
            if is_bust(self.player):
                reward = -2.0
            else:
                reward = 2.0 * self._play_dealer_and_score()
        elif action == HIT:
            self.player.append(draw_card(self.np_random))
            self.can_double = False
            if is_bust(self.player):
                terminated, reward = True, -1.0
            else:
                terminated, reward = False, 0.0
        else:
            terminated = True
            reward = self._play_dealer_and_score()

        if self.render_mode == "human":
            self.render()

        # O ×2 é dinheiro de verdade: o resultado real é a própria recompensa.
        info = {"game_reward": reward} if terminated else {}
        return self._get_obs(), reward, terminated, False, info


def make_double_down_env(**kwargs) -> gym.Env:
    """Criar o Blackjack com double down já pronto a usar no SB3.

    Args:
        **kwargs: Argumentos passados a `DoubleDownEnv` (`render_mode`, `natural`, `sab`).

    Returns:
        gym.Env: `DoubleDownEnv` dentro de `FlattenObservation` (observação one-hot de 47
            posições: 32 + 11 + 2 + 2).
    """
    return FlattenObservation(DoubleDownEnv(**kwargs))
