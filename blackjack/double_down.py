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
    Observação: (soma do jogador, carta do dealer, ás usável, can_double).
    Dobrar só vale na primeira decisão; depois disso a ação 2 conta como pedir carta.
    """

    def __init__(self, render_mode: str | None = None, natural: bool = False, sab: bool = True):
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
        """Faz _get_obs devolver os 3 campos originais enquanto o código da classe base roda.

        O reset e o render do BlackjackEnv desempacotam a observação em 3 campos.
        Guarda o valor anterior porque o render é chamado de dentro do reset.
        """
        previous = self._base_obs_only
        self._base_obs_only = True
        try:
            yield
        finally:
            self._base_obs_only = previous

    def _get_obs(self):
        base_obs = super()._get_obs()
        if self._base_obs_only:
            return base_obs
        return (*base_obs, int(self.can_double))

    def reset(self, seed: int | None = None, options: dict | None = None):
        self.can_double = True
        with self._three_field_obs():
            super().reset(seed=seed, options=options)
        return self._get_obs(), {}

    def render(self):
        with self._three_field_obs():
            return super().render()

    def _play_dealer_and_score(self) -> float:
        """Dealer joga até 17 e devolve a recompensa simples (regras do original)."""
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
    """Blackjack com double down, pronto para o SB3 (vetor de 47 posições)."""
    return FlattenObservation(DoubleDownEnv(**kwargs))
