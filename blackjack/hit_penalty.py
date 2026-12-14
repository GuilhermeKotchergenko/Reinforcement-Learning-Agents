"""Blackjack em que cada pedido de carta soma uma penalidade à recompensa do agente."""

import gymnasium as gym
from gymnasium.wrappers import FlattenObservation

HIT = 1


class HitPenaltyWrapper(gym.Wrapper):
    """Wrapper que soma uma penalidade à recompensa sempre que o agente pede carta.

    A penalidade muda o objetivo do agente (e, portanto, a política ótima).
    No passo final, `info["game_reward"]` guarda a recompensa original do
    jogo, sem a penalidade: é isso que a avaliação mede.

    Attributes:
        penalty (float): Valor somado à recompensa em cada pedido de carta, em unidades de
            aposta. Não deve ser alterado depois da criação.
    """

    def __init__(self, env: gym.Env, penalty: float = -0.1):
        """Criar o wrapper à volta de um ambiente de Blackjack.

        Args:
            env (gym.Env): Ambiente a envolver. Unidade: sem unidade. Intervalo: um Blackjack
                com observação Tuple e ação 1 = pedir carta, ex. `gym.make("Blackjack-v1")`.
            penalty (float): Valor somado à recompensa sempre que o agente pede carta.
                Unidade: unidades de aposta. Intervalo: qualquer real; negativo penaliza.
        """
        super().__init__(env)
        self.penalty = penalty

    def step(self, action):
        """Avançar uma jogada e somar a penalidade à recompensa se a ação for pedir carta.

        A penalidade também se aplica ao pedido de carta que rebenta a mão. Quando o episódio
        acaba, `info["game_reward"]` recebe a recompensa do jogo antes da penalidade.

        Args:
            action (int): Ação do agente. Unidade: sem unidade. Intervalo: 0 (parar) ou
                1 (pedir carta).

        Returns:
            tuple: `(obs, reward, terminated, truncated, info)` do ambiente interior, com
                `reward` (float, unidades de aposta) já acrescida de `penalty` quando
                `action == 1`, e `info["game_reward"]` (float, unidades de aposta) no passo
                final.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            info["game_reward"] = reward
        if action == HIT:
            reward += self.penalty
        return obs, reward, terminated, truncated, info


def make_hit_penalty_env(penalty: float = -0.1, **kwargs) -> gym.Env:
    """Criar o Blackjack com penalidade por pedir carta, já pronto a usar no SB3.

    O wrapper fica por dentro do FlattenObservation, para que
    `env.env.observation_space` continue a ser o espaço Tuple original.

    Args:
        penalty (float): Valor somado à recompensa sempre que o agente pede carta.
            Unidade: unidades de aposta. Intervalo: qualquer real; negativo penaliza.
        **kwargs: Argumentos passados a `gym.make("Blackjack-v1")`, ex. `natural`, `sab`.

    Returns:
        gym.Env: Ambiente com `HitPenaltyWrapper` e `FlattenObservation` (observação
            one-hot de 45 posições).
    """
    env = HitPenaltyWrapper(gym.make("Blackjack-v1", **kwargs), penalty=penalty)
    return FlattenObservation(env)
