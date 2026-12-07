import gymnasium as gym
from gymnasium.wrappers import FlattenObservation

HIT = 1


class HitPenaltyWrapper(gym.Wrapper):
    """Soma uma penalidade à recompensa sempre que o agente pede carta.

    A penalidade muda o objetivo do agente (e, portanto, a política ótima).
    No passo final, `info["game_reward"]` guarda a recompensa original do
    jogo, sem a penalidade: é isso que a avaliação mede.
    """

    def __init__(self, env: gym.Env, penalty: float = -0.1):
        super().__init__(env)
        self.penalty = penalty

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            info["game_reward"] = reward
        if action == HIT:
            reward += self.penalty
        return obs, reward, terminated, truncated, info


def make_hit_penalty_env(penalty: float = -0.1, **kwargs) -> gym.Env:
    """Blackjack com penalidade por pedir carta, pronto para o SB3.

    O wrapper fica por dentro do FlattenObservation, para que
    `env.env.observation_space` continue sendo o espaço Tuple original.
    """
    env = HitPenaltyWrapper(gym.make("Blackjack-v1", **kwargs), penalty=penalty)
    return FlattenObservation(env)
