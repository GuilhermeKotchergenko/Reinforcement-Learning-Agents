"""Desafios para o modelo já treinado: o jogo muda sem aviso, com intensidade `p`.

Com `p = 0` cada desafio é idêntico ao original (`gym.make("Blackjack-v1")`), sorteio a sorteio:
nenhum número aleatório a mais é consumido.
"""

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
    """Blackjack original com ganchos no sorteio das cartas e no resultado da mão."""

    def __init__(self, p: float = 0.0, render_mode: str | None = None, natural: bool = False, sab: bool = True):
        # sab=True por padrão, como o gym.make("Blackjack-v1") do original.
        super().__init__(render_mode=render_mode, natural=natural, sab=sab)
        if not 0 <= p <= 1:
            raise ValueError(f"p must be between 0 and 1, got {p}")
        self.p = p

    def _draw(self) -> int:
        """Carta do jogador e da mão inicial."""
        return draw_card(self.np_random)

    def _draw_dealer(self) -> int:
        """Carta que o dealer pede depois que o jogador para."""
        return self._draw()

    def _outcome(self, reward: float) -> float:
        """Resultado da mão depois das regras do desafio."""
        return reward

    def step(self, action):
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
    """Com probabilidade `p`, cada carta que o dealer pede sai de duas: ele fica com a melhor para ele.

    "Melhor" é a que deixa a mão mais perto de 21 sem estourar (`score` vale 0 no estouro).
    A mão inicial não é alterada: o agente continua vendo a carta aberta de sempre.
    """

    def _draw_dealer(self) -> int:
        if self.p > 0 and self.np_random.random() < self.p:
            cards = [draw_card(self.np_random), draw_card(self.np_random)]
            return max(cards, key=lambda card: score(self.dealer + [card]))
        return draw_card(self.np_random)


class StackedDeckEnv(ChallengeEnv):
    """As cartas de valor 10 (10, J, Q, K) ficam `p` × 50% menos prováveis, para todos."""

    def _draw(self) -> int:
        if self.p == 0:
            return draw_card(self.np_random)
        weights = [1 - 0.5 * self.p if card == 10 else 1.0 for card in deck]
        total = sum(weights)
        return int(self.np_random.choice(deck, p=[w / total for w in weights]))

    def reset(self, seed: int | None = None, options: dict | None = None):
        obs, info = super().reset(seed=seed, options=options)
        if self.p > 0:  # refaz a mão inicial com o baralho viciado
            self.dealer = [self._draw(), self._draw()]
            self.player = [self._draw(), self._draw()]
            obs = self._get_obs()
        return obs, info


class PushLosesEnv(ChallengeEnv):
    """Com probabilidade `p`, um empate vira derrota (-1)."""

    def _outcome(self, reward: float) -> float:
        if reward == 0 and self.p > 0 and self.np_random.random() < self.p:
            return -1.0
        return reward


def _maker(cls):
    return lambda p, **kwargs: FlattenObservation(cls(p, **kwargs))


# Não entram em ENVS: desafios não são ambientes de treino.
CHALLENGES = {
    "cheating_dealer": _maker(CheatingDealerEnv),
    "stacked_deck": _maker(StackedDeckEnv),
    "push_loses": _maker(PushLosesEnv),
}
