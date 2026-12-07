import gymnasium as gym
from gymnasium.envs.registration import EnvSpec
from gymnasium.envs.toy_text.blackjack import (
    BlackjackEnv,
    cmp,
    draw_card,
    is_bust,
    is_natural,
    score,
    sum_hand,
    usable_ace,
)
from gymnasium.wrappers import FlattenObservation


def dealer_must_hit(hand) -> bool:
    """Regra H17: o dealer pede carta abaixo de 17 e também com 17 "soft"."""
    total = sum_hand(hand)
    return total < 17 or (total == 17 and bool(usable_ace(hand)))


class DealerH17Env(BlackjackEnv):
    """Blackjack em que o dealer também pede carta com 17 "soft" (H17)."""

    def __init__(self, render_mode: str | None = None, natural: bool = False, sab: bool = True):
        # sab=True por padrão, como o gym.make("Blackjack-v1") do original. O padrão da classe
        # BlackjackEnv é sab=False, que muda a regra do natural e o retorno em ~0,35 ponto.
        super().__init__(render_mode=render_mode, natural=natural, sab=sab)
        # Instanciado direto (sem gym.make), o ambiente não teria spec: o render sem render_mode
        # quebrava num assert e o Monitor gravava env_id "None".
        self.spec = EnvSpec(
            id="BlackjackDealerH17-v0",
            entry_point="blackjack.dealer_h17:DealerH17Env",
            kwargs={"render_mode": render_mode, "natural": natural, "sab": sab},
        )

    def step(self, action):
        assert self.action_space.contains(action)
        if action:  # pedir carta: igual ao original
            self.player.append(draw_card(self.np_random))
            if is_bust(self.player):
                terminated = True
                reward = -1.0
            else:
                terminated = False
                reward = 0.0
        else:  # parar: o dealer joga com a regra H17
            terminated = True
            while dealer_must_hit(self.dealer):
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

        if self.render_mode == "human":
            self.render()

        # Sem modelagem de recompensa: o resultado real é a própria recompensa.
        info = {"game_reward": reward} if terminated else {}
        return self._get_obs(), reward, terminated, False, info


def make_dealer_h17_env(**kwargs) -> gym.Env:
    """Blackjack com dealer H17, pronto para o SB3 (com FlattenObservation)."""
    return FlattenObservation(DealerH17Env(**kwargs))
