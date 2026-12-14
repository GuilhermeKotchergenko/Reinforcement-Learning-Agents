"""Blackjack com a regra H17, em que o dealer também pede carta com 17 "soft"."""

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
    """Indicar se o dealer tem de pedir carta pela regra H17: abaixo de 17 e também com 17 "soft".

    Args:
        hand (list[int]): Cartas do dealer, com o ás a valer 1 e as figuras 10. Unidade: pontos
            de carta. Intervalo: lista não vazia de inteiros de 1 a 10.

    Returns:
        bool: True se a soma for menor que 17, ou igual a 17 com um ás a contar como 11.
    """
    total = sum_hand(hand)
    return total < 17 or (total == 17 and bool(usable_ace(hand)))


class DealerH17Env(BlackjackEnv):
    """Blackjack em que o dealer também pede carta com 17 "soft" (H17).

    Só muda a jogada do dealer quando o jogador para; o resto é igual ao `BlackjackEnv` do
    Gymnasium. No passo final, `info["game_reward"]` repete a recompensa.
    """

    def __init__(self, render_mode: str | None = None, natural: bool = False, sab: bool = True):
        """Criar o ambiente H17 e dar-lhe um `spec` próprio (`BlackjackDealerH17-v0`).

        Args:
            render_mode (str | None): Modo de desenho. Unidade: sem unidade. Intervalo: None,
                "human" ou "rgb_array".
            natural (bool): Se True e `sab` for False, um natural que ganha paga 1,5 em vez
                de 1. Unidade: sem unidade. Intervalo: True ou False.
            sab (bool): Regras de Sutton & Barto: um natural do jogador ganha 1 se o dealer
                não tiver também natural, e `natural` é ignorado. Unidade: sem unidade.
                Intervalo: True ou False.
        """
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
        """Avançar uma jogada: pedir carta como no original, ou parar e o dealer jogar com H17.

        Args:
            action (int): Ação do jogador. Unidade: sem unidade. Intervalo: 0 (parar) ou
                1 (pedir carta).

        Returns:
            tuple: `(obs, reward, terminated, truncated, info)`, em que `obs` é
                `(soma do jogador, carta visível do dealer, ás usável)`, `reward` (float) está
                em unidades de aposta (-1, 0, 1 ou 1,5), `truncated` é sempre False e `info`
                tem `game_reward` (igual a `reward`) só quando o episódio acaba.

        Raises:
            AssertionError: Se `action` não pertencer a `action_space` (não for 0 nem 1).
        """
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
    """Criar o Blackjack com dealer H17, já pronto a usar no SB3.

    Args:
        **kwargs: Argumentos passados a `DealerH17Env`: `render_mode`, `natural` e `sab`.

    Returns:
        gym.Env: `DealerH17Env` dentro de `FlattenObservation` (observação one-hot de
            45 posições).
    """
    return FlattenObservation(DealerH17Env(**kwargs))
