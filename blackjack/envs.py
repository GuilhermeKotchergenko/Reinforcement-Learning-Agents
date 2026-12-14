"""Reúne em `ENVS` as funções que criam cada ambiente de Blackjack já pronto a usar no SB3."""
import gymnasium as gym
from gymnasium.wrappers import FlattenObservation
from blackjack.hit_penalty import make_hit_penalty_env
from blackjack.dealer_h17 import make_dealer_h17_env
from blackjack.double_down import make_double_down_env
from blackjack.card_counting import make_card_counting_env
from blackjack.casino import make_casino_env


def make_env(**kwargs) -> gym.Env:
    """Criar o Blackjack-v1 original, já pronto a usar no SB3.

    O SB3 não aceita a observação Tuple (soma, carta do dealer, ás usável), por isso
    é achatada num vetor one-hot com `FlattenObservation`.

    Args:
        **kwargs: Argumentos passados a `gym.make("Blackjack-v1")`, ex. `natural`, `sab`,
            `render_mode`.

    Returns:
        gym.Env: Ambiente com `FlattenObservation` (observação one-hot de 45 posições:
            32 da soma, 11 da carta do dealer e 2 do ás usável) e ações 0 (parar) e
            1 (pedir carta).
    """
    return FlattenObservation(gym.make("Blackjack-v1", **kwargs))


# Cada customização registra aqui: nome -> função que cria o env já pronto para o SB3.
# Uma entrada por linha, para que o merge entre tarefas seja só "ficar com as duas linhas".
ENVS = {
    "original": make_env,
    "hit_penalty": make_hit_penalty_env,
    "dealer_h17": make_dealer_h17_env,
    "double_down": make_double_down_env,
    "finite_deck": lambda **kw: make_card_counting_env(show_count=False, **kw),
    "card_counting": make_card_counting_env,
    "casino": make_casino_env,
    "casino_hidden": lambda **kw: make_casino_env(show_suspicion=False, **kw),
    "casino_unwatched": lambda **kw: make_casino_env(rate=0.0, **kw),
}
