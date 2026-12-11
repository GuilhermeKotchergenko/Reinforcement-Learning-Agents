"""Política ótima do Blackjack com baralho infinito, por programação dinâmica."""

from collections import defaultdict
from functools import lru_cache

# baralho infinito: 1 = ás, 2-9, e quatro cartas que valem 10
CARD_PROBS = {card: (4 if card == 10 else 1) / 13 for card in range(1, 11)}
# chance de a carta escondida completar um natural do dealer, por carta aberta
DEALER_NATURAL = {card: CARD_PROBS[11 - card] if card in (1, 10) else 0.0 for card in range(1, 11)}


def _add(total, ace, card):
    """Soma uma carta à mão. `total` já conta o ás usável como 11; devolve (total, ás usável)."""
    raw = total - 10 * ace + card
    if (ace or card == 1) and raw + 10 <= 21:
        return raw + 10, 1
    return raw, 0


@lru_cache(maxsize=None)
def dealer_distribution(card, hits_soft_17=False):
    """Probabilidade de cada total final do dealer (0 = estourou), dada a carta aberta."""

    @lru_cache(maxsize=None)
    def dist(total, ace):
        if total > 21:
            return {0: 1.0}
        if total > 17 or (total == 17 and not (hits_soft_17 and ace)):
            return {total: 1.0}
        out = defaultdict(float)
        for c, pc in CARD_PROBS.items():
            for final, pf in dist(*_add(total, ace, c)).items():
                out[final] += pc * pf
        return dict(out)

    return dist(*_add(0, 0, card))


@lru_cache(maxsize=None)
def solve(hit_penalty=0.0, dealer_hits_soft_17=False, allow_double=False, natural=False, gamma=1.0):
    """Devolve (política, valor esperado do jogo).

    A política é um dicionário `(soma, carta do dealer, ás usável, can_double) -> ação`
    (0 = parar, 1 = pedir carta, 2 = dobrar). `can_double = 1` é a primeira decisão
    da mão (2 cartas); sem `allow_double` as duas entradas só diferem se `natural` mudar algo.
    """
    policy, value = {}, 0.0
    for dealer in range(1, 11):
        final = dealer_distribution(dealer, dealer_hits_soft_17)

        def stand(total, win=1.0):
            return sum(p * (win if total > d else -float(total < d)) for d, p in final.items())

        def draw(total, ace, after):
            """Valor esperado de receber uma carta; `after` avalia a mão se não estourar."""
            out = 0.0
            for card, p in CARD_PROBS.items():
                new_total, new_ace = _add(total, ace, card)
                out += p * (after(new_total, new_ace) if new_total <= 21 else -1.0)
            return out

        @lru_cache(maxsize=None)
        def best(total, ace):
            """(valor, ação) depois da primeira decisão: só parar ou pedir carta."""
            # em empate exato fica com a primeira opção (parar)
            return max((stand(total), 0), (hit(total, ace), 1), key=lambda option: option[0])

        def hit(total, ace):
            return hit_penalty + draw(total, ace, lambda t, a: gamma * best(t, a)[0])

        def first(total, ace):
            """(valor, ação) na primeira decisão: o natural tem regra própria e dobrar é permitido."""
            if (total, ace) != (21, 1):
                stand_value = stand(total)
            elif natural:
                # sab=False com 3:2: natural contra 21 de qualquer tipo do dealer empata
                stand_value = stand(total, 1.5)
            else:
                # sab=True (o original): natural ganha +1, a menos que o dealer também tenha natural
                stand_value = 1.0 - DEALER_NATURAL[dealer]
            options = [(stand_value, 0), (hit(total, ace), 1)]
            if allow_double:
                options.append((2 * draw(total, ace, lambda t, a: stand(t)), 2))
            return max(options, key=lambda option: option[0])

        for ace in (0, 1):
            for total in range(12 if ace else 4, 22):
                policy[(total, dealer, ace, 0)] = best(total, ace)[1]
                policy[(total, dealer, ace, 1)] = first(total, ace)[1]

        for c1, p1 in CARD_PROBS.items():
            for c2, p2 in CARD_PROBS.items():
                hand = _add(*_add(0, 0, c1), c2)
                value += CARD_PROBS[dealer] * p1 * p2 * first(*hand)[0]
    return policy, value


# argumentos de `solve` para cada ambiente de ENVS que tem solução exata (baralho infinito)
OPTIMAL = {
    "original": {},
    "hit_penalty": {"hit_penalty": -0.1},
    "dealer_h17": {"dealer_hits_soft_17": True},
    "double_down": {"allow_double": True},
}
