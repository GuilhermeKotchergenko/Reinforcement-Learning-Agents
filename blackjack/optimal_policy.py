"""Calcular a política ótima do Blackjack com baralho infinito, por programação dinâmica."""

from collections import defaultdict
from functools import lru_cache

# baralho infinito: 1 = ás, 2-9, e quatro cartas que valem 10
CARD_PROBS = {card: (4 if card == 10 else 1) / 13 for card in range(1, 11)}
# chance de a carta escondida completar um natural do dealer, por carta aberta
DEALER_NATURAL = {card: CARD_PROBS[11 - card] if card in (1, 10) else 0.0 for card in range(1, 11)}


def _add(total, ace, card):
    """Somar uma carta à mão, contando um ás como 11 sempre que isso não passe de 21.

    Args:
        total (int): Total atual da mão, já com o ás usável contado como 11. Unidade: pontos da
            mão. Intervalo: inteiro em [0, 21] (0 = mão vazia).
        ace (int): 1 se a mão tem um ás usável (contado como 11), 0 caso contrário. Unidade:
            sem unidade. Intervalo: 0 ou 1.
        card (int): Valor da carta recebida. Unidade: pontos. Intervalo: inteiro em [1, 10]
            (1 = ás).

    Returns:
        tuple[int, int]: (novo total, ás usável 0/1). O novo total pode passar de 21 (estouro).
    """
    raw = total - 10 * ace + card
    if (ace or card == 1) and raw + 10 <= 21:
        return raw + 10, 1
    return raw, 0


@lru_cache(maxsize=None)
def dealer_distribution(card, hits_soft_17=False):
    """Calcular a probabilidade de cada total final do dealer, dada a carta aberta.

    A carta escondida é sorteada como qualquer outra (sem espreitar o natural), por isso um
    natural do dealer conta como 21. O resultado fica em cache (`lru_cache`): não alterar o
    dicionário devolvido.

    Args:
        card (int): Carta aberta do dealer. Unidade: pontos. Intervalo: inteiro em [1, 10]
            (1 = ás).
        hits_soft_17 (bool): Se True, o dealer pede carta com 17 macio (com ás usável); se
            False, para em qualquer 17. Unidade: sem unidade. Intervalo: True ou False.

    Returns:
        dict[int, float]: Total final -> probabilidade. Chaves: 0 (estourou) ou inteiros em
            [17, 21]. Valores: probabilidades em [0, 1] que somam 1.
    """

    @lru_cache(maxsize=None)
    def dist(total, ace):
        """Devolver a distribuição do total final do dealer a partir de uma mão já começada.

        Args:
            total (int): Total atual da mão do dealer, com o ás usável contado como 11. Unidade:
                pontos da mão. Intervalo: inteiro em [2, 26]; acima de 21 é estouro.
            ace (int): 1 se a mão tem ás usável, 0 caso contrário. Unidade: sem unidade.
                Intervalo: 0 ou 1.

        Returns:
            dict[int, float]: Total final (0 = estourou, ou [17, 21]) -> probabilidade.
        """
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
    """Resolver o jogo por programação dinâmica e devolver a política ótima e o seu valor.

    A política é um dicionário `(soma, carta do dealer, ás usável, can_double) -> ação`
    (0 = parar, 1 = pedir carta, 2 = dobrar). `can_double = 1` é a primeira decisão da mão
    (2 cartas); sem `allow_double` as duas entradas só podem diferir na soma 21 com ás usável
    (o natural). Em empate exato de valores fica a primeira ação (parar, depois pedir). O
    resultado fica em cache (`lru_cache`): não alterar a política devolvida.

    Args:
        hit_penalty (float): Valor somado à recompensa sempre que o jogador pede carta (não ao
            dobrar). Unidade: unidades de aposta. Intervalo: qualquer real; negativo penaliza.
        dealer_hits_soft_17 (bool): Se True, o dealer pede carta com 17 macio. Unidade: sem
            unidade. Intervalo: True ou False.
        allow_double (bool): Se True, a primeira decisão também pode ser dobrar (uma carta e
            aposta a dobrar). Unidade: sem unidade. Intervalo: True ou False.
        natural (bool): Se True, usa as regras `sab=False, natural=True` (natural paga 1,5 e
            empata contra qualquer 21 do dealer); se False, as regras `sab=True` (natural ganha
            +1, salvo contra natural do dealer). Unidade: sem unidade. Intervalo: True ou False.
        gamma (float): Fator de desconto aplicado ao valor das decisões seguintes a cada carta
            pedida. Unidade: sem unidade. Intervalo: real em [0, 1] (não é validado).

    Returns:
        tuple[dict[tuple[int, int, int, int], int], float]: `(política, valor)`. A política tem
            somas em [4, 21] sem ás usável e [12, 21] com ás usável, cartas do dealer em
            [1, 10], e ações 0, 1 ou 2. O valor é o retorno esperado por mão a jogar a política
            ótima, já com `hit_penalty` e `gamma` incluídos. Unidade: unidades de aposta.
    """
    policy, value = {}, 0.0
    for dealer in range(1, 11):
        final = dealer_distribution(dealer, dealer_hits_soft_17)

        def stand(total, win=1.0):
            """Devolver o valor esperado de parar com `total` pontos contra esta carta do dealer.

            Args:
                total (int): Total final do jogador. Unidade: pontos da mão. Intervalo: inteiro
                    em [4, 21].
                win (float): Valor recebido se o jogador ganhar (1,5 para o natural pago 3:2).
                    Unidade: unidades de aposta. Intervalo: real positivo.

            Returns:
                float: Valor esperado. Unidade: unidades de aposta. Intervalo: [-1, win].
            """
            return sum(p * (win if total > d else -float(total < d)) for d, p in final.items())

        def draw(total, ace, after):
            """Devolver o valor esperado de receber uma carta; o estouro vale -1.

            Args:
                total (int): Total atual do jogador, com o ás usável contado como 11. Unidade:
                    pontos da mão. Intervalo: inteiro em [4, 21].
                ace (int): 1 se a mão tem ás usável, 0 caso contrário. Unidade: sem unidade.
                    Intervalo: 0 ou 1.
                after (Callable[[int, int], float]): Função que avalia a mão nova
                    `(total, ás usável)` quando não estoura. Unidade: devolve unidades de
                    aposta. Intervalo: qualquer função com essa assinatura.

            Returns:
                float: Valor esperado sobre as 10 cartas possíveis. Unidade: unidades de aposta.
            """
            out = 0.0
            for card, p in CARD_PROBS.items():
                new_total, new_ace = _add(total, ace, card)
                out += p * (after(new_total, new_ace) if new_total <= 21 else -1.0)
            return out

        @lru_cache(maxsize=None)
        def best(total, ace):
            """Escolher a melhor ação depois da primeira decisão, em que só há parar ou pedir.

            Args:
                total (int): Total atual do jogador. Unidade: pontos da mão. Intervalo: inteiro
                    em [4, 21].
                ace (int): 1 se a mão tem ás usável, 0 caso contrário. Unidade: sem unidade.
                    Intervalo: 0 ou 1.

            Returns:
                tuple[float, int]: (valor esperado em unidades de aposta, ação 0 = parar ou
                    1 = pedir carta).
            """
            # em empate exato fica com a primeira opção (parar)
            return max((stand(total), 0), (hit(total, ace), 1), key=lambda option: option[0])

        def hit(total, ace):
            """Devolver o valor esperado de pedir carta e depois jogar da melhor forma.

            Args:
                total (int): Total atual do jogador. Unidade: pontos da mão. Intervalo: inteiro
                    em [4, 21].
                ace (int): 1 se a mão tem ás usável, 0 caso contrário. Unidade: sem unidade.
                    Intervalo: 0 ou 1.

            Returns:
                float: `hit_penalty` mais o valor esperado da carta, com o valor seguinte
                    descontado por `gamma`. Unidade: unidades de aposta.
            """
            return hit_penalty + draw(total, ace, lambda t, a: gamma * best(t, a)[0])

        def first(total, ace):
            """Escolher a melhor ação na primeira decisão da mão (2 cartas).

            Aqui o natural (21 com ás usável) tem regra própria e, com `allow_double`, também
            se pode dobrar.

            Args:
                total (int): Total das 2 cartas do jogador. Unidade: pontos da mão. Intervalo:
                    inteiro em [4, 21].
                ace (int): 1 se a mão tem ás usável, 0 caso contrário. Unidade: sem unidade.
                    Intervalo: 0 ou 1.

            Returns:
                tuple[float, int]: (valor esperado em unidades de aposta, ação 0 = parar,
                    1 = pedir carta ou 2 = dobrar).
            """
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
