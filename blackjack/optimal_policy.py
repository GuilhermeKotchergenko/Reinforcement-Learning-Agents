from functools import cache


STAND, HIT, DOUBLE = 0, 1, 2

# Probabilidades das cartas num baralho infinito.
# O valor 10 representa também o Valete, a Dama e o Rei.
CARD_PROBABILITIES = {
    card: (16 if card==10 else 4) / 52
    for card in range(1,11)
}

def add_card(
        total: int,
        usable_ace: bool,
        card: int,
) -> tuple[int, bool]:
    """Calcula o novo estado de uma mão após adicionar uma carta.

    Ajusta o valor dos ases de forma a maximizar a soma da mão sem ultrapassar 21, sempre que possível.

    Args:
        total (int): Soma atual das cartas da mão.
        usable_ace (bool): Indica se existe um ás a contar como 11.
        card (int): Valor da carta adicionada (1 representa um ás).

    Returns:
        tuple[int, bool]: Nova soma da mão e indicação de existência de um ás a contar como 11.
    """
    total += card

    if card == 1 and total + 10 <= 21:
        total += 10
        usable_ace = True

    if total > 21 and usable_ace:
        total -= 10
        usable_ace = False

    return total, usable_ace

# Reutiliza distribuições já calculadas para o mesmo estado.
@cache
def dealer_distribution(
        total: int,
        usable_ace: bool,
        dealer_hits_soft_17: bool = False,
) -> dict[int, float]:
    """Calcula a distribuição dos resultados finais do dealer.

    Utiliza programação dinâmica com memoization para calcular as probabilidades de cada resultado num baralho infinito.

    Args:
        total (int): Soma atual das cartas do dealer.
        usable_ace (bool): Indica se existe um ás a contar como 11.
        dealer_hits_soft_17 (bool): Indica se o dealer deve pedir carta quando possui um 17 soft.

    Returns:
        dict[int, float]: Distribuição de probabilidades dos resultados finais, sendo 0 a representação de bust.
    """
    if total > 21:
        return {0: 1.0}

    if total >= 17:
        if not (total == 17 and usable_ace and dealer_hits_soft_17):
            return {total: 1.0}

    distribution = {}

    for card, probability in CARD_PROBABILITIES.items():

        new_total, new_usable_ace = add_card(total, usable_ace, card)

        outcomes = dealer_distribution(new_total,new_usable_ace,dealer_hits_soft_17)

        for outcome, outcome_probability in outcomes.items():
            distribution[outcome] = (distribution.get(outcome, 0.0) + probability * outcome_probability)

    return distribution

