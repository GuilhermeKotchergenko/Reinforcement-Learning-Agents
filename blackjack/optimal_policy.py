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