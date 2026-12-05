def basic_strategy_action(
        player_sum: int,
        dealer_card: int,
        usable_ace: bool,
) -> int:
    """Determina a ação segundo a estratégia básica de Blackjack.

    A estratégia considera um baralho infinito, um dealer que para no 17 e apenas as ações stand e hit.

    Args:
        player_sum (int): Soma das cartas do jogador.
        dealer_card (int): Carta visível do dealer (1 representa às)
        usable_ace (bool): Indica se existe um ás a contar como 11.

    Returns:
        int: 0 para parar (stand) e 1 para pedir carta (hit).
    """

    if not usable_ace:

        if player_sum >= 17:
            return 0

        if player_sum <= 11:
            return 1

        if player_sum == 12:
            if 4 <= dealer_card <= 6:
                return 0
            return 1

        if 2 <= dealer_card <= 6:
            return 0

        return 1

    else:

        if player_sum <= 17:
            return 1

        if player_sum == 18:
            if 2 <= dealer_card <= 8:
                return 0
            return 1

        return 0