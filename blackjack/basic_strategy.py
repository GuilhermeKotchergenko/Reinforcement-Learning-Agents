"""Implementa a estratégia básica de Blackjack (só parar ou pedir carta), usada como referência."""
def basic_strategy_action(
        player_sum: int,
        dealer_card: int,
        usable_ace: bool,
) -> int:
    """Devolver a ação da estratégia básica para a mão dada, como referência para os agentes.

    A estratégia considera um baralho infinito, um dealer que para em qualquer 17 e apenas
    as ações parar (stand) e pedir carta (hit).

    Args:
        player_sum (int): Soma das cartas do jogador, com o ás usável a contar 11.
            Unidade: pontos. Intervalo: qualquer inteiro; nas mãos reais vai de 4 a 21.
        dealer_card (int): Carta visível do dealer (1 representa o ás). Unidade: pontos.
            Intervalo: qualquer inteiro; nas mãos reais vai de 1 a 10.
        usable_ace (bool): Se o jogador tem um ás a contar como 11. Sem unidade.
            Intervalo: True/False (também aceita 1/0).

    Returns:
        int: 0 para parar (stand) ou 1 para pedir carta (hit).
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