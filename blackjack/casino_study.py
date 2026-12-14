"""Estudos da Tarefa F: retorno por true count, calibração da vigilância e disfarce das apostas.

Uso:
    .venv/bin/python -m blackjack.casino_study edge --hands 4000000
    .venv/bin/python -m blackjack.casino_study calibrate --sessions 4000
    .venv/bin/python -m blackjack.casino_study disguise --sessions 4000
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from blackjack.card_counting import MAX_TRUE_COUNT, Shoe
from blackjack.casino import BETTORS, CasinoEnv, deal, make_bettor, play_move, playing_action, run_session


def edge(hands: int, seed: int = 0) -> pd.DataFrame:
    """Medir o retorno médio da política ótima com aposta 1 para cada true count antes da mão.

    Joga `hands` mãos seguidas num `Shoe` com os valores por omissão (2 baralhos,
    penetração 0,85), rebaralhando quando `needs_shuffle` o pede, e agrupa o resultado de
    cada mão pela true count medida antes de a distribuir.

    Args:
        hands (int): Número de mãos a jogar. Unidade: mãos. Intervalo: inteiro ≥ 0.
        seed (int): Semente do gerador do sapato. Unidade: sem unidade. Intervalo:
            inteiro ≥ 0.

    Returns:
        pd.DataFrame: 11 linhas, uma por true count de -5 a 5, com `true_count`, `hands`
            (mãos jogadas com essa contagem), `mean_return` (retorno médio por mão, em
            unidades de aposta, com o ×2 do dobrar) e `std_error` (erro-padrão da média);
            as duas últimas são NaN se não houve mãos com essa contagem.
    """
    shoe = Shoe(np.random.default_rng(seed))
    results = {count: [] for count in range(-MAX_TRUE_COUNT, MAX_TRUE_COUNT + 1)}
    for _ in range(hands):
        if shoe.needs_shuffle:
            shoe.shuffle()
        count = shoe.true_count
        player, dealer = deal(shoe)
        done = False
        while not done:
            result, done = play_move(shoe, player, dealer, playing_action(player, dealer))
        results[count].append(result)
    return pd.DataFrame([
        {
            "true_count": count,
            "hands": len(r),
            "mean_return": np.mean(r) if r else np.nan,
            "std_error": np.std(r) / np.sqrt(len(r)) if r else np.nan,
        }
        for count, r in results.items()
    ])


def sessions_summary(policy: str, sessions: int, rate: float, threshold: float, seed: int = 0) -> dict:
    """Jogar `sessions` sessões de uma política fixa e resumi-las numa linha da calibração.

    Usa um `CasinoEnv` com os valores por omissão, exceto `rate` e `threshold`. A seed só
    entra no primeiro reset: as sessões seguintes continuam o mesmo gerador e o mesmo sapato.

    Args:
        policy (str): Nome da política em `BETTORS`. Unidade: sem unidade. Intervalo:
            "flat_bettor" ou "naive_counter".
        sessions (int): Número de sessões a jogar. Unidade: sessões. Intervalo: inteiro ≥ 1.
        rate (float): Probabilidade de expulsão por unidade de correlação acima de
            `threshold`. Unidade: probabilidade por mão. Intervalo: real ≥ 0; 0 desliga a
            expulsão.
        threshold (float): Correlação acima da qual há risco de expulsão. Unidade: sem
            unidade. Intervalo: qualquer real; útil em [-1, 1).
        seed (int): Semente do primeiro reset. Unidade: sem unidade. Intervalo: inteiro ≥ 0.

    Returns:
        dict: `policy`, `rate`, `threshold`, `mean_profit` (lucro médio por sessão, em
            unidades de aposta), `std_error` (erro-padrão desse lucro), `caught_rate`
            (fração de sessões com expulsão, em [0, 1]) e `mean_hands_played` (mãos por
            sessão, em média).

    Raises:
        KeyError: Se `policy` não estiver em `BETTORS`.
    """
    env = CasinoEnv(rate=rate, threshold=threshold)
    env.reset(seed=seed)
    profit, hands, caught = np.array([run_session(env, BETTORS[policy]) for _ in range(sessions)]).T
    return {
        "policy": policy,
        "rate": rate,
        "threshold": threshold,
        "mean_profit": profit.mean(),
        "std_error": profit.std() / np.sqrt(sessions),
        "caught_rate": caught.mean(),
        "mean_hands_played": hands.mean(),
    }


def calibrate(sessions: int, rate: float, threshold: float) -> pd.DataFrame:
    """Calibrar a vigilância com `flat_bettor` vigiado e `naive_counter` sem e com vigilância.

    Cada uma das 3 linhas corre `sessions_summary` num processo próprio, com seed 0.

    Args:
        sessions (int): Sessões por linha. Unidade: sessões. Intervalo: inteiro ≥ 1.
        rate (float): Probabilidade de expulsão por unidade de correlação nas linhas com
            vigilância (a linha sem vigilância usa 0). Unidade: probabilidade por mão.
            Intervalo: real ≥ 0.
        threshold (float): Correlação acima da qual há risco de expulsão, igual nas 3
            linhas. Unidade: sem unidade. Intervalo: qualquer real; útil em [-1, 1).

    Returns:
        pd.DataFrame: 3 linhas com as colunas de `sessions_summary`.
    """
    configs = [("flat_bettor", rate), ("naive_counter", 0.0), ("naive_counter", rate)]
    with ProcessPoolExecutor(len(configs)) as pool:
        futures = [pool.submit(sessions_summary, policy, sessions, r, threshold) for policy, r in configs]
        return pd.DataFrame([future.result() for future in futures])


# grade de regras fixas de disfarce: (aposta alta, true count mínimo para ela, aposta base, chance de isca)
DISGUISE_GRID = list(product([2, 4, 8], [4, 5], [0, 1], [0.0, 0.05, 0.1, 0.2, 0.3]))


def disguised_bettor(high_bet: int, trigger: int, base_bet: int, decoy: float, seed: int):
    """Criar uma política de disfarce que aposta alto com true count alta e, às vezes, como isca.

    Aposta `high_bet` com true count ≥ `trigger`; abaixo disso aposta `base_bet`, mas com
    probabilidade `decoy` aposta `high_bet` na mesma (isca), para baixar a correlação que a
    casa vê. Na fase de jogo segue a política ótima (ver `make_bettor`).

    Args:
        high_bet (int): Aposta alta. Unidade: unidades de aposta. Intervalo: valor de
            `BETS` (0, 1, 2, 4, 6 ou 8).
        trigger (int): True count mínima para apostar alto. Unidade: pontos de true count.
            Intervalo: qualquer inteiro; a true count observada está em [-5, 5].
        base_bet (int): Aposta normal, abaixo de `trigger`. Unidade: unidades de aposta.
            Intervalo: valor de `BETS`.
        decoy (float): Probabilidade de isca em cada aposta abaixo de `trigger`. Unidade:
            probabilidade por mão. Intervalo: real em [0, 1].
        seed (int): Semente do gerador das iscas. Unidade: sem unidade. Intervalo:
            inteiro ≥ 0.

    Returns:
        Callable[[tuple], int]: Política `estado -> ação` para `CasinoEnv` sem
            FlattenObservation.
    """
    rng = np.random.default_rng(seed)

    def bet_for_count(true_count: int) -> int:
        """Escolher a aposta para uma true count, com isca aleatória abaixo de `trigger`.

        Args:
            true_count (int): True count antes da mão. Unidade: pontos de true count.
                Intervalo: inteiro em [-5, 5].

        Returns:
            int: `high_bet` ou `base_bet`, em unidades de aposta.
        """
        if true_count >= trigger or rng.random() < decoy:
            return high_bet
        return base_bet

    return make_bettor(bet_for_count)


def disguise_summary(config: tuple, sessions: int, seed: int, threshold: float = 0.3) -> dict:
    """Jogar `sessions` sessões de uma regra de disfarce e resumi-las numa linha do estudo.

    Usa um `CasinoEnv` com os valores por omissão, exceto `threshold`. A mesma `seed` serve
    para o primeiro reset do ambiente e para o gerador das iscas; as sessões seguintes
    continuam o mesmo gerador e o mesmo sapato.

    Args:
        config (tuple): (high_bet, trigger, base_bet, decoy), como em `disguised_bettor` e
            `DISGUISE_GRID`. Unidade: ver `disguised_bettor`. Intervalo: ver
            `disguised_bettor`.
        sessions (int): Número de sessões a jogar. Unidade: sessões. Intervalo: inteiro ≥ 1.
        seed (int): Semente do ambiente e das iscas. Unidade: sem unidade. Intervalo:
            inteiro ≥ 0.
        threshold (float): Correlação acima da qual há risco de expulsão. Unidade: sem
            unidade. Intervalo: qualquer real; útil em [-1, 1).

    Returns:
        dict: `threshold`, `high_bet`, `trigger`, `base_bet`, `decoy`, `mean_profit`,
            `std_error`, `caught_rate` e `mean_hands_played`, com o mesmo significado que
            em `sessions_summary`.
    """
    high_bet, trigger, base_bet, decoy = config
    env = CasinoEnv(threshold=threshold)
    env.reset(seed=seed)
    act = disguised_bettor(high_bet, trigger, base_bet, decoy, seed)
    profit, hands, caught = np.array([run_session(env, act) for _ in range(sessions)]).T
    return {
        "threshold": threshold,
        "high_bet": high_bet,
        "trigger": trigger,
        "base_bet": base_bet,
        "decoy": decoy,
        "mean_profit": profit.mean(),
        "std_error": profit.std() / np.sqrt(sessions),
        "caught_rate": caught.mean(),
        "mean_hands_played": hands.mean(),
    }


def disguise(
    sessions: int,
    seed: int,
    jobs: int,
    configs: list[tuple] = DISGUISE_GRID,
    thresholds: list[float] = (0.3,),
) -> pd.DataFrame:
    """Comparar o lucro de cada regra de disfarce em cada `threshold`, em processos paralelos.

    Cada par (threshold, regra) corre `disguise_summary` num `ProcessPoolExecutor` com
    `jobs` processos.

    Args:
        sessions (int): Sessões por par. Unidade: sessões. Intervalo: inteiro ≥ 1.
        seed (int): Semente usada em todos os pares. Unidade: sem unidade. Intervalo:
            inteiro ≥ 0.
        jobs (int): Número de processos em paralelo. Unidade: processos. Intervalo:
            inteiro ≥ 1.
        configs (list[tuple]): Regras (high_bet, trigger, base_bet, decoy) a testar.
            Unidade: ver `disguised_bettor`. Intervalo: por omissão `DISGUISE_GRID`
            (60 regras).
        thresholds (list[float]): Limiares de correlação da casa a testar. Unidade: sem
            unidade. Intervalo: reais, úteis em [-1, 1); por omissão só 0,3.

    Returns:
        pd.DataFrame: Uma linha por (threshold, regra), com as colunas de
            `disguise_summary`, ordenada por `threshold` crescente e, dentro de cada um, por
            `mean_profit` decrescente.

    Raises:
        ValueError: Se `jobs` < 1.
    """
    tasks = list(product(thresholds, configs))
    with ProcessPoolExecutor(jobs) as pool:
        futures = [pool.submit(disguise_summary, config, sessions, seed, t) for t, config in tasks]
        rows = [future.result() for future in futures]
    table = pd.DataFrame(rows).sort_values(["threshold", "mean_profit"], ascending=[True, False])
    return table.reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    """Ler os argumentos da linha de comandos, correr o estudo pedido e gravar a tabela em CSV.

    `edge` grava `edge_by_count.csv`, `calibrate` grava `calibration.csv` e `disguise`
    grava `disguise.csv`, todos em `<--results-dir>/casino/` (por omissão
    `results/casino/`, criada se não existir). A tabela é também escrita no ecrã. Os valores
    por omissão de `--rate` e `--threshold` vêm de `CasinoEnv()`.

    Args:
        argv (list[str] | None): Argumentos da linha de comandos, sem o nome do programa.
            Unidade: sem unidade. Intervalo: lista aceite pelo parser, ou None para usar
            `sys.argv[1:]`.

    Raises:
        SystemExit: Se os argumentos forem inválidos ou faltar o subcomando (e também com
            `--help`).
    """
    defaults = CasinoEnv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", default="results")
    commands = parser.add_subparsers(dest="command", required=True)
    edge_parser = commands.add_parser("edge")
    edge_parser.add_argument("--hands", type=int, default=4_000_000)
    edge_parser.add_argument("--seed", type=int, default=0)
    calibrate_parser = commands.add_parser("calibrate")
    calibrate_parser.add_argument("--sessions", type=int, default=4000)
    calibrate_parser.add_argument("--rate", type=float, default=defaults.rate)
    calibrate_parser.add_argument("--threshold", type=float, default=defaults.threshold)
    disguise_parser = commands.add_parser("disguise")
    disguise_parser.add_argument("--sessions", type=int, default=4000)
    disguise_parser.add_argument("--seed", type=int, default=0)
    disguise_parser.add_argument("--jobs", type=int, default=os.cpu_count())
    disguise_parser.add_argument("--thresholds", type=float, nargs="+", default=[defaults.threshold])
    args = parser.parse_args(argv)

    folder = Path(args.results_dir) / "casino"
    folder.mkdir(parents=True, exist_ok=True)
    if args.command == "edge":
        table, path = edge(args.hands, args.seed), folder / "edge_by_count.csv"
    elif args.command == "disguise":
        table, path = disguise(args.sessions, args.seed, args.jobs, thresholds=args.thresholds), folder / "disguise.csv"
    else:
        table, path = calibrate(args.sessions, args.rate, args.threshold), folder / "calibration.csv"
    table.to_csv(path, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
