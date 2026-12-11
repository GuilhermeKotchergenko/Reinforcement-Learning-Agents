"""Estudos da Tarefa F: retorno por true count (`edge`) e calibração da vigilância (`calibrate`).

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
    """Retorno médio por true count (medido antes da mão), jogando a política ótima com aposta 1."""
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
    """Uma linha da calibração: `policy` jogando `sessions` sessões com a vigilância dada."""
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
    """`flat_bettor` com vigilância e `naive_counter` sem e com ela, um processo por linha."""
    configs = [("flat_bettor", rate), ("naive_counter", 0.0), ("naive_counter", rate)]
    with ProcessPoolExecutor(len(configs)) as pool:
        futures = [pool.submit(sessions_summary, policy, sessions, r, threshold) for policy, r in configs]
        return pd.DataFrame([future.result() for future in futures])


# grade de regras fixas de disfarce: (aposta alta, true count mínimo para ela, aposta base, chance de isca)
DISGUISE_GRID = list(product([2, 4, 8], [4, 5], [0, 1], [0.0, 0.05, 0.1, 0.2, 0.3]))


def disguised_bettor(high_bet: int, trigger: int, base_bet: int, decoy: float, seed: int):
    """Aposta `high_bet` com true count >= `trigger`; abaixo disso, aposta `base_bet`, mas com
    chance `decoy` aposta `high_bet` mesmo assim (isca), para baixar a correlação que a casa vê."""
    rng = np.random.default_rng(seed)

    def bet_for_count(true_count: int) -> int:
        if true_count >= trigger or rng.random() < decoy:
            return high_bet
        return base_bet

    return make_bettor(bet_for_count)


def disguise_summary(config: tuple, sessions: int, seed: int, threshold: float = 0.3) -> dict:
    """Uma linha do estudo de disfarce: a regra `config` em `sessions` sessões com o `threshold` dado."""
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
    """Lucro de cada regra de disfarce em cada `threshold`; dentro de cada um, do maior lucro para o menor."""
    tasks = list(product(thresholds, configs))
    with ProcessPoolExecutor(jobs) as pool:
        futures = [pool.submit(disguise_summary, config, sessions, seed, t) for t, config in tasks]
        rows = [future.result() for future in futures]
    table = pd.DataFrame(rows).sort_values(["threshold", "mean_profit"], ascending=[True, False])
    return table.reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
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
