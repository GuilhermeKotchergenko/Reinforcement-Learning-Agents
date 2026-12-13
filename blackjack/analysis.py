"""Leitura dos CSVs de `results/` e estatística da Tarefa I (usado por notebooks/resultados.ipynb).

Não treina nem avalia nada. Só lê as execuções que o run_all.py define, pelo nome, por isso os
ficheiros do ajuste de hiperparâmetros (tag `tune-*`) nunca entram na comparação. Os critérios dos
vereditos estão em docs/resultados.md.
"""

import math
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import pandas as pd

from blackjack import optimal_policy
from blackjack.challenges import CHALLENGES
from blackjack.run_all import (
    ALGOS,
    CHALLENGE_P,
    FINAL_ENVS,
    ChallengeRun,
    FinalRun,
    challenge_path,
    final_runs,
    reference_runs,
)
from blackjack.tune import mean_std, reachable_states, regularized_incomplete_beta, welch_t_test

ALPHA = 0.05
STAND, HIT, DOUBLE = 0, 1, 2
# Referência de cada ambiente: a melhor política conhecida para o jogo a dinheiro real.
REFERENCE = {
    "original": ("original", "optimal"),
    "hit_penalty": ("hit_penalty", "optimal"),
    "dealer_h17": ("dealer_h17", "optimal"),
    "double_down": ("double_down", "optimal"),
    "finite_deck": ("finite_deck", "basic"),
    "card_counting": ("finite_deck", "basic"),
}

# ------------------------------------------------------------------ leitura


def load_evaluations(results_dir: Path, envs=FINAL_ENVS, seeds: int = 5) -> pd.DataFrame:
    """Uma linha por treino final. Falha se faltar algum, para não comparar grupos incompletos."""

    rows = []
    for run in final_runs(envs, seeds):
        row = pd.read_csv(results_dir / "eval" / f"{run.run_name}.csv").iloc[0].to_dict()
        rows.append({**row, "tag": run.tag or ""})
    return pd.DataFrame(rows)


def load_references(results_dir: Path, envs=FINAL_ENVS, seeds: int = 5, folder: str = "references") -> pd.DataFrame:
    """Uma linha por referência e conjunto de mãos. `folder="references_curve"` dá as mãos da curva."""

    rows = []
    for run in reference_runs(envs, seeds):
        if run.folder == folder:
            path = run.dir(results_dir) / "eval" / f"{run.env}_{run.policy}.csv"
            rows.append({**pd.read_csv(path).iloc[0].to_dict(), "seed": run.seed})
    return pd.DataFrame(rows)


def load_curves(results_dir: Path, envs=FINAL_ENVS, seeds: int = 5, timesteps: int = 200000) -> pd.DataFrame:
    """Pontos das curvas, com a referência nas mesmas mãos (coluna `reference`)."""

    reference = load_references(results_dir, envs, seeds, folder="references_curve")
    values = {(r.env, r.algo, r.seed): r.mean_return for r in reference.itertuples()}
    frames = []
    for run in final_runs(envs, seeds):
        frame = pd.read_csv(results_dir / "curves" / f"{run.run_name}.csv")
        frame = frame[frame.timesteps <= timesteps]
        frames.append(frame.assign(
            env=run.env, algo=run.algo, seed=run.seed, tag=run.tag or "",
            reference=values[(*REFERENCE[run.env], run.seed)],
        ))
    return pd.concat(frames, ignore_index=True)


def load_challenges(results_dir: Path, seeds: int = 5) -> pd.DataFrame:
    """Uma linha por modelo (ou basic strategy), desafio e p."""

    rows = []
    for algo in (*ALGOS, "basic"):
        for seed in range(seeds):
            for challenge in CHALLENGES:
                for p in CHALLENGE_P:
                    path = challenge_path(results_dir, ChallengeRun(algo, seed), challenge, p)
                    rows.append({**pd.read_csv(path).iloc[0].to_dict(), "seed": seed})
    return pd.DataFrame(rows)


def load_policy(results_dir: Path, run: FinalRun) -> dict[tuple[int, ...], int]:
    """Tabela de política: estado (campos da observação) -> ação com efeito no jogo.

    No double_down, dobrar depois da primeira decisão (`can_double = 0`) conta como pedir carta.
    """

    frame = pd.read_csv(results_dir / "policies" / f"{run.run_name}.csv")
    policy = {tuple(row[:-1]): row[-1] for row in frame.itertuples(index=False, name=None)}
    if run.env == "double_down":
        return {state: HIT if action == DOUBLE and not state[3] else action for state, action in policy.items()}
    return policy


# ------------------------------------------------------------------ estatística


def t_quantile(df: float, confidence: float = 0.95) -> float:
    """Valor crítico bilateral da t de Student, por bisseção sobre a mesma cauda do welch_t_test."""

    low, high = 0.0, 1e4
    for _ in range(200):
        mid = (low + high) / 2
        tail = regularized_incomplete_beta(df / 2, 0.5, df / (df + mid * mid))
        low, high = (mid, high) if tail > 1 - confidence else (low, mid)
    return (low + high) / 2


def mean_ci(values) -> tuple[float, float, float]:
    """Média e IC de 95% entre seeds (t com n - 1 graus de liberdade)."""

    values = list(values)
    mean, std = mean_std(values)
    half = t_quantile(len(values) - 1) * std / math.sqrt(len(values))
    return mean, mean - half, mean + half


def compare(base, other) -> dict[str, float]:
    """`other` contra `base`, t de Welch sobre as médias por seed: diferença, IC de 95% e p-valor."""

    base, other = list(base), list(other)
    (mean_a, std_a), (mean_b, std_b) = mean_std(base), mean_std(other)
    diff = mean_b - mean_a
    se = math.sqrt(std_a**2 / len(base) + std_b**2 / len(other))
    t, df, p = welch_t_test(base, other)
    half = t_quantile(df) * se if se > 0 else 0.0
    return {"base": mean_a, "other": mean_b, "diff": diff, "se": se,
            "low": diff - half, "high": diff + half, "t": t, "df": df, "p": p}


def verdict(result: dict[str, float], expected: str) -> str:
    """Veredito de uma comparação. `expected`: "lower" ou "higher"; "same" para hipóteses de "não muda"."""

    significant = result["p"] < ALPHA and abs(result["diff"]) > 2 * result["se"]
    if expected == "same":
        return "refutada" if significant else "dentro do ruído (compatível)"
    if not significant:
        return "dentro do ruído"
    return "confirmada" if (result["diff"] > 0) == (expected == "higher") else "refutada"


# ------------------------------------------------------------------ política


def env_reachable_states(env_name: str):
    """Estados em que o agente pode mesmo ter de decidir, com os campos da observação do ambiente."""

    for player_sum, dealer_card, ace in reachable_states():
        state = (player_sum, dealer_card, ace)
        if env_name == "double_down":
            # Com 2 cartas não há 21 duro; com 3 ou mais o mínimo é 6 (2+2+2), ou 13 com ás (A+A+A).
            if ace or player_sum <= 20:
                yield (*state, 1)
            if player_sum >= (13 if ace else 6):
                yield (*state, 0)
        elif env_name == "card_counting":
            for true_count_index in range(11):
                yield (*state, true_count_index)
        else:
            yield state


def optimal_table(env_name: str) -> dict[tuple[int, ...], int]:
    """Política de referência nos estados alcançáveis (basic strategy nos baralhos finitos)."""

    game = REFERENCE[env_name][0]
    solved, _ = optimal_policy.solve(**optimal_policy.OPTIMAL.get(game, {}))
    # Sem double down, a decisão do original é a entrada can_double = 0 (ver evaluate.py).
    return {
        state: solved[state if env_name == "double_down" else (*state[:3], 0)]
        for state in env_reachable_states(env_name)
    }


def count_hits(policy: dict, env_name: str) -> int:
    return sum(policy[state] == HIT for state in env_reachable_states(env_name))


def count_differences(policy: dict, reference: dict) -> int:
    """Estados alcançáveis em que a política difere da referência."""

    return sum(policy[state] != action for state, action in reference.items())


def always_stands(policy: dict, env_name: str) -> bool:
    """Presa em "parar sempre"."""

    return all(policy[state] == STAND for state in env_reachable_states(env_name))


def double_fraction(policy: dict, sums=(10, 11), dealers=range(2, 7)) -> float:
    """Fração dobrada na primeira decisão, com soma dura em `sums` contra as cartas `dealers`."""

    states = [(s, d, 0, 1) for s in sums for d in dealers]
    return sum(policy[state] == DOUBLE for state in states) / len(states)


def majority_policy(policies: list[dict]) -> dict[tuple[int, ...], int]:
    """Ação mais votada pelas seeds em cada estado; em empate, a de número mais baixo."""

    return {
        state: min(Counter(p[state] for p in policies).items(), key=lambda item: (-item[1], item[0]))[0]
        for state in policies[0]
    }


def exact_value(policy: dict, env_name: str) -> dict[str, float]:
    """Valor exato de uma política no baralho infinito: retorno a dinheiro real e cartas pedidas por mão.

    Faz a conta da programação dinâmica com as ações da política em vez das melhores, por isso não tem
    a sorte das mãos. Só serve para os ambientes com solução exata (`OPTIMAL`). Dobrar não conta como
    carta pedida, porque nenhum dos ambientes com penalidade tem essa ação.
    """

    rules = optimal_policy.OPTIMAL[env_name]
    can_double = rules.get("allow_double", False)
    cards = optimal_policy.CARD_PROBS
    totals = {"game": 0.0, "hits": 0.0}
    for dealer in range(1, 11):
        final = optimal_policy.dealer_distribution(dealer, rules.get("dealer_hits_soft_17", False))

        def stand(total):
            return sum(p * ((total > d) - (total < d)) for d, p in final.items())

        @lru_cache(maxsize=None)
        def play(total, ace, first):
            """(retorno, cartas pedidas) daqui até ao fim da mão."""
            action = policy[(total, dealer, ace, int(first)) if can_double else (total, dealer, ace)]
            if action == STAND:
                if first and (total, ace) == (21, 1):  # natural: só empata com outro natural
                    return 1.0 - optimal_policy.DEALER_NATURAL[dealer], 0.0
                return stand(total), 0.0
            game = hits = 0.0
            for card, p in cards.items():
                new_total, new_ace = optimal_policy._add(total, ace, card)
                if new_total > 21:
                    result = (-1.0, 0.0)
                elif action == DOUBLE:
                    result = (stand(new_total), 0.0)
                else:
                    result = play(new_total, new_ace, False)
                game += p * result[0]
                hits += p * result[1]
            return (2 * game, 0.0) if action == DOUBLE else (game, 1.0 + hits)

        for c1, p1 in cards.items():
            for c2, p2 in cards.items():
                game, hits = play(*optimal_policy._add(*optimal_policy._add(0, 0, c1), c2), True)
                totals["game"] += cards[dealer] * p1 * p2 * game
                totals["hits"] += cards[dealer] * p1 * p2 * hits
    return totals


def max_win_rate() -> float:
    """Maior taxa de vitórias possível no original, com uma política que só quer ganhar mãos (ignora empates)."""

    cards, add = optimal_policy.CARD_PROBS, optimal_policy._add
    rate = 0.0
    for dealer, p_dealer in cards.items():
        final = optimal_policy.dealer_distribution(dealer)

        @lru_cache(maxsize=None)
        def best(total, ace):
            return max(sum(p for d, p in final.items() if total > d), hit(total, ace))

        def hit(total, ace):
            after = ((p, add(total, ace, card)) for card, p in cards.items())
            return sum(p * best(*hand) for p, hand in after if hand[0] <= 21)

        for c1, p1 in cards.items():
            for c2, p2 in cards.items():
                hand = add(*add(0, 0, c1), c2)
                natural = 1 - optimal_policy.DEALER_NATURAL[dealer] if hand == (21, 1) else 0.0
                rate += p_dealer * p1 * p2 * max(natural, best(*hand))
    return rate


@contextmanager
def stacked_deck_probs(p: float):
    """Troca as probabilidades das cartas do `solve` pelas do desafio do baralho viciado."""

    saved = dict(optimal_policy.CARD_PROBS), dict(optimal_policy.DEALER_NATURAL)

    def install(probs, natural):
        optimal_policy.CARD_PROBS.update(probs)
        optimal_policy.DEALER_NATURAL.update(natural)
        optimal_policy.solve.cache_clear()
        optimal_policy.dealer_distribution.cache_clear()

    weights = {card: 4 * (1 - 0.5 * p) if card == 10 else 1.0 for card in range(1, 11)}
    total = sum(weights.values())
    probs = {card: weight / total for card, weight in weights.items()}
    try:
        install(probs, {card: probs[11 - card] if card in (1, 10) else 0.0 for card in probs})
        yield
    finally:
        install(*saved)


def solve_stacked_deck(p: float) -> tuple[dict[tuple[int, ...], int], float]:
    """Política ótima (estados do original) e valor do jogo com o baralho viciado de intensidade `p`."""

    with stacked_deck_probs(p):
        solved, value = optimal_policy.solve()
    return {state: solved[(*state, 0)] for state in reachable_states()}, value


# ------------------------------------------------------------------ rapidez


def curve_speed(curve: pd.DataFrame, threshold: float) -> int | None:
    """Primeiro ponto a partir do qual a curva de um treino fica sempre acima de `reference - threshold`."""

    reached = None
    for row in curve.sort_values("timesteps").itertuples():
        if row.mean_return >= row.reference - threshold:
            reached = reached if reached is not None else int(row.timesteps)
        else:
            reached = None
    return reached


def speed_table(curves: pd.DataFrame) -> pd.DataFrame:
    """Por treino: média da curva, distância média à referência e passos até 2 p.p. e 1 p.p. dela."""

    rows = []
    for (env, algo, tag, seed), curve in curves.groupby(["env", "algo", "tag", "seed"]):
        rows.append({
            "env": env, "algo": algo, "tag": tag, "seed": seed,
            "curve_mean": curve.mean_return.mean(),
            "gap": (curve.mean_return - curve.reference).mean(),
            "steps_2pp": curve_speed(curve, 0.02),
            "steps_1pp": curve_speed(curve, 0.01),
        })
    return pd.DataFrame(rows)
