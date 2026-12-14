"""Ler os CSVs de `results/` e fazer a estatística da Tarefa I para notebooks/resultados.ipynb."""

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
    """Ler a avaliação final de cada treino da comparação, uma linha por treino.

    Os treinos vêm de `run_all.final_runs` e cada CSV é lido pelo nome do treino, por isso os
    ficheiros do ajuste de hiperparâmetros (tag `tune-*`) nunca entram. Falha se faltar algum, para
    não comparar grupos incompletos.

    Args:
        results_dir (Path): Pasta dos resultados; lê `eval/<run_name>.csv`. Unidade: sem unidade.
            Intervalo: qualquer pasta.
        envs (Iterable[str]): Ambientes a ler. Unidade: sem unidade. Intervalo: nomes de ambientes
            com treinos finais; por omissão, os 6 de `FINAL_ENVS`.
        seeds (int): Seeds por configuração (lê as seeds 0 a `seeds - 1`). Unidade: seeds.
            Intervalo: inteiro ≥ 0.

    Returns:
        pd.DataFrame: Colunas do CSV de avaliação (`env`, `algo`, `seed`, `mean_return`, ...), com
            `tag` igual à do treino, ou "" se não tiver tag.

    Raises:
        FileNotFoundError: Se faltar o CSV de avaliação de algum treino.
    """

    rows = []
    for run in final_runs(envs, seeds):
        row = pd.read_csv(results_dir / "eval" / f"{run.run_name}.csv").iloc[0].to_dict()
        rows.append({**row, "tag": run.tag or ""})
    return pd.DataFrame(rows)


def load_references(results_dir: Path, envs=FINAL_ENVS, seeds: int = 5, folder: str = "references") -> pd.DataFrame:
    """Ler as avaliações das políticas de referência, uma linha por jogo, política e seed.

    `folder` escolhe o conjunto de mãos: "references" são as mãos da avaliação final e
    "references_curve" as dos pontos da curva. O card_counting usa as referências do finite_deck, e
    cada jogo só tem as políticas que existem para ele (ótima e/ou basic strategy).

    Args:
        results_dir (Path): Pasta dos resultados; lê `<folder>/s<seed>/eval/<jogo>_<política>.csv`.
            Unidade: sem unidade. Intervalo: qualquer pasta.
        envs (Iterable[str]): Ambientes cujas referências se leem. Unidade: sem unidade. Intervalo:
            nomes de ambientes; por omissão, os 6 de `FINAL_ENVS`.
        seeds (int): Seeds (conjuntos de mãos) a ler, de 0 a `seeds - 1`. Unidade: seeds.
            Intervalo: inteiro ≥ 0.
        folder (str): Conjunto de mãos. Unidade: sem unidade. Intervalo: "references" ou
            "references_curve"; outro valor dá uma tabela vazia.

    Returns:
        pd.DataFrame: Colunas do CSV de avaliação; `algo` tem o nome da política ("optimal" ou
            "basic") e `seed` a seed do conjunto de mãos.

    Raises:
        FileNotFoundError: Se faltar o CSV de alguma referência.
    """

    rows = []
    for run in reference_runs(envs, seeds):
        if run.folder == folder:
            path = run.dir(results_dir) / "eval" / f"{run.env}_{run.policy}.csv"
            rows.append({**pd.read_csv(path).iloc[0].to_dict(), "seed": run.seed})
    return pd.DataFrame(rows)


def load_curves(results_dir: Path, envs=FINAL_ENVS, seeds: int = 5, timesteps: int = 200000) -> pd.DataFrame:
    """Ler as curvas dos treinos finais, com o retorno da referência nas mesmas mãos.

    Args:
        results_dir (Path): Pasta dos resultados; lê `curves/<run_name>.csv` e `references_curve/`.
            Unidade: sem unidade. Intervalo: qualquer pasta.
        envs (Iterable[str]): Ambientes a ler. Unidade: sem unidade. Intervalo: chaves de
            `REFERENCE`; por omissão, os 6 de `FINAL_ENVS`.
        seeds (int): Seeds por configuração, de 0 a `seeds - 1`. Unidade: seeds. Intervalo:
            inteiro ≥ 1.
        timesteps (int): Último ponto a manter; os pontos depois dele são cortados. Unidade: passos
            de treino. Intervalo: inteiro ≥ 0.

    Returns:
        pd.DataFrame: Uma linha por ponto: `timesteps` e `mean_return` do CSV da curva, mais `env`,
            `algo`, `seed`, `tag` ("" sem tag) e `reference` (retorno médio da política de
            `REFERENCE[env]` nas mãos da curva da mesma seed, em unidades de aposta por mão).

    Raises:
        FileNotFoundError: Se faltar o CSV de alguma curva ou referência.
        KeyError: Se algum ambiente de `envs` não for uma chave de `REFERENCE`.
        ValueError: Se não houver nenhum treino a ler (ex. `envs` vazio ou `seeds = 0`).
    """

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
    """Ler os resultados dos desafios, uma linha por modelo (ou basic strategy), desafio e `p`.

    Lê os modelos `ppo`, `a2c` e `dqn` do original e a basic strategy, em cada desafio de
    `CHALLENGES` e cada `p` de `CHALLENGE_P`.

    Args:
        results_dir (Path): Pasta dos resultados; os caminhos vêm de `run_all.challenge_path`.
            Unidade: sem unidade. Intervalo: qualquer pasta.
        seeds (int): Seeds a ler, de 0 a `seeds - 1`. Unidade: seeds. Intervalo: inteiro ≥ 0.

    Returns:
        pd.DataFrame: Colunas do CSV de avaliação (`algo`, `challenge`, `p`, `mean_return`, ...),
            com `seed` sempre preenchida (também na basic strategy).

    Raises:
        FileNotFoundError: Se faltar o CSV de alguma combinação.
    """

    rows = []
    for algo in (*ALGOS, "basic"):
        for seed in range(seeds):
            for challenge in CHALLENGES:
                for p in CHALLENGE_P:
                    path = challenge_path(results_dir, ChallengeRun(algo, seed), challenge, p)
                    rows.append({**pd.read_csv(path).iloc[0].to_dict(), "seed": seed})
    return pd.DataFrame(rows)


def load_policy(results_dir: Path, run: FinalRun) -> dict[tuple[int, ...], int]:
    """Ler a tabela de política de um treino final, com a ação que tem efeito no jogo.

    No double_down, dobrar depois da primeira decisão (`can_double = 0`) conta como pedir carta.

    Args:
        results_dir (Path): Pasta dos resultados; lê `policies/<run_name>.csv`. Unidade: sem
            unidade. Intervalo: qualquer pasta.
        run (FinalRun): Treino cuja política se lê. Unidade: sem unidade. Intervalo: qualquer
            treino com CSV de política.

    Returns:
        dict[tuple[int, ...], int]: Estado (campos da observação, pela ordem das colunas do CSV) ->
            ação (0 parar, 1 pedir carta, 2 dobrar), para todas as linhas do CSV.

    Raises:
        FileNotFoundError: Se o CSV de política não existir.
    """

    frame = pd.read_csv(results_dir / "policies" / f"{run.run_name}.csv")
    policy = {tuple(row[:-1]): row[-1] for row in frame.itertuples(index=False, name=None)}
    if run.env == "double_down":
        return {state: HIT if action == DOUBLE and not state[3] else action for state, action in policy.items()}
    return policy


# ------------------------------------------------------------------ estatística


def t_quantile(df: float, confidence: float = 0.95) -> float:
    """Calcular o valor crítico bilateral da t de Student, para intervalos de confiança.

    Faz 200 passos de bisseção entre 0 e 10 000 sobre a mesma cauda que o `welch_t_test` usa.

    Args:
        df (float): Graus de liberdade. Unidade: sem unidade. Intervalo: real > 0 (pode ser
            fracionário, como no t de Welch).
        confidence (float): Nível de confiança. Unidade: fração. Intervalo: entre 0 e 1, exclusive.

    Returns:
        float: Valor `t` com P(|T| > t) = 1 - confidence. Unidade: sem unidade. Intervalo: 0 a
            10 000.
    """

    low, high = 0.0, 1e4
    for _ in range(200):
        mid = (low + high) / 2
        tail = regularized_incomplete_beta(df / 2, 0.5, df / (df + mid * mid))
        low, high = (mid, high) if tail > 1 - confidence else (low, mid)
    return (low + high) / 2


def mean_ci(values) -> tuple[float, float, float]:
    """Calcular a média e o IC de 95% entre seeds (t com n - 1 graus de liberdade).

    Args:
        values (Iterable[float]): Um valor por seed, ex. `mean_return`. Unidade: a dos valores.
            Intervalo: pelo menos 2 valores (com 1, os limites ficam NaN).

    Returns:
        tuple[float, float, float]: (média, limite inferior, limite superior), na unidade dos
            valores.

    Raises:
        ZeroDivisionError: Se `values` estiver vazio.
    """

    values = list(values)
    mean, std = mean_std(values)
    half = t_quantile(len(values) - 1) * std / math.sqrt(len(values))
    return mean, mean - half, mean + half


def compare(base, other) -> dict[str, float]:
    """Comparar `other` com `base` pelo t de Welch sobre as médias por seed.

    Args:
        base (Iterable[float]): Valores do grupo de referência, um por seed. Unidade: a dos valores,
            ex. unidades de aposta por mão. Intervalo: pelo menos 2 valores para haver teste.
        other (Iterable[float]): Valores do grupo comparado, um por seed. Unidade: a de `base`.
            Intervalo: pelo menos 2 valores para haver teste.

    Returns:
        dict[str, float]: `base` e `other` (médias), `diff` (`other - base`), `se` (erro-padrão da
            diferença), `low` e `high` (IC de 95% da diferença), `t`, `df` (graus de liberdade de
            Welch) e `p` (p-valor bilateral). Com menos de 2 valores num grupo, `t`, `df` e `p` são
            NaN e o IC reduz-se a `diff`.

    Raises:
        ZeroDivisionError: Se `base` ou `other` estiver vazio.
    """

    base, other = list(base), list(other)
    (mean_a, std_a), (mean_b, std_b) = mean_std(base), mean_std(other)
    diff = mean_b - mean_a
    se = math.sqrt(std_a**2 / len(base) + std_b**2 / len(other))
    t, df, p = welch_t_test(base, other)
    half = t_quantile(df) * se if se > 0 else 0.0
    return {"base": mean_a, "other": mean_b, "diff": diff, "se": se,
            "low": diff - half, "high": diff + half, "t": t, "df": df, "p": p}


def verdict(result: dict[str, float], expected: str) -> str:
    """Dar o veredito de uma hipótese a partir do resultado de `compare`.

    A diferença é significativa se `p < ALPHA` (0,05) e `|diff| > 2 * se`. Os critérios estão
    explicados em docs/resultados.md.

    Args:
        result (dict[str, float]): Saída de `compare`; usa `p`, `diff` e `se`. Unidade: a dos
            valores comparados. Intervalo: qualquer saída de `compare`.
        expected (str): Sentido esperado de `other` em relação a `base`. Unidade: sem unidade.
            Intervalo: "higher", "lower" ou "same" (hipótese de "não muda"); qualquer outro valor
            conta como "lower".

    Returns:
        str: "confirmada", "refutada" ou "dentro do ruído"; com `expected="same"`, "refutada" ou
            "dentro do ruído (compatível)".
    """

    significant = result["p"] < ALPHA and abs(result["diff"]) > 2 * result["se"]
    if expected == "same":
        return "refutada" if significant else "dentro do ruído (compatível)"
    if not significant:
        return "dentro do ruído"
    return "confirmada" if (result["diff"] > 0) == (expected == "higher") else "refutada"


# ------------------------------------------------------------------ política


def env_reachable_states(env_name: str):
    """Gerar os estados de decisão alcançáveis, com os campos da observação de `env_name`.

    Parte dos 280 estados de `reachable_states`. No double_down junta `can_double`: 1 na primeira
    decisão (2 cartas, sem 21 duro) e 0 com 3 ou mais cartas (soma dura ≥ 6, ou ≥ 13 com ás
    usável). No card_counting repete cada estado para os 11 índices da contagem verdadeira.

    Args:
        env_name (str): Ambiente. Unidade: sem unidade. Intervalo: qualquer string; só
            "double_down" e "card_counting" acrescentam um campo.

    Yields:
        tuple[int, ...]: (soma, carta do dealer, ás usável), mais `can_double` no double_down ou o
            índice da contagem (0 a 10) no card_counting.
    """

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
    """Construir a política de referência de `env_name` nos estados de decisão alcançáveis.

    Resolve por programação dinâmica o jogo de `REFERENCE[env_name]`. No finite_deck e no
    card_counting é a política ótima do original de baralho infinito, igual à basic strategy (o
    card_counting ignora a contagem). Fora do double_down usa a entrada `can_double = 0` da solução.

    Args:
        env_name (str): Ambiente. Unidade: sem unidade. Intervalo: qualquer chave de `REFERENCE`.

    Returns:
        dict[tuple[int, ...], int]: Estado (como em `env_reachable_states`) -> ação (0 parar,
            1 pedir carta, 2 dobrar).

    Raises:
        KeyError: Se `env_name` não for uma chave de `REFERENCE`.
    """

    game = REFERENCE[env_name][0]
    solved, _ = optimal_policy.solve(**optimal_policy.OPTIMAL.get(game, {}))
    # Sem double down, a decisão do original é a entrada can_double = 0 (ver evaluate.py).
    return {
        state: solved[state if env_name == "double_down" else (*state[:3], 0)]
        for state in env_reachable_states(env_name)
    }


def count_hits(policy: dict, env_name: str) -> int:
    """Contar os estados de decisão alcançáveis em que a política pede carta.

    Args:
        policy (dict): Estado -> ação, ex. de `load_policy`. Unidade: sem unidade. Intervalo: tem de
            ter todos os estados de `env_reachable_states(env_name)`.
        env_name (str): Ambiente da política. Unidade: sem unidade. Intervalo: qualquer string (ver
            `env_reachable_states`).

    Returns:
        int: Número de estados com a ação 1. Unidade: estados. Intervalo: 0 ao número de estados
            alcançáveis.

    Raises:
        KeyError: Se faltar em `policy` algum estado alcançável.
    """
    return sum(policy[state] == HIT for state in env_reachable_states(env_name))


def count_differences(policy: dict, reference: dict) -> int:
    """Contar os estados alcançáveis em que a política escolhe uma ação diferente da referência.

    Args:
        policy (dict): Estado -> ação. Unidade: sem unidade. Intervalo: tem de ter todos os estados
            de `reference`.
        reference (dict): Estado -> ação de referência, ex. de `optimal_table`; define os estados
            contados. Unidade: sem unidade. Intervalo: qualquer dicionário.

    Returns:
        int: Número de estados com ação diferente. Unidade: estados. Intervalo: 0 a
            `len(reference)`.

    Raises:
        KeyError: Se faltar em `policy` algum estado de `reference`.
    """

    return sum(policy[state] != action for state, action in reference.items())


def always_stands(policy: dict, env_name: str) -> bool:
    """Verificar se a política ficou presa em "parar sempre" nos estados alcançáveis.

    Args:
        policy (dict): Estado -> ação. Unidade: sem unidade. Intervalo: tem de ter os estados de
            `env_reachable_states(env_name)`.
        env_name (str): Ambiente da política. Unidade: sem unidade. Intervalo: qualquer string (ver
            `env_reachable_states`).

    Returns:
        bool: True se a ação for 0 (parar) em todos os estados alcançáveis.

    Raises:
        KeyError: Se faltar em `policy` um estado alcançável verificado antes do primeiro em que a
            ação não é parar.
    """

    return all(policy[state] == STAND for state in env_reachable_states(env_name))


def double_fraction(policy: dict, sums=(10, 11), dealers=range(2, 7)) -> float:
    """Calcular a fração de estados de primeira decisão em que a política dobra.

    Conta os estados `(soma, carta do dealer, 0, 1)`: soma dura em `sums`, sem ás usável, carta do
    dealer em `dealers` e `can_double = 1`. Por omissão, 10 e 11 contra 2 a 6, onde a política
    ótima dobra sempre.

    Args:
        policy (dict): Política do double_down, com chaves de 4 campos (ex. de `load_policy`).
            Unidade: sem unidade. Intervalo: tem de ter todos os estados contados.
        sums (Iterable[int]): Somas duras do jogador. Unidade: pontos. Intervalo: coleção não vazia
            de somas que existam em `policy`.
        dealers (Iterable[int]): Cartas visíveis do dealer. Unidade: pontos da carta (1 = ás).
            Intervalo: coleção não vazia e re-iterável de inteiros de 1 a 10.

    Returns:
        float: Fração de estados com a ação 2 (dobrar). Unidade: fração. Intervalo: 0 a 1.

    Raises:
        KeyError: Se faltar em `policy` algum estado `(soma, carta, 0, 1)` contado.
        ZeroDivisionError: Se `sums` ou `dealers` estiverem vazios.
    """

    states = [(s, d, 0, 1) for s in sums for d in dealers]
    return sum(policy[state] == DOUBLE for state in states) / len(states)


def majority_policy(policies: list[dict]) -> dict[tuple[int, ...], int]:
    """Juntar as políticas das seeds numa só, com a ação mais votada em cada estado.

    Em empate fica a ação de número mais baixo (0 parar, 1 pedir carta, 2 dobrar).

    Args:
        policies (list[dict]): Uma política por seed, estado -> ação. Unidade: sem unidade.
            Intervalo: lista não vazia; os estados são os da primeira, e as outras têm de os ter.

    Returns:
        dict[tuple[int, ...], int]: Estado -> ação mais votada.

    Raises:
        IndexError: Se `policies` estiver vazia.
        KeyError: Se alguma política não tiver um estado da primeira.
    """

    return {
        state: min(Counter(p[state] for p in policies).items(), key=lambda item: (-item[1], item[0]))[0]
        for state in policies[0]
    }


def exact_value(policy: dict, env_name: str) -> dict[str, float]:
    """Calcular o valor exato de uma política no baralho infinito, sem a sorte das mãos.

    Faz a conta da programação dinâmica com as ações da política em vez das melhores, com as regras
    de `optimal_policy.OPTIMAL[env_name]`. O retorno é a dinheiro real: não inclui a penalidade do
    hit_penalty. Dobrar não conta como carta pedida, porque nenhum dos ambientes com penalidade tem
    essa ação.

    Args:
        policy (dict): Estado -> ação, ex. de `load_policy` ou `optimal_table`. Unidade: sem
            unidade. Intervalo: chaves de 4 campos (com `can_double`) no double_down e de 3 nos
            outros, com todos os estados que a política alcança.
        env_name (str): Ambiente. Unidade: sem unidade. Intervalo: qualquer chave de `OPTIMAL`
            ("original", "hit_penalty", "dealer_h17" ou "double_down").

    Returns:
        dict[str, float]: `game`, o retorno esperado por mão (unidades de aposta; a dobrar conta a
            dobrar), e `hits`, o número esperado de cartas pedidas por mão (≥ 0).

    Raises:
        KeyError: Se `env_name` não for uma chave de `OPTIMAL`, ou se faltar em `policy` um estado
            que a política alcança.
    """

    rules = optimal_policy.OPTIMAL[env_name]
    can_double = rules.get("allow_double", False)
    cards = optimal_policy.CARD_PROBS
    totals = {"game": 0.0, "hits": 0.0}
    for dealer in range(1, 11):
        final = optimal_policy.dealer_distribution(dealer, rules.get("dealer_hits_soft_17", False))

        def stand(total):
            """Devolver o retorno esperado de parar com `total` contra a carta aberta `dealer`.

            Args:
                total (int): Soma do jogador. Unidade: pontos. Intervalo: inteiro de 4 a 21.

            Returns:
                float: Retorno esperado. Unidade: unidades de aposta. Intervalo: -1 a 1.
            """
            return sum(p * ((total > d) - (total < d)) for d, p in final.items())

        @lru_cache(maxsize=None)
        def play(total, ace, first):
            """Devolver o retorno e as cartas pedidas esperados até ao fim da mão, com a política.

            Args:
                total (int): Soma do jogador (o ás usável já conta 11). Unidade: pontos. Intervalo:
                    inteiro de 4 a 21.
                ace (int): 1 se a mão tiver ás usável, 0 se não. Unidade: sem unidade. Intervalo: 0
                    ou 1.
                first (bool): Se é a primeira decisão da mão (2 cartas), onde vale a regra do
                    natural e, no double_down, se pode dobrar. Unidade: sem unidade. Intervalo: True
                    ou False.

            Returns:
                tuple[float, float]: Retorno esperado (unidades de aposta; a dobrar conta a dobrar)
                    e número esperado de cartas pedidas (≥ 0).
            """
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
    """Calcular a maior taxa de vitórias possível no original, jogando só para ganhar mãos.

    Os empates contam como mãos não ganhas, por isso a política que maximiza vitórias não é a ótima
    em retorno.

    Returns:
        float: Probabilidade de ganhar a mão. Unidade: fração. Intervalo: 0 a 1.
    """

    cards, add = optimal_policy.CARD_PROBS, optimal_policy._add
    rate = 0.0
    for dealer, p_dealer in cards.items():
        final = optimal_policy.dealer_distribution(dealer)

        @lru_cache(maxsize=None)
        def best(total, ace):
            """Devolver a maior probabilidade de ganhar a partir daqui, entre parar e pedir carta.

            Args:
                total (int): Soma do jogador (o ás usável já conta 11). Unidade: pontos. Intervalo:
                    inteiro de 4 a 21.
                ace (int): 1 se a mão tiver ás usável, 0 se não. Unidade: sem unidade. Intervalo: 0
                    ou 1.

            Returns:
                float: Probabilidade de ganhar. Unidade: fração. Intervalo: 0 a 1.
            """
            return max(sum(p for d, p in final.items() if total > d), hit(total, ace))

        def hit(total, ace):
            """Devolver a probabilidade de ganhar ao pedir carta e depois jogar da melhor forma.

            Args:
                total (int): Soma do jogador (o ás usável já conta 11). Unidade: pontos. Intervalo:
                    inteiro de 4 a 21.
                ace (int): 1 se a mão tiver ás usável, 0 se não. Unidade: sem unidade. Intervalo: 0
                    ou 1.

            Returns:
                float: Probabilidade de ganhar (passar de 21 conta como perder). Unidade: fração.
                    Intervalo: 0 a 1.
            """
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
    """Trocar, dentro do `with`, as probabilidades das cartas do `solve` pelas do baralho viciado.

    As cartas de valor 10 ficam `p` × 50% menos prováveis, como no desafio `stacked_deck`. Altera no
    lugar `optimal_policy.CARD_PROBS` e `optimal_policy.DEALER_NATURAL` e limpa as caches de `solve`
    e `dealer_distribution`; à saída, mesmo com exceção, repõe os valores e volta a limpar as
    caches.

    Args:
        p (float): Intensidade do desafio. Unidade: sem unidade. Intervalo: 0 a 1 (não é validado
            aqui); com 0 as probabilidades ficam iguais às originais.

    Yields:
        None: O controlo passa ao bloco `with`, com as probabilidades trocadas.
    """

    saved = dict(optimal_policy.CARD_PROBS), dict(optimal_policy.DEALER_NATURAL)

    def install(probs, natural):
        """Instalar as probabilidades das cartas e do natural do dealer e limpar as caches.

        Args:
            probs (dict[int, float]): Probabilidade de cada carta, de 1 (ás) a 10. Unidade:
                probabilidade. Intervalo: valores entre 0 e 1 que somam 1.
            natural (dict[int, float]): Probabilidade de o dealer ter natural, por carta aberta.
                Unidade: probabilidade. Intervalo: valores entre 0 e 1.
        """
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
    """Resolver o original com o baralho viciado de intensidade `p`: política ótima e valor do jogo.

    Args:
        p (float): Intensidade do desafio. Unidade: sem unidade. Intervalo: 0 a 1 (ver
            `stacked_deck_probs`).

    Returns:
        tuple[dict[tuple[int, int, int], int], float]: Política ótima nos 280 estados de decisão
            do original, `(soma, carta do dealer, ás usável) -> ação` (0 parar, 1 pedir carta), e
            valor esperado do jogo em unidades de aposta por mão.
    """

    with stacked_deck_probs(p):
        solved, value = optimal_policy.solve()
    return {state: solved[(*state, 0)] for state in reachable_states()}, value


# ------------------------------------------------------------------ rapidez


def curve_speed(curve: pd.DataFrame, threshold: float) -> int | None:
    """Encontrar o passo de treino a partir do qual a curva fica sempre perto da referência.

    É o primeiro ponto a partir do qual todos os seguintes têm `mean_return >= reference -
    threshold`.

    Args:
        curve (pd.DataFrame): Pontos de um só treino, com as colunas `timesteps`, `mean_return` e
            `reference` (ex. um grupo de `load_curves`). Unidade: sem unidade. Intervalo: qualquer
            ordem de linhas; é ordenada por `timesteps`.
        threshold (float): Distância máxima abaixo da referência. Unidade: unidades de aposta por
            mão (0,01 = 1 p.p.). Intervalo: qualquer real; negativo exige ficar acima da referência.

    Returns:
        int | None: Passos de treino desse ponto, ou None se o último ponto ainda estiver abaixo
            (ou a curva estiver vazia).
    """

    reached = None
    for row in curve.sort_values("timesteps").itertuples():
        if row.mean_return >= row.reference - threshold:
            reached = reached if reached is not None else int(row.timesteps)
        else:
            reached = None
    return reached


def speed_table(curves: pd.DataFrame) -> pd.DataFrame:
    """Resumir a rapidez de aprendizagem de cada treino a partir das curvas de `load_curves`.

    Args:
        curves (pd.DataFrame): Saída de `load_curves` (colunas `env`, `algo`, `tag`, `seed`,
            `timesteps`, `mean_return` e `reference`). Unidade: sem unidade. Intervalo: qualquer
            saída de `load_curves`.

    Returns:
        pd.DataFrame: Uma linha por treino (`env`, `algo`, `tag`, `seed`) com `curve_mean` (média
            do `mean_return` da curva) e `gap` (média de `mean_return - reference`, negativa abaixo
            da referência), em unidades de aposta por mão, e `steps_2pp` e `steps_1pp` (passos de
            treino até ficar sempre a 2 e a 1 p.p. da referência, ver `curve_speed`; vazio se nunca
            chegar).
    """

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
