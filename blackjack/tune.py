"""Ajusta os hiperparâmetros do SB3 um de cada vez (Tarefa G) e resume os resultados em tabelas.

Uso:
    .venv/bin/python -m blackjack.tune grid --jobs 8
    .venv/bin/python -m blackjack.tune confirm --env double_down --ppo-hp gamma=1.0
    .venv/bin/python -m blackjack.tune confirm --env double_down --ppo-alt ent_coef=0.01
    .venv/bin/python -m blackjack.tune report
    .venv/bin/python -m blackjack.tune agreement
    .venv/bin/python -m blackjack.tune curves --points 20000 50000 100000 200000
"""

import argparse
import csv
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from blackjack.basic_strategy import basic_strategy_action
from blackjack.envs import ENVS
from blackjack.evaluate import make_run_name

# Um hiperparâmetro de cada vez: (nome, valor alternativo). O padrão do SB3 2.9.2 está em DEFAULTS.
GRID = {
    "ppo": [
        ("gamma", 1.0),
        ("learning_rate", 1e-3),
        ("ent_coef", 0.01),
    ],
    "dqn": [
        ("gamma", 1.0),
        ("learning_rate", 1e-3),
        ("exploration_fraction", 0.5),
        ("exploration_final_eps", 0.01),
        ("target_update_interval", 500),
        ("buffer_size", 50000),
    ],
    "a2c": [
        ("gamma", 1.0),
        ("learning_rate", 1e-4),
        ("ent_coef", 0.01),
        ("n_steps", 32),
    ],
}

DEFAULTS = {
    "ppo": {"gamma": 0.99, "learning_rate": 3e-4, "ent_coef": 0.0},
    "dqn": {
        "gamma": 0.99,
        "learning_rate": 1e-4,
        "exploration_fraction": 0.1,
        "exploration_final_eps": 0.05,
        "target_update_interval": 10000,
        "buffer_size": 1000000,
    },
    "a2c": {"gamma": 0.99, "learning_rate": 7e-4, "ent_coef": 0.0, "n_steps": 5},
}

TUNING_COLUMNS = ["env", "algo", "hp", "value", "seed", "mean_return"]
TAG_PREFIX = "tune"


@dataclass(frozen=True)
class Run:
    """Um treino do ajuste: ambiente, algoritmo, seed e os hiperparâmetros que mudam.

    É uma dataclass congelada: comparável e usável como chave de dicionário, o que permite
    tirar execuções repetidas com `dict.fromkeys`.

    Attributes:
        env (str): Nome do ambiente, chave de ENVS. Só de leitura.
        algo (str): Nome do algoritmo ("ppo", "dqn" ou "a2c"). Só de leitura.
        seed (int): Seed do treino, inteiro ≥ 0. Só de leitura.
        hp (str): "default", "chosen" ou o nome do hiperparâmetro alterado. Só de leitura.
        value (str): Valor alternativo em texto; vazio no padrão; "k=v;k=v" no escolhido.
            Só de leitura.
        hyperparams (tuple[tuple[str, object], ...]): Pares (nome, valor) passados ao
            construtor do algoritmo; vazio no padrão. Só de leitura.
        tag (str): Tag da execução nos nomes dos ficheiros (ver `tag`). Só de leitura.
        run_name (str): Nome da execução nos ficheiros de resultados. Só de leitura.
    """

    env: str
    algo: str
    seed: int
    hp: str  # "default", o nome do hiperparâmetro, ou "chosen"
    value: str  # valor alternativo em texto; vazio no padrão; "k=v;k=v" no escolhido
    hyperparams: tuple[tuple[str, object], ...] = ()

    @property
    def tag(self) -> str:
        """Devolver a tag que distingue esta execução nos nomes dos ficheiros.

        Returns:
            str: "tune-default" ou "tune-chosen"; nos outros casos `tune-<hp>-<value>`, com
                os "_" de `hp` trocados por "-", ex. "tune-learning-rate-0.001".
        """
        if self.hp in ("default", "chosen"):
            return f"{TAG_PREFIX}-{self.hp}"
        # A tag não aceita "_" (separa os campos do nome): learning_rate -> learning-rate.
        return f"{TAG_PREFIX}-{self.hp.replace('_', '-')}-{self.value}"

    @property
    def run_name(self) -> str:
        """Devolver o nome da execução, usado em todos os ficheiros de resultados e no log.

        Returns:
            str: `<env>_<algo>_s<seed>_<tag>` (ver `make_run_name`).

        Raises:
            ValueError: Se a tag tiver caracteres fora de letras, dígitos, "." e "-", ex. um
                `value` como "1e+20".
        """
        return make_run_name(self.env, self.algo, self.seed, self.tag)


def grid_runs(env: str = "original", algos=tuple(GRID), seeds: int = 3) -> list[Run]:
    """Montar as execuções da grelha: o padrão e uma por valor alternativo de GRID, por seed.

    Args:
        env (str): Ambiente onde treinar. Unidade: sem unidade. Intervalo: qualquer chave de
            ENVS (não é validado aqui).
        algos (Sequence[str]): Algoritmos a incluir. Unidade: sem unidade. Intervalo: chaves de
            GRID ("ppo", "dqn", "a2c"), sem repetições.
        seeds (int): Número de seeds; usa as seeds 0..seeds-1. Unidade: seeds. Intervalo:
            inteiro; com valores ≤ 0 não há execuções.

    Returns:
        list[Run]: Para cada algoritmo, `seeds` execuções do padrão e `seeds` por cada valor
            alternativo de GRID.

    Raises:
        ValueError: Se um algoritmo aparecer mais de uma vez em `algos`.
        KeyError: Se um algoritmo de `algos` não for uma chave de GRID.
    """

    if len(set(algos)) != len(algos):
        raise ValueError("Cada algoritmo só pode aparecer uma vez em --algos.")

    runs = []
    for algo in algos:
        configs = [("default", "", ())] + [
            (hp, str(value), ((hp, value),)) for hp, value in GRID[algo]
        ]
        for hp, value, hyperparams in configs:
            for seed in range(seeds):
                runs.append(Run(env, algo, seed, hp, value, hyperparams))
    return runs


def confirm_runs(
    env: str,
    chosen: dict[str, dict],
    seeds: int = 3,
    alternatives: dict[str, dict] | None = None,
) -> list[Run]:
    """Montar as execuções que comparam, noutro ambiente, o padrão com a configuração escolhida.

    Um algoritmo sem nenhum valor escolhido fora do padrão não tem nada a confirmar e fica de
    fora. `alternatives` acrescenta valores explícitos, cada um comparado sozinho com o padrão
    (como na grelha): serve quando a escolhida é a própria configuração padrão. O padrão de
    cada algoritmo e seed aparece uma só vez na lista.

    Args:
        env (str): Ambiente onde confirmar. Unidade: sem unidade. Intervalo: qualquer chave de
            ENVS (não é validado aqui).
        chosen (dict[str, dict]): Algoritmo -> {hiperparâmetro: valor} escolhidos, treinados
            juntos numa execução "chosen". Unidade: sem unidade. Intervalo: valores
            hasheáveis; um dicionário vazio deixa o algoritmo de fora.
        seeds (int): Número de seeds; usa as seeds 0..seeds-1. Unidade: seeds. Intervalo:
            inteiro; com valores ≤ 0 não há execuções.
        alternatives (dict[str, dict] | None): Algoritmo -> {hiperparâmetro: valor}, cada par
            treinado sozinho. Unidade: sem unidade. Intervalo: valores hasheáveis, ou None
            para nenhum.

    Returns:
        list[Run]: Execuções sem repetições, pela ordem em que foram geradas; vazia se não
            houver nada a confirmar.
    """

    runs = []
    for algo, hyperparams in chosen.items():
        if not hyperparams:
            continue
        value = ";".join(f"{k}={v}" for k, v in hyperparams.items())
        for seed in range(seeds):
            runs.append(Run(env, algo, seed, "default", ""))
            runs.append(Run(env, algo, seed, "chosen", value, tuple(hyperparams.items())))
    for algo, hyperparams in (alternatives or {}).items():
        for hp, value in hyperparams.items():
            for seed in range(seeds):
                runs.append(Run(env, algo, seed, "default", ""))
                runs.append(Run(env, algo, seed, hp, str(value), ((hp, value),)))
    # O padrão de cada algoritmo e seed só se treina uma vez.
    return list(dict.fromkeys(runs))


# ------------------------------------------------------------------ execução


def eval_path(results_dir: Path, run: Run) -> Path:
    """Devolver o caminho do CSV de avaliação de uma execução.

    Args:
        results_dir (Path): Pasta dos resultados. Unidade: sem unidade. Intervalo: qualquer
            caminho.
        run (Run): Execução. Unidade: sem unidade. Intervalo: qualquer `Run` com tag válida.

    Returns:
        Path: `results_dir/eval/<run_name>.csv` (pode não existir).
    """
    return results_dir / "eval" / f"{run.run_name}.csv"


def read_eval(results_dir: Path, run: Run) -> dict | None:
    """Ler a primeira linha do CSV de avaliação de uma execução, se existir.

    Args:
        results_dir (Path): Pasta dos resultados. Unidade: sem unidade. Intervalo: qualquer
            caminho.
        run (Run): Execução. Unidade: sem unidade. Intervalo: qualquer `Run` com tag válida.

    Returns:
        dict | None: Coluna -> valor em texto (ex. "episodes", "mean_return"), ou None se o
            ficheiro não existir ou não tiver linhas.
    """
    path = eval_path(results_dir, run)
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return rows[0] if rows else None


def is_done(results_dir: Path, run: Run, episodes: int) -> bool:
    """Indicar se a execução já foi treinada e avaliada, para retomar um ajuste interrompido.

    A execução é reconhecida só pelo nome do CSV de avaliação e pelo número de mãos avaliadas.
    O orçamento de treino fica fora desta verificação, e configurações diferentes de
    `confirm --ppo-hp`, `--dqn-hp` ou `--a2c-hp` partilham a tag `tune-chosen`: use outro
    `--results-dir` quando mudar o orçamento ou a configuração escolhida.

    Args:
        results_dir (Path): Pasta dos resultados. Unidade: sem unidade. Intervalo: qualquer
            caminho.
        run (Run): Execução. Unidade: sem unidade. Intervalo: qualquer `Run` com tag válida.
        episodes (int): Número de mãos de avaliação pedido. Unidade: mãos. Intervalo:
            inteiro ≥ 1.

    Returns:
        bool: True se o CSV de avaliação existir e tiver `episodes` igual ao pedido.
    """

    row = read_eval(results_dir, run)
    return row is not None and int(row["episodes"]) == episodes


def redirect_output(log_path: Path) -> None:
    """Redirecionar o stdout e o stderr deste processo para um ficheiro de log.

    Cria a pasta do log se faltar e apaga o conteúdo anterior do ficheiro.

    Args:
        log_path (Path): Ficheiro de log. Unidade: sem unidade. Intervalo: qualquer caminho
            com permissão de escrita.
    """

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", encoding="utf-8")
    # Redireciona os descritores do processo (não só o sys.stdout), para apanhar tudo o que o SB3 e o torch escrevem.
    os.dup2(log.fileno(), sys.stdout.fileno())
    os.dup2(log.fileno(), sys.stderr.fileno())


def run_one(run: Run, timesteps: int, episodes: int, results_dir: Path, log_dir: Path) -> str:
    """Treinar e avaliar uma execução, com a saída do processo no seu log.

    Feita para correr num processo próprio (ver `run_parallel`), porque redireciona o stdout e
    o stderr do processo inteiro para `log_dir/<run_name>.log`.

    Args:
        run (Run): Execução a treinar. Unidade: sem unidade. Intervalo: qualquer `Run` com
            tag válida.
        timesteps (int): Orçamento de treino. Unidade: passos de treino. Intervalo:
            inteiro ≥ 1.
        episodes (int): Mãos jogadas na avaliação final. Unidade: mãos. Intervalo:
            inteiro ≥ 1.
        results_dir (Path): Pasta dos resultados (modelos, curvas, avaliação). Unidade: sem
            unidade. Intervalo: qualquer caminho.
        log_dir (Path): Pasta dos logs. Unidade: sem unidade. Intervalo: qualquer caminho.

    Returns:
        str: O `run_name` da execução.
    """

    redirect_output(log_dir / f"{run.run_name}.log")

    from blackjack.evaluate import evaluate_model
    from blackjack.train import train

    hyperparams = dict(run.hyperparams)
    print(f"{run.run_name}: hyperparams={hyperparams} timesteps={timesteps} episodes={episodes}", flush=True)
    train(run.env, run.algo, run.seed, timesteps, results_dir=results_dir, hyperparams=hyperparams, tag=run.tag)
    metrics, _ = evaluate_model(run.env, run.algo, run.seed, episodes, results_dir=results_dir, tag=run.tag)
    print(f"mean_return={metrics['mean_return']:.5f}", flush=True)
    sys.stdout.flush()
    return run.run_name


def run_parallel(pending: list, worker, args: tuple, jobs: int, log_dir: Path, status) -> list:
    """Correr `worker(tarefa, *args)` para cada tarefa em processos novos, `jobs` de cada vez.

    Cada tarefa corre num processo criado com "spawn", um por tarefa. Uma tarefa que falha não
    para as outras. Ao fim de cada uma, mostra o progresso e o tempo estimado em falta.

    Args:
        pending (list): Tarefas a correr, cada uma com um atributo `run_name` (dá o nome ao
            log). Unidade: sem unidade. Intervalo: qualquer lista; vazia não faz nada.
        worker (Callable): Função chamada como `worker(tarefa, *args)` noutro processo.
            Unidade: sem unidade. Intervalo: função de nível de módulo (tem de passar por
            pickle).
        args (tuple): Argumentos extra passados a `worker` depois da tarefa. Unidade: sem
            unidade. Intervalo: valores que passem por pickle.
        jobs (int): Número máximo de processos em simultâneo. Unidade: processos. Intervalo:
            inteiro ≥ 1.
        log_dir (Path): Pasta dos logs, só usada na mensagem de falha. Unidade: sem unidade.
            Intervalo: qualquer caminho.
        status (Callable): `status(tarefa)` devolve o texto a mostrar quando a tarefa acaba
            bem. Unidade: sem unidade. Intervalo: qualquer função que aceite uma tarefa.

    Returns:
        list: Tarefas cujo `worker` ou `status` lançou uma exceção; vazia se todas correram
            bem.
    """

    failed = []
    if not pending:
        return failed

    start = time.time()
    # spawn e max_tasks_per_child=1: um processo novo por treino, sem herdar o estado do torch do processo principal.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=context, max_tasks_per_child=1) as pool:
        futures = {pool.submit(worker, task, *args): task for task in pending}
        for done, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            elapsed = time.time() - start
            eta = elapsed / done * (len(pending) - done)
            try:
                future.result()
                text = status(task)
            except Exception as error:  # uma tarefa que falha não para as outras
                failed.append(task)
                text = f"FALHOU: {error!r} (ver {log_dir / (task.run_name + '.log')})"
            print(
                f"[{done}/{len(pending)}] {task.run_name} {text} | "
                f"{elapsed / 60:.1f} min, faltam ~{eta / 60:.0f} min",
                flush=True,
            )
    return failed


def run_all(
    runs: list[Run],
    timesteps: int,
    episodes: int,
    jobs: int,
    results_dir: Path,
    log_dir: Path,
) -> list[Run]:
    """Treinar e avaliar em paralelo as execuções que ainda não estão feitas.

    Salta as execuções para as quais `is_done` é True e corre as restantes com `run_one`,
    `jobs` de cada vez.

    Args:
        runs (list[Run]): Execuções pedidas. Unidade: sem unidade. Intervalo: qualquer lista.
        timesteps (int): Orçamento de treino de cada execução. Unidade: passos de treino.
            Intervalo: inteiro ≥ 1.
        episodes (int): Mãos jogadas na avaliação final de cada modelo. Unidade: mãos.
            Intervalo: inteiro ≥ 1.
        jobs (int): Número máximo de treinos em simultâneo. Unidade: processos. Intervalo:
            inteiro ≥ 1.
        results_dir (Path): Pasta dos resultados. Unidade: sem unidade. Intervalo: qualquer
            caminho.
        log_dir (Path): Pasta dos logs de cada treino. Unidade: sem unidade. Intervalo:
            qualquer caminho.

    Returns:
        list[Run]: Execuções que falharam; vazia se todas correram bem.
    """

    pending = [run for run in runs if not is_done(results_dir, run, episodes)]
    skipped = len(runs) - len(pending)
    print(f"{len(runs)} treinos: {skipped} já feitos, {len(pending)} a correr com {jobs} em paralelo", flush=True)

    return run_parallel(
        pending,
        run_one,
        (timesteps, episodes, results_dir, log_dir),
        jobs,
        log_dir,
        status=lambda run: f"mean_return={float(read_eval(results_dir, run)['mean_return']):+.4f}",
    )


def update_tuning_csv(results_dir: Path, runs: list[Run]) -> Path:
    """Gravar `tuning.csv` com o `mean_return` de cada execução, lido de `eval/`.

    O `main` chama-a no processo principal, depois de todos os treinos acabarem. Linhas de
    chamadas anteriores (ex.: o grid, ao correr o confirm) ficam; uma execução repetida
    substitui a sua linha. Execuções sem CSV de avaliação ficam de fora.

    Args:
        results_dir (Path): Pasta dos resultados, onde estão `eval/` e `tuning.csv`. Unidade:
            sem unidade. Intervalo: qualquer caminho.
        runs (list[Run]): Execuções a acrescentar ou atualizar. Unidade: sem unidade.
            Intervalo: qualquer lista.

    Returns:
        Path: Caminho de `results_dir/tuning.csv`.
    """

    path = results_dir / "tuning.csv"
    rows = {}
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                rows[(row["env"], row["algo"], row["hp"], row["value"], row["seed"])] = row

    for run in runs:
        evaluation = read_eval(results_dir, run)
        if evaluation is None:
            continue
        key = (run.env, run.algo, run.hp, run.value, str(run.seed))
        rows[key] = dict(zip(TUNING_COLUMNS, [*key, evaluation["mean_return"]]))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TUNING_COLUMNS)
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda r: (r["env"], r["algo"], r["hp"] != "default", r["hp"], r["value"], int(r["seed"]))))
    return path


# ------------------------------------------------------------------ estatística


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Calcular a fração contínua da função beta incompleta pelo método de Lentz.

    Para com uma tolerância relativa de 1e-14 ou ao fim de 299 iterações.

    Args:
        a (float): Primeiro parâmetro da beta. Unidade: sem unidade. Intervalo: real > 0.
        b (float): Segundo parâmetro da beta. Unidade: sem unidade. Intervalo: real > 0.
        x (float): Ponto de avaliação. Unidade: sem unidade. Intervalo: 0 < x < 1.

    Returns:
        float: Valor da fração contínua, usado por `regularized_incomplete_beta`.
    """

    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    result = d
    for m in range(1, 300):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            result *= d * c
        if abs(d * c - 1.0) < 1e-14:
            break
    return result


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Calcular a beta incompleta regularizada I_x(a, b), para a cauda da t de Student.

    Existe porque o scipy não está nas dependências.

    Args:
        a (float): Primeiro parâmetro. Unidade: sem unidade. Intervalo: real > 0.
        b (float): Segundo parâmetro. Unidade: sem unidade. Intervalo: real > 0.
        x (float): Ponto de avaliação. Unidade: sem unidade. Intervalo: qualquer real; ≤ 0
            devolve 0 e ≥ 1 devolve 1.

    Returns:
        float: I_x(a, b), entre 0 e 1.
    """

    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(log_front) * _beta_continued_fraction(a, b, x) / a
    return 1.0 - math.exp(log_front) * _beta_continued_fraction(b, a, 1 - x) / b


def mean_std(values: list[float]) -> tuple[float, float]:
    """Calcular a média e o desvio-padrão amostral (com n - 1) de uma lista de valores.

    Args:
        values (list[float]): Valores. Unidade: a dos valores (ex. unidades de aposta).
            Intervalo: lista não vazia de reais.

    Returns:
        tuple[float, float]: (média, desvio-padrão), na unidade dos valores; o desvio é NaN
            com menos de 2 valores.

    Raises:
        ZeroDivisionError: Se `values` estiver vazia.
    """

    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, float("nan")
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def welch_t_test(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """Aplicar o teste t de Welch bilateral a duas amostras, ex. médias por seed de 2 configurações.

    Args:
        a (list[float]): Amostra de referência (ex. o padrão). Unidade: a dos valores (ex.
            unidades de aposta). Intervalo: lista de reais; com menos de 2 não há teste.
        b (list[float]): Amostra comparada (ex. a alternativa). Unidade: a mesma de `a`.
            Intervalo: lista de reais; com menos de 2 não há teste.

    Returns:
        tuple[float, float, float]: (t, graus de liberdade, p-valor entre 0 e 1), com t > 0
            quando `b` tem média maior que `a`. Tudo NaN se alguma amostra tiver menos de 2
            valores; se as duas variâncias forem 0, t e graus de liberdade são NaN e o
            p-valor é 1.0 com médias iguais ou 0.0 com médias diferentes.
    """

    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan"), float("nan")  # sem variância não há teste

    mean_a, std_a = mean_std(a)
    mean_b, std_b = mean_std(b)
    var_a, var_b = std_a**2 / len(a), std_b**2 / len(b)
    se2 = var_a + var_b
    if se2 == 0:
        return float("nan"), float("nan"), 1.0 if mean_a == mean_b else 0.0
    t = (mean_b - mean_a) / math.sqrt(se2)
    df = se2**2 / (var_a**2 / (len(a) - 1) + var_b**2 / (len(b) - 1))
    p = regularized_incomplete_beta(df / 2, 0.5, df / (df + t * t))
    return t, df, p


# ------------------------------------------------------------------ relatórios


def read_tuning(results_dir: Path) -> list[dict]:
    """Ler todas as linhas de `tuning.csv`.

    Args:
        results_dir (Path): Pasta dos resultados. Unidade: sem unidade. Intervalo: qualquer
            caminho.

    Returns:
        list[dict]: Uma linha por execução, com as colunas de TUNING_COLUMNS em texto.

    Raises:
        FileNotFoundError: Se `results_dir/tuning.csv` não existir.
    """
    path = results_dir / "tuning.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe: corra primeiro o comando grid")
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def group_returns(rows: list[dict], env: str) -> dict[tuple[str, str, str], list[float]]:
    """Agrupar o `mean_return` das linhas de um ambiente por configuração.

    Args:
        rows (list[dict]): Linhas de `tuning.csv` (ver `read_tuning`). Unidade: sem unidade.
            Intervalo: qualquer lista dessas linhas.
        env (str): Ambiente a filtrar. Unidade: sem unidade. Intervalo: qualquer string;
            sem linhas correspondentes devolve um dicionário vazio.

    Returns:
        dict[tuple[str, str, str], list[float]]: (algo, hp, value) -> lista de `mean_return`,
            uma por seed, em unidades de aposta por mão.
    """

    groups: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        if row["env"] == env:
            groups.setdefault((row["algo"], row["hp"], row["value"]), []).append(float(row["mean_return"]))
    return groups


def report(results_dir: Path, env: str, alpha: float = 0.05) -> str:
    """Montar a tabela em markdown com média ± desvio, diferença e p-valor contra o padrão.

    Critério (decidido para a Tarefa G): fica o padrão, a menos que a alternativa tenha média
    maior e p < alpha no t de Welch sobre as médias por seed. Algoritmos sem linhas do padrão
    ficam de fora.

    Args:
        results_dir (Path): Pasta dos resultados, com `tuning.csv`. Unidade: sem unidade.
            Intervalo: qualquer caminho.
        env (str): Ambiente do relatório. Unidade: sem unidade. Intervalo: qualquer chave de
            ENVS presente em `tuning.csv`.
        alpha (float): Nível de significância. Unidade: probabilidade. Intervalo: 0 < alpha < 1.

    Returns:
        str: Tabela em markdown, com a diferença contra o padrão em pontos percentuais
            (centésimas de unidade de aposta por mão).

    Raises:
        FileNotFoundError: Se `results_dir/tuning.csv` não existir.
    """

    groups = group_returns(read_tuning(results_dir), env)
    lines = [
        f"Ambiente: {env}. Média ± desvio-padrão entre seeds do mean_return (avaliação determinística).",
        "",
        "| Algoritmo | Hiperparâmetro | Valor | Seeds | Média ± desvio | Dif. vs padrão (p.p.) | p (Welch) | Decisão |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for algo in GRID:
        default = groups.get((algo, "default", ""))
        if not default:
            continue
        mean, std = mean_std(default)
        lines.append(f"| {algo.upper()} | (padrão) | | {len(default)} | {mean:+.4f} ± {std:.4f} | | | |")
        for (group_algo, hp, value), returns in sorted(groups.items()):
            if group_algo != algo or hp == "default":
                continue
            alt_mean, alt_std = mean_std(returns)
            _, _, p = welch_t_test(default, returns)
            better = alt_mean > mean and p < alpha
            decision = "mudar" if better else "manter padrão"
            label = f"{hp} (padrão {DEFAULTS[algo].get(hp)})" if hp in DEFAULTS[algo] else hp
            lines.append(
                f"| {algo.upper()} | {label} | {value} | {len(returns)} | {alt_mean:+.4f} ± {alt_std:.4f} | "
                f"{(alt_mean - mean) * 100:+.2f} | {p:.3f} | {decision} |"
            )
    return "\n".join(lines)


def reachable_states():
    """Gerar os 280 estados em que o jogador decide, para medir a concordância com a basic strategy.

    São as somas duras 4–21 e as somas com ás usável 12–21, cada uma × 10 cartas do dealer.

    Yields:
        tuple[int, int, int]: (soma do jogador 4–21, carta visível do dealer 1–10 com ás = 1,
            ás usável 0 ou 1).
    """

    for usable_ace, sums in ((0, range(4, 22)), (1, range(12, 22))):
        for player_sum in sums:
            for dealer_card in range(1, 11):
                yield player_sum, dealer_card, usable_ace


def basic_strategy_agreement(policy_csv: Path) -> dict[int, float]:
    """Medir a fração dos estados alcançáveis em que a política coincide com a basic strategy.

    Args:
        policy_csv (Path): CSV da política com as colunas `player_sum`, `dealer_card`,
            `usable_ace` e `action`. Unidade: sem unidade. Intervalo: ficheiro de
            `results/policies/` do ambiente original.

    Returns:
        dict[int, float]: Ás usável (0 ou 1) -> fração de concordância, entre 0 e 1.

    Raises:
        FileNotFoundError: Se `policy_csv` não existir.
        KeyError: Se o CSV não tiver algum dos 280 estados de `reachable_states`.
    """

    with policy_csv.open(encoding="utf-8") as file:
        actions = {
            (int(r["player_sum"]), int(r["dealer_card"]), int(r["usable_ace"])): int(r["action"])
            for r in csv.DictReader(file)
        }
    agree = {0: [], 1: []}
    for state in reachable_states():
        agree[state[2]].append(actions[state] == basic_strategy_action(*state))
    return {ace: sum(hits) / len(hits) for ace, hits in agree.items()}


def agreement(results_dir: Path, env: str = "original") -> str:
    """Montar a tabela em markdown da concordância com a basic strategy, média das seeds.

    Para cada algoritmo mostra o padrão e a configuração com maior média de `mean_return`
    (que pode ser o próprio padrão).

    Args:
        results_dir (Path): Pasta dos resultados, com `tuning.csv` e `policies/`. Unidade: sem
            unidade. Intervalo: qualquer caminho.
        env (str): Ambiente. Unidade: sem unidade. Intervalo: só "original".

    Returns:
        str: Tabela em markdown com a média do retorno e a concordância (em %) sem e com
            ás usável.

    Raises:
        ValueError: Se `env` não for "original".
        FileNotFoundError: Se faltar `tuning.csv` ou o CSV da política de alguma seed.
        KeyError: Se o CSV de uma política não tiver algum dos 280 estados alcançáveis.
    """

    if env != "original":
        raise ValueError("A concordância com a estratégia básica só está definida para o ambiente original.")

    groups = group_returns(read_tuning(results_dir), env)
    lines = [
        "| Algoritmo | Configuração | Média do retorno | Concordância sem ás usável | Concordância com ás usável |",
        "| --- | --- | --- | --- | --- |",
    ]
    for algo in GRID:
        configs = {key: values for key, values in groups.items() if key[0] == algo}
        if not configs:
            continue
        best = max(configs, key=lambda key: mean_std(configs[key])[0])
        for label, key in (("padrão", (algo, "default", "")), ("melhor", best)):
            if key not in configs:
                continue
            _, hp, value = key
            run_hp = (hp, value)
            fractions = {0: [], 1: []}
            seeds = [int(r["seed"]) for r in read_tuning(results_dir)
                     if (r["env"], r["algo"], r["hp"], r["value"]) == (env, *key)]
            for seed in seeds:
                run = Run(env, algo, seed, *run_hp)
                result = basic_strategy_agreement(results_dir / "policies" / f"{run.run_name}.csv")
                for ace in (0, 1):
                    fractions[ace].append(result[ace])
            name = "padrão" if hp == "default" else f"{hp}={value}"
            lines.append(
                f"| {algo.upper()} | {label}: {name} | {mean_std(configs[key])[0]:+.4f} | "
                f"{100 * mean_std(fractions[0])[0]:.1f}% | {100 * mean_std(fractions[1])[0]:.1f}% |"
            )
    return "\n".join(lines)


def curve_value_at(curve_csv: Path, timesteps: int) -> float | None:
    """Ler o retorno da curva de aprendizagem no último ponto até `timesteps` passos.

    Args:
        curve_csv (Path): CSV da curva com as colunas `timesteps` e `mean_return`. Unidade:
            sem unidade. Intervalo: ficheiro de `results/curves/`.
        timesteps (int): Limite superior dos pontos considerados. Unidade: passos de treino.
            Intervalo: inteiro ≥ 0.

    Returns:
        float | None: `mean_return` desse ponto, em unidades de aposta por mão, ou None se
            nenhum ponto tiver `timesteps` ≤ ao pedido.

    Raises:
        FileNotFoundError: Se `curve_csv` não existir.
    """

    value = None
    with curve_csv.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if int(row["timesteps"]) <= timesteps:
                value = float(row["mean_return"])
    return value


def curves(results_dir: Path, env: str, points: list[int]) -> str:
    """Montar a tabela em markdown do retorno da curva de aprendizagem em cada ponto pedido.

    A curva é a avaliação periódica do train.py (10 mil mãos por ponto, política determinística),
    por isso cada ponto tem um erro padrão de ~1 p.p. por seed: só diferenças grandes contam.
    Seeds sem curva ou sem ponto até ao limite ficam de fora; uma célula sem nenhuma mostra "—".

    Args:
        results_dir (Path): Pasta dos resultados, com `tuning.csv` e `curves/`. Unidade: sem
            unidade. Intervalo: qualquer caminho.
        env (str): Ambiente da tabela. Unidade: sem unidade. Intervalo: qualquer chave de
            ENVS presente em `tuning.csv`.
        points (list[int]): Pontos do treino a mostrar, um por coluna. Unidade: passos de
            treino. Intervalo: inteiros ≥ 0.

    Returns:
        str: Tabela em markdown, com média ± desvio das seeds (só a média se houver uma).

    Raises:
        FileNotFoundError: Se `results_dir/tuning.csv` não existir.
        ValueError: Se `tuning.csv` tiver um algoritmo que não seja chave de GRID.
    """

    rows = [r for r in read_tuning(results_dir) if r["env"] == env]
    configs: dict[tuple[str, str, str], list[int]] = {}
    for row in rows:
        configs.setdefault((row["algo"], row["hp"], row["value"]), []).append(int(row["seed"]))

    header = " | ".join(f"{point // 1000}k" for point in points)
    lines = [
        f"Ambiente: {env}. Retorno da curva de aprendizagem (média ± desvio das seeds) em cada número de passos.",
        "",
        f"| Algoritmo | Configuração | {header} |",
        "| --- | --- | " + " | ".join("---" for _ in points) + " |",
    ]
    order = sorted(configs, key=lambda key: (list(GRID).index(key[0]), key[1] != "default", key[1], key[2]))
    for algo, hp, value in order:
        cells = []
        for point in points:
            values = []
            for seed in sorted(configs[(algo, hp, value)]):
                run = Run(env, algo, seed, hp, value)
                path = results_dir / "curves" / f"{run.run_name}.csv"
                if path.exists():
                    v = curve_value_at(path, point)
                    if v is not None:
                        values.append(v)
            if values:
                mean, std = mean_std(values)
                cells.append(f"{mean:+.4f} ± {std:.4f}" if len(values) > 1 else f"{mean:+.4f}")
            else:
                cells.append("—")
        name = "padrão" if hp == "default" else f"{hp}={value}"
        lines.append(f"| {algo.upper()} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    """Executar um comando do ajuste a partir da linha de comandos.

    Comandos:
        grid       treina e avalia a grelha (padrão + uma configuração por valor alternativo)
        confirm    compara a configuração padrão com a escolhida noutro ambiente (ex.: double_down)
        report     tabela média ± desvio por valor, com o p-valor de Welch contra o padrão
        agreement  concordância da política com a basic strategy nos estados alcançáveis
        curves     retorno da curva de aprendizagem em alguns pontos do treino, média das seeds

    `grid` e `confirm` atualizam `tuning.csv` no fim; os outros só imprimem uma tabela.

    Args:
        argv (list[str] | None): Argumentos da linha de comandos, sem o nome do programa.
            Unidade: sem unidade. Intervalo: qualquer lista; None usa `sys.argv[1:]`.

    Returns:
        int: Código de saída: 0 se correu bem, 1 se algum treino falhou.

    Raises:
        SystemExit: Se os argumentos forem inválidos, `--jobs`, `--seeds`, `--timesteps` ou
            `--episodes` for menor que 1, um `--<algo>-hp`/`--<algo>-alt` não tiver a forma
            chave=valor, ou o `confirm` não tiver nada a confirmar.
        FileNotFoundError: Se `report`, `agreement` ou `curves` não encontrarem `tuning.csv`.
    """
    from blackjack.train import parse_hp

    parser = argparse.ArgumentParser(description="Ajuste de hiperparâmetros (Tarefa G).")
    commands = parser.add_subparsers(dest="command", required=True)

    def add_run_args(sub):
        """Acrescentar a um subcomando os argumentos comuns de treino e avaliação.

        Acrescenta `--seeds`, `--timesteps`, `--episodes`, `--jobs` e `--results-dir`.

        Args:
            sub (argparse.ArgumentParser): Parser do subcomando (`grid` ou `confirm`).
                Unidade: sem unidade. Intervalo: qualquer parser sem estes argumentos.
        """
        sub.add_argument("--seeds", type=int, default=3, help="seeds 0..N-1 (padrão 3)")
        sub.add_argument("--timesteps", type=int, default=200000)
        sub.add_argument("--episodes", type=int, default=1000000, help="mãos de avaliação por modelo")
        sub.add_argument("--jobs", type=int, default=os.cpu_count(), help="treinos em paralelo (padrão: número de CPUs)")
        sub.add_argument("--results-dir", type=Path, default=Path("results"))

    grid = commands.add_parser("grid", help="treina e avalia a grelha de GRID")
    grid.add_argument("--env", choices=ENVS.keys(), default="original")
    grid.add_argument("--algos", nargs="+", choices=list(GRID), default=list(GRID))
    add_run_args(grid)

    confirm = commands.add_parser("confirm", help="padrão contra escolhida noutro ambiente")
    confirm.add_argument("--env", choices=ENVS.keys(), required=True)
    confirm.add_argument("--ppo-hp", action="append", metavar="KEY=VALUE", help="valores escolhidos para o PPO")
    confirm.add_argument("--dqn-hp", action="append", metavar="KEY=VALUE", help="valores escolhidos para o DQN")
    confirm.add_argument("--ppo-alt", action="append", metavar="KEY=VALUE", help="alternativa do PPO, comparada sozinha com o padrão")
    confirm.add_argument("--dqn-alt", action="append", metavar="KEY=VALUE", help="alternativa do DQN, comparada sozinha com o padrão")
    confirm.add_argument("--a2c-hp", action="append", metavar="KEY=VALUE", help="valores escolhidos para o A2C")
    confirm.add_argument("--a2c-alt", action="append", metavar="KEY=VALUE", help="alternativa do A2C, comparada sozinha com o padrão")
    add_run_args(confirm)

    for name, help_text in (("report", "tabela média ± desvio e p-valor"), ("agreement", "concordância com a basic strategy")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--env", choices=("original",) if name == "agreement" else ENVS.keys(), default="original")
        sub.add_argument("--results-dir", type=Path, default=Path("results"))

    curves_parser = commands.add_parser("curves", help="retorno da curva de aprendizagem em alguns pontos")
    curves_parser.add_argument("--env", choices=ENVS.keys(), default="original")
    curves_parser.add_argument("--points", type=int, nargs="+", default=[20000, 50000, 100000, 200000])
    curves_parser.add_argument("--results-dir", type=Path, default=Path("results"))

    args = parser.parse_args(argv)

    if args.command == "curves":
        print(curves(args.results_dir, args.env, args.points))
        return 0
    if args.command == "report":
        print(report(args.results_dir, args.env))
        return 0
    if args.command == "agreement":
        print(agreement(args.results_dir, args.env))
        return 0

    if args.jobs < 1 or args.seeds < 1 or args.timesteps < 1 or args.episodes < 1:
        parser.error("--jobs, --seeds, --timesteps e --episodes têm de ser pelo menos 1")

    if args.command == "grid":
        try:
            runs = grid_runs(args.env, args.algos, args.seeds)
        except ValueError as error:
            parser.error(str(error))
    else:
        try:
            chosen = {algo: parse_hp(getattr(args, f"{algo}_hp")) for algo in GRID}
            alternatives = {algo: parse_hp(getattr(args, f"{algo}_alt")) for algo in GRID}
        except ValueError as error:
            parser.error(str(error))
        runs = confirm_runs(args.env, chosen, args.seeds, alternatives)
        if not runs:
            parser.error("nada a confirmar: indique --<algo>-hp ou --<algo>-alt (ppo, dqn, a2c)")

    failed = run_all(
        runs,
        timesteps=args.timesteps,
        episodes=args.episodes,
        jobs=args.jobs,
        results_dir=args.results_dir,
        log_dir=args.results_dir / "logs",
    )
    path = update_tuning_csv(args.results_dir, runs)
    print(f"{path} atualizado", flush=True)
    if failed:
        print(f"{len(failed)} treinos falharam: {[run.run_name for run in failed]}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
