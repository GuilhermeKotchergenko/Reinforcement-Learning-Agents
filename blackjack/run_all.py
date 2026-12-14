"""Treinar e avaliar, com retoma e em paralelo, tudo o que entra na comparação final (Tarefa I).

Uso:
    .venv/bin/python -m blackjack.run_all --jobs 6
    .venv/bin/python -m blackjack.run_all --envs original double_down --seeds 2
    .venv/bin/python -m blackjack.run_all --stages challenges --jobs 6
"""

import argparse
import csv
import math
import os
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

from blackjack.challenges import CHALLENGES
from blackjack.envs import ENVS
from blackjack.evaluate import make_run_name
from blackjack.optimal_policy import OPTIMAL
from blackjack.tune import read_eval, redirect_output, run_parallel

# Os casino* ficam fora por omissão: são caso de estudo (docs/casino.md).
FINAL_ENVS = ("original", "hit_penalty", "dealer_h17", "double_down", "finite_deck", "card_counting")
ALGOS = ("ppo", "a2c", "dqn")
# Ambientes com a observação original e ações 0/1, onde a basic strategy joga.
BASIC_ENVS = ("original", "hit_penalty", "dealer_h17", "finite_deck")
# Execuções extra, com tag própria: (ambiente, algoritmo) -> {tag: hiperparâmetros}.
EXTRA_CONFIGS = {("double_down", "ppo"): {"ent0.01": (("ent_coef", 0.01),)}}

EVAL_SEED = 10000
EVAL_FREQ = 10000
CHALLENGE_P = (0, 0.1, 0.25, 0.5)
STAGES = ("train", "references", "challenges")


def eval_seed_for(seed: int) -> int:
    """Devolver a seed de avaliação do modelo da seed `seed`, para cada seed jogar mãos diferentes.

    Args:
        seed (int): Seed de treino do modelo. Unidade: sem unidade. Intervalo: inteiro ≥ 0.

    Returns:
        int: `EVAL_SEED + seed` (10000 + `seed`), seed das mãos da avaliação final e da curva.
    """

    return EVAL_SEED + seed


@dataclass(frozen=True)
class Budget:
    """Tamanho do treino e das avaliações de cada execução.

    Attributes:
        timesteps (int): Passos de treino pedidos ao SB3 por modelo. Unidade: passos de treino.
            Intervalo: inteiro ≥ 1 (validado em `main`). Só de leitura (dataclass congelada).
        episodes (int): Mãos da avaliação final de cada modelo, referência e desafio.
            Unidade: mãos. Intervalo: inteiro ≥ 1 (validado em `main`). Só de leitura.
        curve_episodes (int): Mãos jogadas em cada ponto da curva de aprendizagem e nas
            referências da curva. Unidade: mãos. Intervalo: inteiro ≥ 1 (validado em `main`).
            Só de leitura.
    """

    timesteps: int = 200000
    episodes: int = 1000000
    curve_episodes: int = 50000


@dataclass(frozen=True)
class FinalRun:
    """Um treino da comparação final. Sem tag, usa os hiperparâmetros por omissão do SB3.

    Attributes:
        env (str): Nome do ambiente, chave de `ENVS`. Só de leitura (dataclass congelada).
        algo (str): Algoritmo: "ppo", "a2c" ou "dqn". Só de leitura.
        seed (int): Seed de treino, inteiro ≥ 0. Só de leitura.
        tag (str | None): Sufixo do nome dos ficheiros (ver `make_run_name`); None na execução
            por omissão. Só de leitura.
        hyperparams (tuple[tuple[str, object], ...]): Pares (nome, valor) passados ao construtor
            do algoritmo; vazio usa os valores por omissão. Só de leitura.
        run_name (str): Nome da execução, `<env>_<algo>_s<seed>[_<tag>]`. Só de leitura.
    """

    env: str
    algo: str
    seed: int
    tag: str | None = None
    hyperparams: tuple[tuple[str, object], ...] = ()

    @property
    def run_name(self) -> str:
        """Devolver o nome da execução, usado nos ficheiros de modelo, curva, avaliação e log.

        Returns:
            str: `<env>_<algo>_s<seed>`, com `_<tag>` no fim quando há tag.

        Raises:
            ValueError: Se `tag` tiver caracteres fora de letras, dígitos, "." e "-".
        """
        return make_run_name(self.env, self.algo, self.seed, self.tag)


@dataclass(frozen=True)
class ReferenceRun:
    """Uma política fixa num conjunto de mãos (`episodes` a partir de `eval_seed_for(seed)`).

    O evaluate.py grava sempre `<env>_<política>.csv`, por isso cada conjunto tem a sua pasta.

    Attributes:
        env (str): Ambiente onde a política joga, chave de `ENVS` (o card_counting aparece como
            finite_deck). Só de leitura (dataclass congelada).
        policy (str): "optimal" ou "basic". Só de leitura.
        seed (int): Seed do modelo cujas mãos se repetem; as mãos começam em
            `eval_seed_for(seed)`. Inteiro ≥ 0. Só de leitura.
        episodes (int): Mãos jogadas, em unidades de mãos, inteiro ≥ 1. Só de leitura.
        folder (str): "references" (avaliação final) ou "references_curve" (mãos da curva).
            Só de leitura.
        run_name (str): Nome da tarefa, `<folder>_<env>_<policy>_s<seed>`, usado no log.
            Só de leitura.
    """

    env: str
    policy: str  # "optimal" ou "basic"
    seed: int
    episodes: int
    folder: str  # "references" (avaliação final) ou "references_curve" (mãos da curva)

    @property
    def run_name(self) -> str:
        """Devolver o nome da tarefa, usado no nome do log e nas mensagens de progresso.

        Returns:
            str: `<folder>_<env>_<policy>_s<seed>`.
        """
        return f"{self.folder}_{self.env}_{self.policy}_s{self.seed}"

    def dir(self, results_dir: Path) -> Path:
        """Devolver a pasta de resultados deste conjunto de mãos, onde o evaluate.py grava `eval/`.

        Args:
            results_dir (Path): Pasta raiz dos resultados. Unidade: sem unidade.
                Intervalo: qualquer caminho.

        Returns:
            Path: `results_dir/<folder>/s<seed>` (não é criada aqui).
        """
        return results_dir / self.folder / f"s{self.seed}"


@dataclass(frozen=True)
class ChallengeRun:
    """Todos os desafios de um modelo do original (ou da basic strategy), um a seguir ao outro.

    O evaluate_model reescreve o CSV de política do modelo em cada chamada: duas avaliações do mesmo
    modelo ao mesmo tempo escreveriam no mesmo ficheiro.

    Attributes:
        algo (str): "ppo", "a2c", "dqn" ou "basic". Só de leitura (dataclass congelada).
        seed (int): Seed de treino do modelo do original (para "basic", só escolhe as mãos).
            Inteiro ≥ 0. Só de leitura.
        run_name (str): Nome da tarefa, `challenges_original_<algo>_s<seed>`, usado no log.
            Só de leitura.
    """

    algo: str  # ppo, a2c, dqn ou basic
    seed: int

    @property
    def run_name(self) -> str:
        """Devolver o nome da tarefa, usado no nome do log e nas mensagens de progresso.

        Returns:
            str: `challenges_original_<algo>_s<seed>`.
        """
        return f"challenges_original_{self.algo}_s{self.seed}"


# ------------------------------------------------------------------ listas


def final_runs(envs=FINAL_ENVS, seeds: int = 5) -> list[FinalRun]:
    """Listar os treinos da comparação final: ambiente × `ALGOS` × seed, mais as `EXTRA_CONFIGS`.

    Args:
        envs (Iterable[str]): Ambientes a treinar. Unidade: sem unidade. Intervalo: chaves de
            `ENVS` (não é validado aqui). Por omissão, `FINAL_ENVS`.
        seeds (int): Número de seeds; usa as seeds 0..`seeds`-1. Unidade: seeds.
            Intervalo: inteiro ≥ 0 (0 dá lista vazia).

    Returns:
        list[FinalRun]: Uma execução por (ambiente, algoritmo, configuração, seed); a configuração
            sem tag vem sempre, e a com tag só onde `EXTRA_CONFIGS` a define.
    """
    runs = []
    for env in envs:
        for algo in ALGOS:
            configs = {None: (), **EXTRA_CONFIGS.get((env, algo), {})}
            for tag, hyperparams in configs.items():
                runs.extend(FinalRun(env, algo, seed, tag, hyperparams) for seed in range(seeds))
    return runs


def reference_runs(envs=FINAL_ENVS, seeds: int = 5, budget: Budget = Budget()) -> list[ReferenceRun]:
    """Listar as avaliações da política ótima e da basic strategy nas mãos de cada seed dos agentes.

    O card_counting é avaliado como finite_deck (mesmo jogo). Cada (ambiente, política, seed) dá
    duas avaliações: uma com `budget.episodes` mãos (pasta "references") e outra com
    `budget.curve_episodes` mãos (pasta "references_curve"). Repetidos são removidos, mantendo
    a ordem.

    Args:
        envs (Iterable[str]): Ambientes da comparação. Unidade: sem unidade. Intervalo: qualquer
            string; só os que têm política ótima (`OPTIMAL`) ou basic strategy (`BASIC_ENVS`)
            geram avaliações. Por omissão, `FINAL_ENVS`.
        seeds (int): Número de seeds; usa as seeds 0..`seeds`-1. Unidade: seeds.
            Intervalo: inteiro ≥ 0.
        budget (Budget): Número de mãos das duas avaliações (`episodes` e `curve_episodes`).

    Returns:
        list[ReferenceRun]: Avaliações sem repetidos, pela ordem de `envs`.
    """
    runs = []
    for env in envs:
        # O card_counting tem o mesmo jogo do finite_deck, onde a basic strategy joga.
        game = "finite_deck" if env == "card_counting" else env
        policies = [p for p, games in (("optimal", OPTIMAL), ("basic", BASIC_ENVS)) if game in games]
        for policy in policies:
            for seed in range(seeds):
                runs.append(ReferenceRun(game, policy, seed, budget.episodes, "references"))
                runs.append(ReferenceRun(game, policy, seed, budget.curve_episodes, "references_curve"))
    return list(dict.fromkeys(runs))


def challenge_runs(seeds: int = 5) -> list[ChallengeRun]:
    """Listar uma tarefa de desafios por algoritmo de `ALGOS` e pela basic strategy, em cada seed.

    Args:
        seeds (int): Número de seeds; usa as seeds 0..`seeds`-1. Unidade: seeds.
            Intervalo: inteiro ≥ 0.

    Returns:
        list[ChallengeRun]: `(len(ALGOS) + 1) × seeds` tarefas, agrupadas por algoritmo.
    """
    return [ChallengeRun(algo, seed) for algo in (*ALGOS, "basic") for seed in range(seeds)]


# ------------------------------------------------------------------ o que falta


def read_row(path: Path) -> dict | None:
    """Ler a primeira linha de dados de um CSV com cabeçalho, para ver se uma avaliação já existe.

    Args:
        path (Path): Caminho do CSV. Unidade: sem unidade. Intervalo: qualquer caminho;
            pode não existir.

    Returns:
        dict | None: Primeira linha como {coluna: texto}, ou None se o ficheiro não existir ou
            não tiver linhas de dados.
    """
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return rows[0] if rows else None


def eval_matches(row: dict | None, episodes: int, eval_seed: int) -> bool:
    """Verificar se uma avaliação gravada está completa e foi feita com estas mãos e esta seed.

    Args:
        row (dict | None): Linha lida por `read_row`/`read_eval`; None se não há CSV.
        episodes (int): Número de mãos esperado na coluna `episodes`. Unidade: mãos.
            Intervalo: inteiro ≥ 1.
        eval_seed (int): Seed de avaliação esperada na coluna `eval_seed`. Unidade: sem unidade.
            Intervalo: inteiro ≥ 0.

    Returns:
        bool: True se `row` não é None, a coluna `loss_rate` (a última) está preenchida e
            `episodes` e `eval_seed` coincidem; False caso contrário.
    """

    return (
        row is not None
        and bool(row.get("loss_rate"))  # última coluna: falta se a escrita foi interrompida
        and int(row["episodes"]) == episodes
        and int(row["eval_seed"]) == eval_seed
    )


def count_rows(path: Path) -> int:
    """Contar as linhas de dados de um CSV (sem o cabeçalho), para saber se está completo.

    Args:
        path (Path): Caminho do CSV. Unidade: sem unidade. Intervalo: qualquer caminho;
            pode não existir.

    Returns:
        int: Número de linhas menos uma (o cabeçalho); -1 se o ficheiro não existir ou estiver
            vazio. Intervalo: inteiro ≥ -1.
    """

    if not path.exists():
        return -1
    with path.open(encoding="utf-8") as file:
        return sum(1 for _ in file) - 1


def n_states(env_name: str) -> int:
    """Contar as observações possíveis de um ambiente (= linhas da tabela de política).

    Cria o ambiente, multiplica os tamanhos dos espaços `Discrete` do Tuple original
    (`env.env.observation_space`, por baixo do FlattenObservation) e fecha-o.

    Args:
        env_name (str): Nome do ambiente. Unidade: sem unidade. Intervalo: qualquer chave de `ENVS`.

    Returns:
        int: Número de observações (estados) possíveis. Intervalo: inteiro ≥ 1.

    Raises:
        KeyError: Se `env_name` não for uma chave de `ENVS`.
    """
    env = ENVS[env_name]()
    try:
        return math.prod(int(space.n) for space in env.env.observation_space)
    finally:
        env.close()


def needs_training(results_dir: Path, run: FinalRun, budget: Budget) -> bool:
    """Verificar se uma execução tem de ser treinada: falta o modelo ou a curva está incompleta.

    A curva só sai do treino, por isso sem ela treina-se de novo.

    Args:
        results_dir (Path): Pasta raiz dos resultados (com `models/` e `curves/`). Unidade: sem
            unidade. Intervalo: qualquer caminho.
        run (FinalRun): Execução a verificar.
        budget (Budget): Orçamento; usa `budget.timesteps` (passos de treino) para saber quantos
            pontos a curva deve ter.

    Returns:
        bool: True se `models/<run_name>.zip` não existir ou não for um zip válido, ou se
            `curves/<run_name>.csv` tiver menos de `budget.timesteps // EVAL_FREQ` linhas de dados.
    """

    model = results_dir / "models" / f"{run.run_name}.zip"
    curve = results_dir / "curves" / f"{run.run_name}.csv"
    # O PPO treina rodadas completas, por isso pode passar do pedido e ter mais um ponto.
    return not zipfile.is_zipfile(model) or count_rows(curve) < budget.timesteps // EVAL_FREQ


def needs_evaluation(results_dir: Path, run: FinalRun, budget: Budget) -> bool:
    """Verificar se falta a avaliação final ou a tabela de política de uma execução.

    As duas refazem-se a partir do modelo, sem retreinar.

    Args:
        results_dir (Path): Pasta raiz dos resultados (com `eval/` e `policies/`). Unidade: sem
            unidade. Intervalo: qualquer caminho.
        run (FinalRun): Execução a verificar.
        budget (Budget): Orçamento; usa `budget.episodes` (mãos) da avaliação final.

    Returns:
        bool: True se o CSV de avaliação não existir, estiver incompleto ou tiver outro número
            de mãos ou outra seed de avaliação que `eval_seed_for(run.seed)`, ou se a tabela
            `policies/<run_name>.csv` não tiver uma linha por estado de `run.env`.

    Raises:
        KeyError: Se a avaliação estiver em dia e `run.env` não for uma chave de `ENVS`.
    """

    policy = results_dir / "policies" / f"{run.run_name}.csv"
    return (
        not eval_matches(read_eval(results_dir, run), budget.episodes, eval_seed_for(run.seed))
        or count_rows(policy) != n_states(run.env)
    )


def challenge_path(results_dir: Path, run: ChallengeRun, challenge: str, p: float) -> Path:
    """Devolver o caminho do CSV de um desafio, onde o evaluate.py o grava.

    Args:
        results_dir (Path): Pasta raiz dos resultados. Unidade: sem unidade. Intervalo: qualquer
            caminho.
        run (ChallengeRun): Modelo (ou basic strategy) avaliado.
        challenge (str): Nome do desafio. Unidade: sem unidade. Intervalo: chaves de `CHALLENGES`
            (não é validado aqui).
        p (float): Intensidade do desafio, escrita no nome com o formato `:g`. Unidade: sem
            unidade (probabilidade). Intervalo: 0 a 1.

    Returns:
        Path: `references/s<seed>/eval/original_basic_<challenge>_p<p>.csv` na basic strategy;
            `eval/original_<algo>_s<seed>_<challenge>_p<p>.csv` nos modelos (relativos a
            `results_dir`).
    """

    if run.algo == "basic":
        return results_dir / "references" / f"s{run.seed}" / "eval" / f"original_basic_{challenge}_p{p:g}.csv"
    return results_dir / "eval" / f"{make_run_name('original', run.algo, run.seed)}_{challenge}_p{p:g}.csv"


def missing_challenges(results_dir: Path, run: ChallengeRun, episodes: int) -> list[tuple[str, float]]:
    """Listar os pares (desafio, p) que ainda não têm uma avaliação completa com estas mãos.

    Args:
        results_dir (Path): Pasta raiz dos resultados. Unidade: sem unidade. Intervalo: qualquer
            caminho.
        run (ChallengeRun): Modelo (ou basic strategy) a verificar.
        episodes (int): Mãos esperadas em cada avaliação. Unidade: mãos. Intervalo: inteiro ≥ 1.

    Returns:
        list[tuple[str, float]]: Pares de `CHALLENGES` × `CHALLENGE_P` cujo CSV falta, está
            incompleto ou tem outras mãos ou outra seed de avaliação; vazia se está tudo feito.
    """
    return [
        (challenge, p)
        for challenge in CHALLENGES
        for p in CHALLENGE_P
        if not eval_matches(read_row(challenge_path(results_dir, run, challenge, p)), episodes, eval_seed_for(run.seed))
    ]


# ------------------------------------------------------------------ tarefas (um processo cada)


def run_final(run: FinalRun, budget: Budget, results_dir: Path, log_dir: Path) -> None:
    """Treinar (se faltar) e avaliar (se faltar) uma execução, com a saída no seu log.

    Corre num processo próprio: redireciona o stdout e o stderr do processo para
    `log_dir/<run_name>.log`. Antes de um treino novo apaga o modelo, a avaliação e a tabela de
    política antigos, para não ficarem misturados com os novos se houver uma interrupção.

    Args:
        run (FinalRun): Execução a treinar e avaliar.
        budget (Budget): Passos de treino, mãos da avaliação final e mãos por ponto da curva.
        results_dir (Path): Pasta raiz dos resultados. Unidade: sem unidade. Intervalo: qualquer
            caminho gravável.
        log_dir (Path): Pasta dos logs (criada se faltar). Unidade: sem unidade. Intervalo:
            qualquer caminho gravável.
    """
    redirect_output(log_dir / f"{run.run_name}.log")

    from blackjack.evaluate import evaluate_model
    from blackjack.train import train

    eval_seed = eval_seed_for(run.seed)
    print(f"{run} {budget} eval_seed={eval_seed}", flush=True)

    if needs_training(results_dir, run, budget):
        # Um treino novo invalida a avaliação e a política antigas. Apagam-se antes, para que uma
        # interrupção a meio não deixe um modelo novo ao lado da avaliação do anterior.
        for folder, suffix in (("models", "zip"), ("eval", "csv"), ("policies", "csv")):
            (results_dir / folder / f"{run.run_name}.{suffix}").unlink(missing_ok=True)
        train(
            run.env, run.algo, run.seed, budget.timesteps,
            results_dir=results_dir, eval_freq=EVAL_FREQ, eval_episodes=budget.curve_episodes,
            hyperparams=dict(run.hyperparams), tag=run.tag, eval_seed=eval_seed,
        )
    if needs_evaluation(results_dir, run, budget):
        evaluate_model(
            run.env, run.algo, run.seed, budget.episodes,
            results_dir=results_dir, eval_seed=eval_seed, tag=run.tag,
        )


def run_reference(run: ReferenceRun, results_dir: Path, log_dir: Path) -> None:
    """Avaliar uma política fixa no seu conjunto de mãos, com a saída no seu log.

    Corre num processo próprio: redireciona o stdout e o stderr do processo para
    `log_dir/<run_name>.log`. O CSV fica em `run.dir(results_dir)/eval/<env>_<policy>.csv`.

    Args:
        run (ReferenceRun): Política, ambiente, mãos e seed a avaliar.
        results_dir (Path): Pasta raiz dos resultados. Unidade: sem unidade. Intervalo: qualquer
            caminho gravável.
        log_dir (Path): Pasta dos logs (criada se faltar). Unidade: sem unidade. Intervalo:
            qualquer caminho gravável.
    """
    redirect_output(log_dir / f"{run.run_name}.log")

    from blackjack.evaluate import evaluate_basic

    evaluate_basic(
        run.env, run.episodes, results_dir=run.dir(results_dir),
        eval_seed=eval_seed_for(run.seed), policy_name=run.policy,
    )


def run_challenges(run: ChallengeRun, episodes: int, results_dir: Path, log_dir: Path) -> None:
    """Avaliar um modelo do original (ou a basic strategy) nos desafios em falta, sem retreinar.

    Corre num processo próprio: redireciona o stdout e o stderr do processo para
    `log_dir/<run_name>.log` e escreve aí o retorno médio de cada (desafio, p). Nos modelos, cada
    avaliação reescreve também `policies/original_<algo>_s<seed>.csv`.

    Args:
        run (ChallengeRun): Modelo (ou basic strategy) a avaliar.
        episodes (int): Mãos por (desafio, p). Unidade: mãos. Intervalo: inteiro ≥ 1.
        results_dir (Path): Pasta raiz dos resultados. Unidade: sem unidade. Intervalo: qualquer
            caminho gravável.
        log_dir (Path): Pasta dos logs (criada se faltar). Unidade: sem unidade. Intervalo:
            qualquer caminho gravável.

    Raises:
        FileNotFoundError: Se `run.algo` não for "basic" e faltar
            `results_dir/models/original_<algo>_s<seed>.zip`.
    """
    redirect_output(log_dir / f"{run.run_name}.log")

    from blackjack.evaluate import evaluate_basic, evaluate_model

    eval_seed = eval_seed_for(run.seed)
    for challenge, p in missing_challenges(results_dir, run, episodes):
        if run.algo == "basic":
            metrics = evaluate_basic(
                "original", episodes, results_dir=results_dir / "references" / f"s{run.seed}",
                eval_seed=eval_seed, challenge=challenge, p=p,
            )
        else:
            metrics, _ = evaluate_model(
                "original", run.algo, run.seed, episodes,
                results_dir=results_dir, eval_seed=eval_seed, challenge=challenge, p=p,
            )
        print(f"{challenge} p={p:g}: {metrics['mean_return']:+.5f}", flush=True)


# ------------------------------------------------------------------ CLI


def run_stage(name: str, tasks: list, pending: list, worker, args: tuple, jobs: int, log_dir: Path, status) -> list:
    """Mostrar o resumo de uma etapa e correr as tarefas pendentes em paralelo.

    Args:
        name (str): Nome da etapa, só para a mensagem. Unidade: sem unidade. Intervalo: qualquer
            string.
        tasks (list): Todas as tarefas da etapa, só para contar as já feitas.
        pending (list): Tarefas por fazer, cada uma com `run_name`; subconjunto de `tasks`.
        worker (Callable): Função chamada como `worker(tarefa, *args)` num processo novo.
        args (tuple): Argumentos extra passados a `worker` depois da tarefa.
        jobs (int): Processos em paralelo. Unidade: processos. Intervalo: inteiro ≥ 1.
        log_dir (Path): Pasta dos logs, citada na mensagem de uma tarefa que falha. Unidade: sem
            unidade. Intervalo: qualquer caminho.
        status (Callable): Recebe uma tarefa acabada e devolve o texto a mostrar.

    Returns:
        list: Tarefas de `pending` que falharam; vazia se todas acabaram bem.
    """
    print(f"== {name}: {len(tasks)} tarefas, {len(tasks) - len(pending)} já feitas, "
          f"{len(pending)} a correr com {jobs} em paralelo", flush=True)
    return run_parallel(pending, worker, args, jobs, log_dir, status)


def main(argv: list[str] | None = None) -> int:
    """Ler os argumentos da linha de comandos e correr as etapas pedidas, só com o que falta.

    Três etapas (`--stages`), cada uma com `--jobs` processos em paralelo:
        train       `--seeds` seeds × {PPO, A2C, DQN} × ambientes, mais o PPO com
                    ent_coef=0.01 no double_down
        references  política ótima e basic strategy, onde existem, nas mesmas mãos dos agentes
        challenges  modelos do original nos desafios da Tarefa E, sem retreinar

    Pode ser interrompido e retomado: cada execução só refaz o que lhe falta. O modelo da seed `s`
    é avaliado na seed de avaliação 10000 + s (ver docs/resultados.md, Desvios ao plano).

    Args:
        argv (list[str] | None): Argumentos da linha de comandos, sem o nome do programa.
            Unidade: sem unidade. Intervalo: None (usa `sys.argv[1:]`) ou qualquer lista de strings.

    Returns:
        int: 0 se todas as tarefas acabaram bem; 1 se alguma falhou.

    Raises:
        SystemExit: Se os argumentos forem inválidos para o argparse, ou se `--seeds`,
            `--timesteps`, `--episodes`, `--curve-episodes` ou `--jobs` for menor que 1.
    """
    parser = argparse.ArgumentParser(description="Experiências finais (Tarefa I).")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=["train", "references"])
    parser.add_argument("--envs", nargs="+", choices=ENVS.keys(), default=list(FINAL_ENVS))
    parser.add_argument("--seeds", type=int, default=5, help="seeds 0..N-1 (padrão 5)")
    parser.add_argument("--timesteps", type=int, default=Budget.timesteps)
    parser.add_argument("--episodes", type=int, default=Budget.episodes, help="mãos de avaliação por modelo")
    parser.add_argument("--curve-episodes", type=int, default=Budget.curve_episodes, help="mãos por ponto da curva")
    parser.add_argument("--jobs", type=int, default=os.cpu_count(), help="processos em paralelo (padrão: número de CPUs)")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    if min(args.seeds, args.timesteps, args.episodes, args.curve_episodes, args.jobs) < 1:
        parser.error("--seeds, --timesteps, --episodes, --curve-episodes e --jobs têm de ser pelo menos 1")

    results_dir, log_dir = args.results_dir, args.results_dir / "logs"
    budget = Budget(args.timesteps, args.episodes, args.curve_episodes)
    envs = list(dict.fromkeys(args.envs))
    failed = []

    if "train" in args.stages:
        runs = final_runs(envs, args.seeds)
        pending = [r for r in runs if needs_training(results_dir, r, budget) or needs_evaluation(results_dir, r, budget)]
        failed += run_stage(
            "train", runs, pending, run_final, (budget, results_dir, log_dir), args.jobs, log_dir,
            lambda r: f"mean_return={float(read_eval(results_dir, r)['mean_return']):+.4f}",
        )

    if "references" in args.stages:
        runs = reference_runs(envs, args.seeds, budget)

        def reference_row(r: ReferenceRun) -> dict | None:
            """Ler a primeira linha do CSV de uma referência, para ver se já está feita.

            Args:
                r (ReferenceRun): Referência cujo CSV `<env>_<policy>.csv` se lê.

            Returns:
                dict | None: Primeira linha do CSV, ou None se não existir ou estiver vazio.
            """
            return read_row(r.dir(results_dir) / "eval" / f"{r.env}_{r.policy}.csv")

        pending = [r for r in runs if not eval_matches(reference_row(r), r.episodes, eval_seed_for(r.seed))]
        failed += run_stage(
            "references", runs, pending, run_reference, (results_dir, log_dir), args.jobs, log_dir,
            lambda r: f"mean_return={float(reference_row(r)['mean_return']):+.4f}",
        )

    if "challenges" in args.stages:
        # Só depois dos treinos: estas avaliações reescrevem o CSV de política dos modelos do original.
        runs = challenge_runs(args.seeds)
        pending = [r for r in runs if missing_challenges(results_dir, r, args.episodes)]
        failed += run_stage(
            "challenges", runs, pending, run_challenges, (args.episodes, results_dir, log_dir), args.jobs, log_dir,
            lambda r: "feito",
        )

    if failed:
        print(f"{len(failed)} tarefas falharam: {[task.run_name for task in failed]}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
