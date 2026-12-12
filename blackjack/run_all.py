"""Experiências finais (Tarefa I): treina e avalia tudo o que entra na comparação.

Três etapas (`--stages`), cada uma com `--jobs` processos em paralelo:
    train       5 seeds × {PPO, A2C, DQN} × ambientes, mais o PPO com ent_coef=0.01 no double_down
    references  política ótima e basic strategy, onde existem, nas mesmas mãos dos agentes
    challenges  modelos do original nos desafios da Tarefa E, sem retreinar

Pode ser interrompido e retomado: cada execução só refaz o que lhe falta. O modelo da seed `s` é
avaliado na seed de avaliação 10000 + s (ver docs/resultados.md, Desvios ao plano).

Exemplos:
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
    """Seed de avaliação do modelo treinado com `seed`: cada seed joga mãos diferentes."""

    return EVAL_SEED + seed


@dataclass(frozen=True)
class Budget:
    """Tamanho do treino e das avaliações."""

    timesteps: int = 200000
    episodes: int = 1000000
    curve_episodes: int = 50000


@dataclass(frozen=True)
class FinalRun:
    """Um treino da comparação final. Sem tag, usa os padrões do SB3."""

    env: str
    algo: str
    seed: int
    tag: str | None = None
    hyperparams: tuple[tuple[str, object], ...] = ()

    @property
    def run_name(self) -> str:
        return make_run_name(self.env, self.algo, self.seed, self.tag)


@dataclass(frozen=True)
class ReferenceRun:
    """Uma política fixa num conjunto de mãos (`episodes` a partir de `eval_seed_for(seed)`).

    O evaluate.py grava sempre `<env>_<política>.csv`, por isso cada conjunto tem a sua pasta.
    """

    env: str
    policy: str  # "optimal" ou "basic"
    seed: int
    episodes: int
    folder: str  # "references" (avaliação final) ou "references_curve" (mãos da curva)

    @property
    def run_name(self) -> str:
        return f"{self.folder}_{self.env}_{self.policy}_s{self.seed}"

    def dir(self, results_dir: Path) -> Path:
        return results_dir / self.folder / f"s{self.seed}"


@dataclass(frozen=True)
class ChallengeRun:
    """Todos os desafios de um modelo do original (ou da basic strategy), um a seguir ao outro.

    O evaluate_model reescreve o CSV de política do modelo em cada chamada: duas avaliações do mesmo
    modelo ao mesmo tempo escreveriam no mesmo ficheiro.
    """

    algo: str  # ppo, a2c, dqn ou basic
    seed: int

    @property
    def run_name(self) -> str:
        return f"challenges_original_{self.algo}_s{self.seed}"


# ------------------------------------------------------------------ listas


def final_runs(envs=FINAL_ENVS, seeds: int = 5) -> list[FinalRun]:
    runs = []
    for env in envs:
        for algo in ALGOS:
            configs = {None: (), **EXTRA_CONFIGS.get((env, algo), {})}
            for tag, hyperparams in configs.items():
                runs.extend(FinalRun(env, algo, seed, tag, hyperparams) for seed in range(seeds))
    return runs


def reference_runs(envs=FINAL_ENVS, seeds: int = 5, budget: Budget = Budget()) -> list[ReferenceRun]:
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
    return [ChallengeRun(algo, seed) for algo in (*ALGOS, "basic") for seed in range(seeds)]


# ------------------------------------------------------------------ o que falta


def read_row(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return rows[0] if rows else None


def eval_matches(row: dict | None, episodes: int, eval_seed: int) -> bool:
    """O CSV existe, está completo e foi feito com este número de mãos e esta seed de avaliação."""

    return (
        row is not None
        and bool(row.get("loss_rate"))  # última coluna: falta se a escrita foi interrompida
        and int(row["episodes"]) == episodes
        and int(row["eval_seed"]) == eval_seed
    )


def count_rows(path: Path) -> int:
    """Linhas de dados do CSV (sem o cabeçalho); -1 se o ficheiro não existir."""

    if not path.exists():
        return -1
    with path.open(encoding="utf-8") as file:
        return sum(1 for _ in file) - 1


def n_states(env_name: str) -> int:
    env = ENVS[env_name]()
    try:
        return math.prod(int(space.n) for space in env.env.observation_space)
    finally:
        env.close()


def needs_training(results_dir: Path, run: FinalRun, budget: Budget) -> bool:
    """Falta o modelo ou a curva. A curva só sai do treino, por isso sem ela treina-se de novo."""

    model = results_dir / "models" / f"{run.run_name}.zip"
    curve = results_dir / "curves" / f"{run.run_name}.csv"
    # O PPO treina rodadas completas, por isso pode passar do pedido e ter mais um ponto.
    return not zipfile.is_zipfile(model) or count_rows(curve) < budget.timesteps // EVAL_FREQ


def needs_evaluation(results_dir: Path, run: FinalRun, budget: Budget) -> bool:
    """Falta a avaliação final ou a tabela de política. As duas refazem-se a partir do modelo."""

    policy = results_dir / "policies" / f"{run.run_name}.csv"
    return (
        not eval_matches(read_eval(results_dir, run), budget.episodes, eval_seed_for(run.seed))
        or count_rows(policy) != n_states(run.env)
    )


def challenge_path(results_dir: Path, run: ChallengeRun, challenge: str, p: float) -> Path:
    """Os modelos gravam em `eval/`; a basic strategy na pasta do seu conjunto de mãos."""

    if run.algo == "basic":
        return results_dir / "references" / f"s{run.seed}" / "eval" / f"original_basic_{challenge}_p{p:g}.csv"
    return results_dir / "eval" / f"{make_run_name('original', run.algo, run.seed)}_{challenge}_p{p:g}.csv"


def missing_challenges(results_dir: Path, run: ChallengeRun, episodes: int) -> list[tuple[str, float]]:
    return [
        (challenge, p)
        for challenge in CHALLENGES
        for p in CHALLENGE_P
        if not eval_matches(read_row(challenge_path(results_dir, run, challenge, p)), episodes, eval_seed_for(run.seed))
    ]


# ------------------------------------------------------------------ tarefas (um processo cada)


def run_final(run: FinalRun, budget: Budget, results_dir: Path, log_dir: Path) -> None:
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
    redirect_output(log_dir / f"{run.run_name}.log")

    from blackjack.evaluate import evaluate_basic

    evaluate_basic(
        run.env, run.episodes, results_dir=run.dir(results_dir),
        eval_seed=eval_seed_for(run.seed), policy_name=run.policy,
    )


def run_challenges(run: ChallengeRun, episodes: int, results_dir: Path, log_dir: Path) -> None:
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
    print(f"== {name}: {len(tasks)} tarefas, {len(tasks) - len(pending)} já feitas, "
          f"{len(pending)} a correr com {jobs} em paralelo", flush=True)
    return run_parallel(pending, worker, args, jobs, log_dir, status)


def main(argv: list[str] | None = None) -> int:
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
