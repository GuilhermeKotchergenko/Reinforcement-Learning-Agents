import csv

import pytest

from blackjack import run_all
from blackjack.run_all import (
    Budget,
    challenge_runs,
    final_runs,
    missing_challenges,
    needs_evaluation,
    needs_training,
    reference_runs,
)

SMALL = ["--envs", "original", "--seeds", "2", "--timesteps", "1000", "--episodes", "200", "--curve-episodes", "50"]
BUDGET = Budget(timesteps=1000, episodes=200, curve_episodes=50)


def read_one(path):
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    return rows[0]


def mtimes(results_dir, folder):
    return {p.name: p.stat().st_mtime_ns for p in (results_dir / folder).glob("*")}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Uma execução pequena completa, partilhada pelos testes que só leem ou completam ficheiros."""

    results_dir = tmp_path_factory.mktemp("run_all")
    assert run_all.main([*SMALL, "--jobs", "4", "--results-dir", str(results_dir)]) == 0
    return results_dir


def check_outputs(results_dir):
    names = {f"original_{algo}_s{seed}" for algo in ("ppo", "a2c", "dqn") for seed in (0, 1)}
    assert {p.stem for p in (results_dir / "models").glob("*.zip")} == names
    for folder in ("eval", "curves", "policies"):
        assert {p.stem for p in (results_dir / folder).glob("*.csv")} == names


def test_jobs_4_generates_every_file(trained):
    check_outputs(trained)


def test_jobs_1_generates_every_file(tmp_path):
    assert run_all.main([*SMALL, "--jobs", "1", "--results-dir", str(tmp_path)]) == 0
    check_outputs(tmp_path)


def test_each_seed_is_evaluated_on_its_own_hands(trained):
    for algo in ("ppo", "a2c", "dqn"):
        seeds = [read_one(trained / "eval" / f"original_{algo}_s{s}.csv")["eval_seed"] for s in (0, 1)]
        assert seeds == ["10000", "10001"]
    for seed in (0, 1):
        for policy in ("basic", "optimal"):
            row = read_one(trained / "references" / f"s{seed}" / "eval" / f"original_{policy}.csv")
            assert (row["eval_seed"], row["episodes"]) == (str(10000 + seed), "200")
            row = read_one(trained / "references_curve" / f"s{seed}" / "eval" / f"original_{policy}.csv")
            assert (row["eval_seed"], row["episodes"]) == (str(10000 + seed), "50")


def test_second_run_trains_nothing(trained, monkeypatch, capsys):
    before = {folder: mtimes(trained, folder) for folder in ("models", "eval", "curves", "policies")}

    def fail(*args, **kwargs):
        raise AssertionError("não devia haver nada a correr")

    monkeypatch.setattr("blackjack.tune.ProcessPoolExecutor", fail)
    assert run_all.main([*SMALL, "--jobs", "4", "--results-dir", str(trained)]) == 0
    assert "== train: 6 tarefas, 6 já feitas, 0 a correr" in capsys.readouterr().out
    assert before == {folder: mtimes(trained, folder) for folder in before}


@pytest.mark.parametrize("folder", ["eval", "policies"])
def test_missing_evaluation_or_policy_is_redone_without_training(trained, folder):
    path = trained / folder / "original_ppo_s0.csv"
    content = path.read_text(encoding="utf-8")
    path.unlink()
    models = mtimes(trained, "models")
    assert run_all.main([*SMALL, "--jobs", "1", "--results-dir", str(trained)]) == 0
    assert mtimes(trained, "models") == models  # o modelo não foi tocado
    assert path.read_text(encoding="utf-8") == content  # e o resultado é o mesmo


def test_missing_curve_means_training_again(trained):
    curve = trained / "curves" / "original_a2c_s1.csv"
    curve.unlink()
    models = mtimes(trained, "models")
    assert run_all.main([*SMALL, "--jobs", "1", "--results-dir", str(trained)]) == 0
    assert curve.exists()
    changed = {name for name, t in mtimes(trained, "models").items() if t != models[name]}
    assert changed == {"original_a2c_s1.zip"}


def test_what_is_missing_depends_on_the_budget(trained):
    run = final_runs(["original"], 1)[0]
    assert not needs_training(trained, run, BUDGET)
    assert not needs_evaluation(trained, run, BUDGET)
    # Uma curva com menos pontos do que o pedido é de um treino mais curto ou interrompido.
    assert needs_training(trained, run, Budget(timesteps=20000, episodes=200, curve_episodes=50))
    assert needs_evaluation(trained, run, Budget(timesteps=1000, episodes=300, curve_episodes=50))


def test_truncated_model_is_not_accepted(tmp_path):
    run = final_runs(["original"], 1)[0]
    for folder in ("models", "curves"):
        (tmp_path / folder).mkdir()
    (tmp_path / "curves" / f"{run.run_name}.csv").write_text("timesteps,mean_return\n", encoding="utf-8")
    (tmp_path / "models" / f"{run.run_name}.zip").write_bytes(b"PK\x03\x04 incompleto")
    assert needs_training(tmp_path, run, BUDGET)


def test_challenges_use_the_original_models_without_training(trained):
    models, policies = mtimes(trained, "models"), {
        p.name: p.read_text(encoding="utf-8") for p in (trained / "policies").glob("*.csv")
    }
    args = [*SMALL, "--stages", "challenges", "--jobs", "4", "--results-dir", str(trained)]
    assert run_all.main(args) == 0
    assert mtimes(trained, "models") == models
    assert {p.name: p.read_text(encoding="utf-8") for p in (trained / "policies").glob("*.csv")} == policies
    assert all(not missing_challenges(trained, run, 200) for run in challenge_runs(2))
    assert len(list((trained / "eval").glob("original_ppo_s0_*_p*.csv"))) == 12  # 3 desafios × 4 valores de p
    # Com p = 0 o desafio é o jogo original, nas mesmas mãos.
    for challenge in ("cheating_dealer", "stacked_deck", "push_loses"):
        row = read_one(trained / "eval" / f"original_ppo_s0_{challenge}_p0.csv")
        assert row["mean_return"] == read_one(trained / "eval" / "original_ppo_s0.csv")["mean_return"]


def test_full_experiment_has_95_trainings():
    runs = final_runs()
    assert len(runs) == 95 and len({r.run_name for r in runs}) == 95
    tagged = [r for r in runs if r.tag]
    assert {(r.env, r.algo, r.tag, r.hyperparams) for r in tagged} == {
        ("double_down", "ppo", "ent0.01", (("ent_coef", 0.01),))
    }
    assert len(tagged) == 5
    assert not any(r.env.startswith("casino") for r in runs)


def test_references_where_they_exist():
    games = {(r.env, r.policy) for r in reference_runs(budget=Budget())}
    assert games == {
        ("original", "optimal"), ("original", "basic"), ("hit_penalty", "optimal"), ("hit_penalty", "basic"),
        ("dealer_h17", "optimal"), ("dealer_h17", "basic"), ("double_down", "optimal"), ("finite_deck", "basic"),
    }
    # A referência do card_counting é a basic strategy no finite_deck, o mesmo jogo.
    assert {(r.env, r.policy) for r in reference_runs(["card_counting"])} == {("finite_deck", "basic")}
