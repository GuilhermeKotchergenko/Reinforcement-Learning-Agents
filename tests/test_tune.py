import csv
import sys

import pytest
from stable_baselines3 import A2C, DQN, PPO

from blackjack import evaluate, train
from blackjack.evaluate import evaluate_model, make_run_name
from blackjack.train import parse_hp


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


# ------------------------------------------------------------------ --hp e --tag


def test_cli_hp_and_tag_train_tagged_model(tmp_path, monkeypatch):
    # O teste pedido no plano: --hp gamma=1.0 --tag g1 treina 1000 passos e gera o .zip com a tag.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train", "--env", "original", "--algo", "ppo", "--seed", "0",
            "--timesteps", "1000", "--eval-freq", "1000", "--eval-episodes", "50",
            "--hp", "gamma=1.0", "--tag", "g1",
        ],
    )
    train.main()

    model_path = tmp_path / "results" / "models" / "original_ppo_s0_g1.zip"
    assert model_path.exists()
    assert not (tmp_path / "results" / "models" / "original_ppo_s0.zip").exists()
    assert PPO.load(str(model_path), device="cpu").gamma == 1.0
    assert (tmp_path / "results" / "curves" / "original_ppo_s0_g1.csv").exists()
    assert (tmp_path / "results" / "monitor" / "original_ppo_s0_g1.monitor.csv").exists()


def test_parse_hp_types():
    assert parse_hp(["gamma=1.0", "learning_rate=1e-3", "buffer_size=50000", "x=true"]) == {
        "gamma": 1.0,
        "learning_rate": 0.001,
        "buffer_size": 50000,
        "x": True,
    }
    assert isinstance(parse_hp(["buffer_size=50000"])["buffer_size"], int)
    assert parse_hp(None) == {}


@pytest.mark.parametrize("bad", [["gamma"], ["=1.0"], ["gamma="], ["gamma=1", "gamma=2"]])
def test_parse_hp_rejects_bad_items(bad):
    with pytest.raises(ValueError):
        parse_hp(bad)


def test_make_run_name():
    assert make_run_name("original", "ppo", 0) == "original_ppo_s0"
    assert make_run_name("original", "dqn", 2, "tune-gamma-1.0") == "original_dqn_s2_tune-gamma-1.0"
    for bad in ["", "a_b", "a/b", "a b"]:
        with pytest.raises(ValueError):
            make_run_name("original", "ppo", 0, bad)


def test_dqn_hyperparameters_reach_the_model(tmp_path):
    model_path = train.train(
        "original", "dqn", seed=0, timesteps=1000, results_dir=tmp_path,
        eval_freq=1000, eval_episodes=50,
        hyperparams={"target_update_interval": 500, "buffer_size": 50000, "exploration_final_eps": 0.01},
        tag="t1",
    )
    model = DQN.load(str(model_path), device="cpu")
    assert (model.target_update_interval, model.buffer_size, model.exploration_final_eps) == (500, 50000, 0.01)


def test_unknown_hyperparameter_fails(tmp_path):
    with pytest.raises(TypeError):
        train.train("original", "ppo", seed=0, timesteps=1000, results_dir=tmp_path,
                    hyperparams={"not_a_hyperparameter": 1})


def test_evaluate_with_tag_keeps_default_run_separate(tmp_path):
    for tag in (None, "g1"):
        train.train("original", "ppo", seed=0, timesteps=1000, results_dir=tmp_path,
                    eval_freq=1000, eval_episodes=50, tag=tag)
        evaluate_model("original", "ppo", seed=0, episodes=200, results_dir=tmp_path, tag=tag)

    eval_files = sorted(p.name for p in (tmp_path / "eval").glob("*.csv"))
    assert eval_files == ["original_ppo_s0.csv", "original_ppo_s0_g1.csv"]
    policy_files = sorted(p.name for p in (tmp_path / "policies").glob("*.csv"))
    assert policy_files == ["original_ppo_s0.csv", "original_ppo_s0_g1.csv"]

    # A coluna tag existe sempre; vazia na execução sem tag.
    assert read_rows(tmp_path / "eval" / "original_ppo_s0_g1.csv")[0]["tag"] == "g1"
    assert read_rows(tmp_path / "eval" / "original_ppo_s0.csv")[0]["tag"] == ""


def test_evaluate_cli_rejects_tag_with_basic(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate", "--env", "original", "--policy", "basic", "--tag", "g1"])
    with pytest.raises(SystemExit):
        evaluate.main()


# ------------------------------------------------------------------ tune.py

from blackjack import tune
from blackjack.tune import Run, confirm_runs, grid_runs, welch_t_test


def test_grid_has_one_config_per_alternative_value():
    # PPO: padrão + 3 alternativas = 4 configurações × 3 seeds; DQN: padrão + 6 = 7 × 3.
    runs = grid_runs("original", seeds=3)
    assert sum(r.algo == "ppo" for r in runs) == 12
    assert sum(r.algo == "dqn" for r in runs) == 21
    assert sum(r.algo == "a2c" for r in runs) == 15
    assert len({r.run_name for r in runs}) == len(runs)  # nenhum ficheiro partilhado entre treinos
    # Cada alternativa muda um só hiperparâmetro; o padrão não muda nenhum.
    assert all(len(r.hyperparams) == (0 if r.hp == "default" else 1) for r in runs)


def test_grid_defaults_match_installed_sb3():
    # Os valores "padrão" da tabela do plano têm de ser os do SB3 instalado.
    import inspect

    for algo, cls in (("ppo", PPO), ("dqn", DQN), ("a2c", A2C)):
        params = inspect.signature(cls.__init__).parameters
        for hp, value in tune.DEFAULTS[algo].items():
            assert params[hp].default == value, (algo, hp)
        for hp, value in tune.GRID[algo]:
            assert value != params[hp].default


def test_grid_a2c_alone_has_default_plus_four_alternatives():
    runs = grid_runs(algos=("a2c",), seeds=1)
    assert len(runs) == 5 and {r.algo for r in runs} == {"a2c"}
    assert [r.hp for r in runs] == ["default", "gamma", "learning_rate", "ent_coef", "n_steps"]


def test_confirm_runs_default_against_chosen():
    runs = confirm_runs("double_down", {"ppo": {"gamma": 1.0}, "dqn": {}}, seeds=3)
    assert len(runs) == 6 and {r.algo for r in runs} == {"ppo"}  # DQN sem nada escolhido fica de fora
    assert sorted({r.tag for r in runs}) == ["tune-chosen", "tune-default"]
    assert {r.hyperparams for r in runs if r.hp == "chosen"} == {(("gamma", 1.0),)}


@pytest.mark.parametrize(
    "t, df, expected",
    [(2.776445, 4, 0.05), (3.169273, 10, 0.01), (1.959964, 1e6, 0.05), (0.0, 5, 1.0)],
)
def test_student_t_p_values_match_tables(t, df, expected):
    # Valores críticos das tabelas da distribuição t (bilateral).
    p = tune.regularized_incomplete_beta(df / 2, 0.5, df / (df + t * t))
    assert p == pytest.approx(expected, abs=1e-6)


def test_welch_t_test():
    t, df, p = welch_t_test([1, 2, 3], [4, 5, 6])
    assert t == pytest.approx(3.674235, abs=1e-5)
    assert df == pytest.approx(4.0)
    assert p == pytest.approx(0.021311, abs=1e-5)
    assert welch_t_test([1, 2, 3], [1, 2, 3])[2] == pytest.approx(1.0)


def test_welch_unequal_sample_sizes_and_variances():
    # Variâncias amostrais 1 e 40/3. Referência bilateral da distribuição t.
    t, df, p = welch_t_test([1, 2, 3], [2, 4, 8, 10])
    assert (t, df, p) == pytest.approx((2.0889318715, 3.5763546798, 0.1131643663))


def write_policy(path, action_for):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["player_sum", "dealer_card", "usable_ace", "action"])
        for player_sum in range(32):
            for dealer_card in range(11):
                for usable_ace in range(2):
                    writer.writerow([player_sum, dealer_card, usable_ace, action_for(player_sum, dealer_card, usable_ace)])


def test_basic_strategy_agreement(tmp_path):
    from blackjack.basic_strategy import basic_strategy_action

    path = tmp_path / "policy.csv"
    write_policy(path, basic_strategy_action)
    assert tune.basic_strategy_agreement(path) == {0: 1.0, 1: 1.0}

    # Pedir carta sempre: com ás usável, coincide só onde a basic strategy pede (soft 12–17 e soft 18 contra 9, 10, ás).
    write_policy(path, lambda *state: 1)
    result = tune.basic_strategy_agreement(path)
    assert result[1] == pytest.approx((6 * 10 + 3) / 100)


def test_run_all_trains_evaluates_writes_csv_and_skips_done(tmp_path):
    runs = [r for r in grid_runs("original", algos=("ppo",), seeds=1) if r.hp in ("default", "gamma")]
    kwargs = dict(timesteps=1000, episodes=200, jobs=2, results_dir=tmp_path, log_dir=tmp_path / "logs")

    assert tune.run_all(runs, **kwargs) == []
    tune.update_tuning_csv(tmp_path, runs)

    rows = read_rows(tmp_path / "tuning.csv")
    assert [(r["env"], r["algo"], r["hp"], r["value"], r["seed"]) for r in rows] == [
        ("original", "ppo", "default", "", "0"),
        ("original", "ppo", "gamma", "1.0", "0"),
    ]
    assert list(rows[0]) == tune.TUNING_COLUMNS
    for run in runs:
        assert (tmp_path / "models" / f"{run.run_name}.zip").exists()
        assert "mean_return=" in (tmp_path / "logs" / f"{run.run_name}.log").read_text()
    assert PPO.load(str(tmp_path / "models" / "original_ppo_s0_tune-gamma-1.0.zip"), device="cpu").gamma == 1.0

    # Segunda chamada: tudo já avaliado com o mesmo número de mãos, nada é treinado de novo.
    stamps = {p: p.stat().st_mtime for p in (tmp_path / "models").glob("*.zip")}
    assert tune.run_all(runs, **kwargs) == []
    assert stamps == {p: p.stat().st_mtime for p in (tmp_path / "models").glob("*.zip")}

    # O report e o agreement leem o que ficou gravado.
    assert "| PPO | gamma (padrão 0.99) | 1.0 | 1 |" in tune.report(tmp_path, "original")
    assert "| PPO | padrão: padrão |" in tune.agreement(tmp_path, "original")


def test_failed_run_is_reported_without_stopping_others(tmp_path):
    good = Run("original", "ppo", 0, "default", "")
    bad = Run("original", "ppo", 0, "gamma", "x", (("not_a_hyperparameter", 1),))
    failed = tune.run_all([good, bad], timesteps=1000, episodes=100, jobs=2,
                          results_dir=tmp_path, log_dir=tmp_path / "logs")
    assert failed == [bad]
    assert (tmp_path / "eval" / f"{good.run_name}.csv").exists()


def test_update_tuning_csv_keeps_previous_rows(tmp_path):
    # O confirm acrescenta as linhas do double_down sem apagar as do grid.
    path = tmp_path / "tuning.csv"
    path.write_text("env,algo,hp,value,seed,mean_return\noriginal,ppo,default,,0,-0.05\n", encoding="utf-8")
    run = Run("double_down", "ppo", 0, "default", "")
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / f"{run.run_name}.csv").write_text("episodes,mean_return\n100,-0.03\n", encoding="utf-8")
    tune.update_tuning_csv(tmp_path, [run])
    rows = read_rows(path)
    assert [(r["env"], r["mean_return"]) for r in rows] == [("double_down", "-0.03"), ("original", "-0.05")]


def test_welch_needs_two_seeds_per_group():
    import math

    assert math.isnan(welch_t_test([1.0], [2.0, 3.0])[2])


def test_confirm_runs_with_explicit_alternatives():
    # Escolhida = padrão: compara-se o padrão com alternativas explícitas, uma de cada vez.
    runs = confirm_runs(
        "double_down", {"ppo": {}, "dqn": {}}, seeds=3,
        alternatives={"ppo": {"ent_coef": 0.01}, "dqn": {"target_update_interval": 500}},
    )
    assert len(runs) == 12  # 2 algoritmos × (padrão + 1 alternativa) × 3 seeds
    assert len({r.run_name for r in runs}) == 12
    assert sorted({r.tag for r in runs}) == [
        "tune-default", "tune-ent-coef-0.01", "tune-target-update-interval-500",
    ]
    # O mesmo nome de ficheiro que a grelha usa, por isso o report lê-o sem mudanças.
    assert Run("double_down", "ppo", 0, "ent_coef", "0.01", (("ent_coef", 0.01),)) in runs


def test_confirm_cli_without_anything_to_confirm_fails():
    with pytest.raises(SystemExit):
        tune.main(["confirm", "--env", "double_down"])


def test_curves_table_averages_seeds_at_each_point(tmp_path):
    (tmp_path / "tuning.csv").write_text(
        "env,algo,hp,value,seed,mean_return\n"
        "original,ppo,default,,0,-0.05\noriginal,ppo,default,,1,-0.05\n",
        encoding="utf-8",
    )
    (tmp_path / "curves").mkdir()
    for seed, values in ((0, (-0.10, -0.06)), (1, (-0.08, -0.04))):
        run = Run("original", "ppo", seed, "default", "")
        (tmp_path / "curves" / f"{run.run_name}.csv").write_text(
            f"timesteps,mean_return\n10000,{values[0]}\n20000,{values[1]}\n", encoding="utf-8"
        )
    table = tune.curves(tmp_path, "original", [10000, 15000, 20000, 5000])
    # 15k usa o último ponto até 15k (10k); 5k não tem nenhum ponto.
    assert "| PPO | padrão | -0.0900 ± 0.0141 | -0.0900 ± 0.0141 | -0.0500 ± 0.0141 | — |" in table
