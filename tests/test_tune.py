import csv
import sys

import pytest
from stable_baselines3 import DQN, PPO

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
