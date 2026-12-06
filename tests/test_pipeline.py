import pytest
import csv
from stable_baselines3 import PPO


from blackjack.train import train
from blackjack.basic_strategy import basic_strategy_action
from blackjack.envs import ENVS
from blackjack.evaluate import build_policy_table, play_episodes, build_basic_policy, calculate_metrics, evaluate_model, save_policy_table

def test_ppo_multiple_events(tmp_path):
    """Verifica se o PPO treina corretamente com os quatro ambientes."""

    model_path = train(
        env_name="original",
        algo_name="ppo",
        seed=0,
        timesteps=1000,
        #Pasta temporária fornecida pelo pytest evitando alterar os resultados reais
        results_dir=tmp_path,
        n_envs=4,
    )

    assert model_path.exists()

    model = PPO.load(str(model_path))

    #Os 2048 passos são distribuídos pelos quatro ambientes igualmente
    assert model.n_steps == 512


def test_dqn_multiple_events(tmp_path):
    """Verifica se o DQN rejeita o trabalho com múltiplos ambientes."""

    with pytest.raises(ValueError):
        train(
            env_name="original",
            algo_name="dqn",
            seed=0,
            timesteps=1000,
            results_dir=tmp_path,
            n_envs=4,
        )


@pytest.mark.parametrize(
    "player_sum, dealer_card, expected_action",
    [
        (11, 10, 1),
        (12,3,1),
        (12,4,0),
        (12,6,0),
        (13,5,0),
        (14,7,1),
        (16,6,0),
        (16,1,1),
        (17,10,0),
        (20,1,0)
    ],
)
def test_basic_strategy_hard(player_sum, dealer_card, expected_action):
    """Verifica as decisões da estratégia básica para mãos hard."""

    assert basic_strategy_action(player_sum, dealer_card, False) == expected_action


@pytest.mark.parametrize(
    "player_sum, dealer_card, expected_action",
    [
        (11, 10, 1),
        (17,6,1),
        (17,10,1),
        (18,3,0),
        (18,8,0),
        (18,9,1),
        (18,1,1),
        (19,10,0),
        (19,4,0),
        (20,1,0)
    ],
)
def test_basic_strategy_soft(player_sum, dealer_card, expected_action):
    """Verifica as decisões da estratégia básica para mãos soft."""

    assert basic_strategy_action(player_sum, dealer_card, True) == expected_action



def test_policy_table(tmp_path):
    """Verifica a dimensão e as ações da tabela de políticas."""

    model_path = train(
        env_name="original",
        algo_name="ppo",
        seed=0,
        timesteps=1000,
        results_dir=tmp_path,
    )

    model = PPO.load(str(model_path), device="cpu")
    env = ENVS["original"]()

    try:
        policy_table, rows = build_policy_table(env, model)

        assert len(policy_table) == 704
        assert len(rows) == 704

        assert set(policy_table.values()).issubset({0,1})

        file_path = save_policy_table(
            env_name="original",
            algo_name="ppo",
            seed=0,
            rows=rows,
            results_dir=tmp_path,
        )

        assert file_path.exists()

        with file_path.open("r", encoding="utf-8") as file:
            csv_rows = list(csv.DictReader(file))

        assert len(csv_rows) == 704

        assert {int(row["action"]) for row in csv_rows}.issubset({0,1})

    finally:
        env.close()



def test_policy_table_equivalence(tmp_path):
    """Verifica se a tabela reproduz as decisões do modelo."""

    model_path = train(
        env_name="original",
        algo_name="ppo",
        seed=0,
        timesteps=1000,
        results_dir=tmp_path,
    )

    model = PPO.load(str(model_path), device="cpu")
    env = ENVS["original"]()

    try:
        policy_table, _ = build_policy_table(env, model)

        def table_policy(obs):
            return policy_table[obs.tobytes()]

        def model_policy(obs):
            action, _ = model.predict(obs, deterministic=True)
            return int(action.item())

        table_returns = play_episodes(env, table_policy, episodes=2000, seed=10000)

        model_returns = play_episodes(env, model_policy, episodes=2000, seed=10000)

        assert table_returns == model_returns

    finally:
        env.close()


def test_basic_strategy_evaluation():
    """Valida o retorno médio da estratégia básica em 50000 mãos."""

    env = ENVS["original"]()

    try:
        policy = build_basic_policy(env)

        returns = play_episodes(env, policy, episodes=50000, seed=10000)

        metrics = calculate_metrics(returns)

        assert len(returns) == 50000

        # Intervalo de retorno esperado definido no plano.
        assert -0.10 <= metrics["mean_return"] <= 0.0

    finally:
        env.close()



@pytest.mark.parametrize(
    "algo_name, expected_timesteps",
    [
        ("ppo", [500, 1000, 1500, 2000]),
        ("dqn", [500, 1000]),
     ],
)
def test_learning_curve(tmp_path, algo_name, expected_timesteps):
    """Verifica a persistência do modelo e a curva de aprendizagem."""

    model_path = train(
        env_name="original",
        algo_name=algo_name,
        seed=0,
        timesteps=1000,
        results_dir=tmp_path,
        eval_freq=500,
        eval_episodes=200,
    )

    assert model_path.exists()
    assert model_path.suffix == ".zip"

    curve_path = (tmp_path / "curves" / f"original_{algo_name}_s0.csv")

    assert curve_path.exists()

    with curve_path.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == len(expected_timesteps)

    assert [int(row["timesteps"]) for row in rows] == expected_timesteps

    for row in rows:
        assert -1.0 <= float(row["mean_return"]) <= 1.0



def test_evaluation_overwrite(tmp_path):
    """Verifica se uma nova avaliação substitui a anterior."""

    train(
        env_name="original",
        algo_name="ppo",
        seed=0,
        timesteps=1000,
        results_dir=tmp_path,
    )

    evaluate_model(
        env_name="original",
        algo_name="ppo",
        seed=0,
        episodes=200,
        results_dir=tmp_path,
    )

    evaluate_model(
        env_name="original",
        algo_name="ppo",
        seed=0,
        episodes=300,
        results_dir=tmp_path,
    )

    eval_dir = tmp_path / "eval"

    files = list(eval_dir.glob("*.csv"))

    assert len(files) == 1
    assert files[0].name == "original_ppo_s0.csv"

    with files[0].open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert int(rows[0]["episodes"]) == 300
