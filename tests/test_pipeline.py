import pytest
import csv
import math
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO


from blackjack.train import ALGORITHMS, train
from blackjack.basic_strategy import basic_strategy_action
from blackjack.envs import ENVS
from blackjack.evaluate import build_policy_table, play_episodes, build_basic_policy, calculate_metrics, evaluate_basic, evaluate_model, save_evaluation_results, save_policy_table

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


@pytest.mark.parametrize("algo_name", ["dqn", "a2c"])
def test_dqn_multiple_events(tmp_path, algo_name):
    """Verifica se o DQN e o A2C rejeitam o trabalho com múltiplos ambientes."""

    with pytest.raises(ValueError):
        train(
            env_name="original",
            algo_name=algo_name,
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
        ("a2c", [500, 1000]),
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
        eval_seed=123,
    )

    eval_dir = tmp_path / "eval"

    files = list(eval_dir.glob("*.csv"))

    assert len(files) == 1
    assert files[0].name == "original_ppo_s0.csv"

    with files[0].open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert int(rows[0]["episodes"]) == 300

    # A seed de avaliação fica registada, para se saber que mãos foram jogadas.
    assert int(rows[0]["eval_seed"]) == 123


def test_stochastic_mode_and_stochastic_tag_coexist(tmp_path):
    cases = [(False, None), (True, None), (False, "stochastic"), (True, "stochastic")]
    paths = []
    for episodes, (stochastic, tag) in enumerate(cases, start=1):
        paths.append(save_evaluation_results(
            "original", "ppo", 0, episodes, {}, results_dir=tmp_path,
            stochastic=stochastic, tag=tag,
        ))

    assert len(set(paths)) == len(cases)
    for episodes, path in enumerate(paths, start=1):
        with path.open(encoding="utf-8") as file:
            row, = csv.DictReader(file)
        assert int(row["episodes"]) == episodes


# Tabela completa da estratégia básica (baralho infinito, dealer para em 17, só parar/pedir),
# escrita como as tabelas dos livros, independente do código de basic_strategy.py.
# Colunas: carta do dealer 2, 3, ..., 10, ás. S = parar (0), H = pedir carta (1).
DEALER_COLUMNS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]

HARD_TABLE = {
    **{total: "HHHHHHHHHH" for total in range(4, 12)},
    12: "HHSSSHHHHH",
    **{total: "SSSSSHHHHH" for total in range(13, 17)},
    **{total: "SSSSSSSSSS" for total in range(17, 22)},
}

SOFT_TABLE = {
    **{total: "HHHHHHHHHH" for total in range(12, 18)},
    18: "SSSSSSSHHH",
    **{total: "SSSSSSSSSS" for total in range(19, 22)},
}


def test_basic_strategy_full_table():
    """Confere a estratégia básica nos 280 estados alcançáveis."""

    checked = 0

    for usable_ace, table in [(False, HARD_TABLE), (True, SOFT_TABLE)]:
        for player_sum, row in table.items():
            for dealer_card, letter in zip(DEALER_COLUMNS, row):
                expected = 0 if letter == "S" else 1

                assert basic_strategy_action(player_sum, dealer_card, usable_ace) == expected, (
                    player_sum, dealer_card, usable_ace
                )

                checked += 1

    assert checked == 280


class BasicStrategyModel:
    """Modelo falso que segue a estratégia básica a partir da observação achatada.

    Ao contrário de um PPO com poucos passos (que para em todos os estados), escolhe
    ações diferentes conforme o estado, então uma tabela montada errada é detetada.
    """

    def predict(self, observations, deterministic=True):
        observations = np.atleast_2d(observations)

        actions = np.array([
            basic_strategy_action(
                int(obs[:32].argmax()),
                int(obs[32:43].argmax()),
                bool(obs[43:45].argmax()),
            )
            for obs in observations
        ])

        return actions, None


def test_policy_table_matches_model_with_varied_actions():
    """A tabela reproduz o modelo mão a mão, com uma política que não é constante."""

    model = BasicStrategyModel()
    env = ENVS["original"]()

    try:
        policy_table, rows = build_policy_table(env, model)

        # Sem as duas ações, a comparação abaixo passaria mesmo com a tabela trocada.
        assert {row[-1] for row in rows} == {0, 1}

        def table_policy(obs):
            return policy_table[obs.tobytes()]

        def model_policy(obs):
            action, _ = model.predict(obs, deterministic=True)
            return int(action.item())

        table_returns = play_episodes(env, table_policy, episodes=2000, seed=10000)
        model_returns = play_episodes(env, model_policy, episodes=2000, seed=10000)

        assert table_returns == model_returns

        # Cada linha da tabela exportada tem a ação do modelo para aquele estado.
        for player_sum, dealer_card, usable_ace, action in rows:
            assert action == basic_strategy_action(player_sum, dealer_card, bool(usable_ace))

    finally:
        env.close()


class ShapedRewardWrapper(gym.Wrapper):
    """Recompensa de treino diferente do resultado real, como na Tarefa A."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if terminated or truncated:
            info["game_reward"] = reward

        return obs, reward - 0.5, terminated, truncated, info


def test_play_episodes_measures_game_reward():
    """A avaliação mede o game_reward, não a recompensa modelada."""

    env = FlattenObservation(ShapedRewardWrapper(gym.make("Blackjack-v1")))

    try:
        # Pedir carta sempre: todo episódio termina estourando, com game_reward -1.
        returns = play_episodes(env, lambda obs: 1, episodes=200, seed=10000)

        assert set(returns) == {-1.0}

    finally:
        env.close()


@pytest.mark.parametrize("with_game_rewards, expected", [(True, 1.0), (False, -0.75)])
def test_play_episodes_sums_rewards_over_multiple_steps(with_game_rewards, expected):
    class ThreeStepEnv(gym.Env):
        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.steps = iter([(0.25, 2.0), (-0.5, None), (-0.5, -1.0)])
            return 0, {}

        def step(self, action):
            reward, game_reward = next(self.steps)
            info = {}
            if with_game_rewards and game_reward is not None:
                info["game_reward"] = game_reward
            return 0, reward, game_reward == -1.0, False, info

    assert play_episodes(ThreeStepEnv(), lambda obs: 0, episodes=2, seed=10000) == [expected] * 2


class FourFieldEnv(gym.Env):
    """Ambiente mínimo com observação de 4 campos e 3 ações, como o double_down."""

    observation_space = spaces.Tuple((spaces.Discrete(32), spaces.Discrete(11), spaces.Discrete(2), spaces.Discrete(2)))
    action_space = spaces.Discrete(3)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return (12, 2, 0, 1), {}

    def step(self, action):
        return (12, 2, 0, 0), 0.0, True, False, {"game_reward": 0.0}


def test_basic_strategy_rejects_other_observations():
    """A estratégia básica falha com mensagem clara em ambientes com outra observação."""

    with pytest.raises(ValueError, match="3 fields"):
        build_basic_policy(FlattenObservation(FourFieldEnv()))


@pytest.mark.parametrize("env_name", list(ENVS))
def test_basic_strategy_runs_on_compatible_envs(tmp_path, env_name):
    """--policy basic roda em todo ambiente com a observação original e falha nos outros."""

    original_space = ENVS[env_name]().env.observation_space

    if len(original_space) != 3:
        with pytest.raises(ValueError):
            evaluate_basic(env_name, episodes=100, results_dir=tmp_path)
        return

    metrics = evaluate_basic(env_name, episodes=2000, results_dir=tmp_path)

    assert -1.0 <= metrics["mean_return"] <= 1.0
    assert (tmp_path / "eval" / f"{env_name}_basic.csv").exists()


@pytest.mark.parametrize("algo_name", list(ALGORITHMS))
@pytest.mark.parametrize("env_name", list(ENVS))
def test_train_and_evaluate_every_env(tmp_path, env_name, algo_name):
    """Treino curto, curva e avaliação (determinística e estocástica) em todo ambiente de ENVS."""

    run_name = f"{env_name}_{algo_name}_s0"

    model_path = train(
        env_name=env_name,
        algo_name=algo_name,
        seed=0,
        timesteps=1000,
        results_dir=tmp_path,
        eval_freq=1000,
        eval_episodes=50,
    )

    assert model_path == tmp_path / "models" / f"{run_name}.zip"
    assert (tmp_path / "curves" / f"{run_name}.csv").exists()

    metrics, rows = evaluate_model(env_name, algo_name, seed=0, episodes=200, results_dir=tmp_path)

    # Uma linha por estado do espaço original (antes do FlattenObservation).
    original_space = ENVS[env_name]().env.observation_space
    assert len(rows) == math.prod(space.n for space in original_space)

    n_actions = ENVS[env_name]().action_space.n
    assert {row[-1] for row in rows} <= set(range(n_actions))

    assert (tmp_path / "eval" / f"{run_name}.csv").exists()
    assert (tmp_path / "policies" / f"{run_name}.csv").exists()

    stochastic_metrics, _ = evaluate_model(
        env_name, algo_name, seed=0, episodes=200, results_dir=tmp_path, stochastic=True
    )

    assert (tmp_path / "eval" / f"{run_name}__stochastic.csv").exists()
    # Uma sessão de cassino (Tarefa F) soma até 300 mãos com aposta até 8, ×2 se dobrar.
    limit = 2.0 * 8 * 300 if env_name.startswith("casino") else 2.0
    assert -limit <= stochastic_metrics["mean_return"] <= limit
