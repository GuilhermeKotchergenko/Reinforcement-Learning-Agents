import pytest
from stable_baselines3 import PPO

from blackjack.train import train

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