import pytest
from stable_baselines3 import PPO

from blackjack.train import train
from blackjack.basic_strategy import basic_strategy_action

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