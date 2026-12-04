from stable_baselines3.common.env_checker import check_env

from blackjack.envs import ENVS


def test_all_registered_envs_pass_check_env():
    for make in ENVS.values():
        check_env(make())


def assert_reports_game_reward(env, episodes=20):
    env.action_space.seed(0)
    env.reset(seed=0)
    for _ in range(episodes):
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            done = terminated or truncated
        assert "game_reward" in info
        env.reset()


def test_custom_envs_report_game_reward():
    # Sem essa chave a avaliação cai na recompensa de treino e mede a coisa errada sem avisar.
    for name, make in ENVS.items():
        if name != "original":
            assert_reports_game_reward(make())
