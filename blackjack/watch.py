"""Mostrar o agente a jogar Blackjack-v1, ao vivo numa janela ou num vídeo da aprendizagem.

Uso:
    .venv/bin/python -m blackjack.watch human --model results/models/original_ppo_s0.zip
    .venv/bin/python -m blackjack.watch video --out docs/apresentacao/video-aprendizagem.mp4
"""

import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gymnasium.envs.toy_text.blackjack import sum_hand, usable_ace

from blackjack.envs import ENVS
from blackjack.evaluate import (build_policy_table, calculate_metrics,
                                enumerate_observations, play_episodes)
from blackjack.optimal_policy import solve
from blackjack.tune import reachable_states

ACTIONS = {0: "Parar", 1: "Pedir carta"}
OUTCOMES = {1: "Vitória (+1)", 0: "Empate (0)", -1: "Derrota (−1)"}
# Passos de treino em que o vídeo mostra o agente; o PPO arredonda para múltiplos de 2048.
STAGES = (0, 2_048, 10_000, 50_000, 200_000)
EVAL_SEED = 10000
FPS = 10


def fmt(x: float) -> str:
    """Formatar um número com sinal, 3 casas decimais e vírgula, para os textos do vídeo.

    Args:
        x (float): Valor a formatar, normalmente um retorno médio por mão. Unidade: a do valor
            (unidades de aposta nos retornos). Intervalo: qualquer real.

    Returns:
        str: Texto como `+0,123` ou `−0,046`, com o sinal menos tipográfico (U+2212).
    """
    return f"{x:+.3f}".replace(".", ",").replace("-", "−")


def cards(hand: list[int]) -> str:
    """Converter as cartas de uma mão em texto, com o ás escrito como `A`.

    Args:
        hand (list[int]): Valores das cartas, como em `env.unwrapped.player`. Unidade: pontos da
            carta (1 = ás). Intervalo: inteiros de 1 a 10 (as figuras já valem 10).

    Returns:
        str: Cartas separadas por vírgulas, ex. `A, 10, 5`.
    """
    return ", ".join("A" if card == 1 else str(card) for card in hand)


def describe(env, reveal: bool = False) -> tuple[str, str]:
    """Descrever em texto as mãos do jogador e do dealer, para o terminal e para o vídeo.

    Enquanto `reveal` for falso só aparece a primeira carta do dealer; a outra fica como `?`.

    Args:
        env (gym.Env): Ambiente de Blackjack, com ou sem wrappers, já reiniciado. Unidade: sem
            unidade. Intervalo: qualquer ambiente cujo `unwrapped` tenha as listas `player` e
            `dealer` do `BlackjackEnv` do Gymnasium.
        reveal (bool): Se verdadeiro, mostra todas as cartas e a soma do dealer (fim da mão).
            Unidade: sem unidade. Intervalo: True ou False.

    Returns:
        tuple[str, str]: Texto do jogador (cartas, soma e avisos de ás que vale 11 e de passar de
            21) e texto do dealer.
    """

    game = env.unwrapped
    ace = " (ás vale 11)" if usable_ace(game.player) else ""
    player = f"Jogador: {cards(game.player)}  →  soma {sum_hand(game.player)}{ace}"
    if sum_hand(game.player) > 21:
        player += " (passou de 21)"
    if reveal:
        total = sum_hand(game.dealer)
        dealer = f"Dealer: {cards(game.dealer)}  →  soma {total}" + (" (passou de 21)" if total > 21 else "")
    else:
        dealer = f"Dealer: {cards(game.dealer[:1])}, ?"
    return player, dealer


def load_model(path: Path, algo: str):
    """Carregar no CPU um modelo SB3 gravado, para o ver a jogar.

    Args:
        path (Path): Ficheiro `.zip` do modelo. Unidade: sem unidade. Intervalo: caminho de um
            ficheiro que exista.
        algo (str): Algoritmo com que o modelo foi treinado. Unidade: sem unidade. Intervalo:
            qualquer chave de `blackjack.train.ALGORITHMS` (`ppo`, `dqn` ou `a2c`).

    Returns:
        BaseAlgorithm: Modelo carregado com `device="cpu"`.

    Raises:
        SystemExit: Se `path` não existir; a mensagem diz como treinar um modelo no modo `video`.
        KeyError: Se `algo` não for uma chave de `ALGORITHMS`.
    """
    from blackjack.train import ALGORITHMS

    if not path.exists():
        raise SystemExit(
            f"Modelo {path} não existe. Treine um com:\n"
            "  .venv/bin/python -m blackjack.watch video --save-model results/models/video_ppo_s0.zip"
        )
    return ALGORITHMS[algo].load(str(path), device="cpu")


# ------------------------------------------------------------------ modo ao vivo


def watch_live(model_path: Path, algo: str, hands: int, seed: int) -> None:
    """Mostrar o agente a jogar na janela do pygame e escrever cada decisão no terminal.

    Usa o Blackjack original com `render_mode="human"` e a política determinística do modelo. A mão
    `i` (a contar de 0) começa com a seed `seed + i`, e há uma pausa de 2 segundos depois de cada
    mão.

    Args:
        model_path (Path): Ficheiro `.zip` do modelo. Unidade: sem unidade. Intervalo: caminho de um
            ficheiro que exista.
        algo (str): Algoritmo do modelo. Unidade: sem unidade. Intervalo: `ppo`, `a2c` ou `dqn`.
        hands (int): Número de mãos a jogar. Unidade: mãos. Intervalo: inteiro ≥ 0.
        seed (int): Seed da primeira mão. Unidade: sem unidade. Intervalo: inteiro ≥ 0.

    Raises:
        SystemExit: Se `model_path` não existir (vem de `load_model`).
    """

    model = load_model(model_path, algo)
    env = ENVS["original"](render_mode="human")
    total = 0.0
    try:
        for hand in range(hands):
            obs, _ = env.reset(seed=seed + hand)
            print(f"\nMão {hand + 1}/{hands}")
            print("  " + "  |  ".join(describe(env)))
            done = False
            while not done:
                action = int(model.predict(obs, deterministic=True)[0])
                obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                print(f"  {ACTIONS[action]:<12}" + "  |  ".join(describe(env, reveal=done)))
            total += reward
            print(f"  {OUTCOMES[int(np.sign(reward))]}   (acumulado: {total:+.0f})")
            time.sleep(2)
    finally:
        env.close()


# ------------------------------------------------------------------ modo vídeo


class Video:
    """Vídeo de 1280 × 720 desenhado com o matplotlib e enviado ao ffmpeg, sem imagens no disco.

    Attributes:
        plt (module): O `matplotlib.pyplot`, já com o backend `Agg`. Não deve ser alterado depois
            da criação.
        fps (int): Fotogramas por segundo do vídeo. Não deve ser alterado depois da criação.
        fig (matplotlib.figure.Figure): Figura de 12,8 × 7,2 polegadas a 100 dpi onde se desenha
            cada ecrã; as funções de desenho limpam-na e voltam a desenhar nela. Não deve ser
            substituída depois da criação.
        proc (subprocess.Popen): Processo do ffmpeg que recebe os fotogramas RGB pelo stdin e grava
            o vídeo em H.264. Não deve ser alterado depois da criação.
    """

    def __init__(self, path: Path, fps: int = FPS):
        """Criar a figura e arrancar o ffmpeg, que vai gravar o vídeo em `path`.

        Cria a pasta de `path` se não existir. O ffmpeg tem de estar no PATH.

        Args:
            path (Path): Ficheiro de vídeo a gravar, ex. `.mp4`; é substituído se já existir.
                Unidade:
                sem unidade. Intervalo: qualquer caminho onde se possa escrever.
            fps (int): Fotogramas por segundo. Unidade: fotogramas por segundo. Intervalo: inteiro >
                0.

        Raises:
            FileNotFoundError: Se o executável `ffmpeg` não for encontrado.
        """
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.plt = plt
        self.fps = fps
        self.fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", "1280x720", "-r", str(fps), "-i", "-",
             "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", str(path)],
            stdin=subprocess.PIPE,
        )

    def hold(self, seconds: float) -> None:
        """Manter o ecrã atual no vídeo durante `seconds`, enviando o mesmo fotograma ao ffmpeg.

        Args:
            seconds (float): Duração. Unidade: segundos. Intervalo: real ≥ 0; envia
                `round(seconds * fps)` fotogramas, com um mínimo de 1.
        """
        self.fig.canvas.draw()
        frame = np.asarray(self.fig.canvas.buffer_rgba())[..., :3].tobytes()
        for _ in range(max(1, round(seconds * self.fps))):
            self.proc.stdin.write(frame)

    def close(self) -> None:
        """Fechar a entrada do ffmpeg, esperar que acabe de gravar o vídeo e fechar a figura.

        Raises:
            RuntimeError: Se o ffmpeg terminar com código diferente de 0 (a figura fica por fechar).
        """
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg falhou a escrever o vídeo")
        self.plt.close(self.fig)


def card_slide(video: Video, title: str, lines: list[str], seconds: float) -> None:
    """Desenhar um cartão de texto em fundo verde e mantê-lo no vídeo durante `seconds`.

    Args:
        video (Video): Vídeo onde desenhar. Unidade: sem unidade. Intervalo: um `Video` ainda
            aberto.
        title (str): Título, a negrito no topo. Unidade: sem unidade. Intervalo: qualquer string
            que caiba numa linha.
        lines (list[str]): Linhas centradas por baixo do título, de cima para baixo. Unidade: sem
            unidade. Intervalo: lista de strings; cada linha desce 7,5% da altura, por isso só cabem
            cerca de 8.
        seconds (float): Tempo no ecrã. Unidade: segundos. Intervalo: real ≥ 0 (pelo menos 1
            fotograma).
    """
    fig = video.fig
    fig.clf()
    fig.patch.set_facecolor("#0b3d2e")
    fig.text(0.5, 0.78, title, ha="center", va="center", fontsize=30, color="white", weight="bold")
    for i, line in enumerate(lines):
        fig.text(0.5, 0.6 - i * 0.075, line, ha="center", va="center", fontsize=19, color="#e8f1ec")
    video.hold(seconds)


def pick_hands(env) -> list[int]:
    """Escolher as seeds de três mãos que mostram decisões diferentes, para as repetir em cada fase.

    Percorre as seeds a partir de 0 e procura, um tipo de cada vez e por esta ordem, uma mão sem ás
    usável com: soma 12–16 contra dealer fraco (2–6), soma 12–16 contra dealer forte (7–10 ou ás) e
    soma ≤ 11.

    Args:
        env (gym.Env): Ambiente onde as mãos vão ser jogadas; é reiniciado uma vez por seed testada.
            Unidade: sem unidade. Intervalo: ambiente cujo `unwrapped` seja um `BlackjackEnv`.

    Returns:
        list[int]: Três seeds (inteiros ≥ 0), pela ordem dos tipos acima.
    """

    wanted = [
        lambda s, d: 12 <= s <= 16 and 2 <= d <= 6,
        lambda s, d: 12 <= s <= 16 and (d >= 7 or d == 1),
        lambda s, d: s <= 11,
    ]
    seeds = []
    seed = 0
    while wanted:
        env.reset(seed=seed)
        game = env.unwrapped
        if not usable_ace(game.player) and wanted[0](sum_hand(game.player), game.dealer[0]):
            seeds.append(seed)
            wanted.pop(0)
        seed += 1
    return seeds


def hit_probability(model, obs: np.ndarray) -> float:
    """Devolver a probabilidade que a rede do modelo dá a pedir carta numa observação.

    Args:
        model (BaseAlgorithm): Modelo cuja política tem `get_distribution`. Unidade: sem unidade.
            Intervalo: PPO ou A2C.
        obs (np.ndarray): Observação achatada do Blackjack original (one-hot de 45 posições), como o
            ambiente a devolve. Unidade: sem unidade. Intervalo: observação válida de
            `ENVS["original"]`.

    Returns:
        float: Probabilidade da ação 1 (pedir carta). Unidade: sem unidade. Intervalo: 0 a 1.
    """
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    return float(model.policy.get_distribution(obs_tensor).distribution.probs[0, 1].detach())


def evaluate(model, env, episodes: int) -> dict[str, float]:
    """Avaliar a política determinística do modelo em mãos a partir da seed EVAL_SEED.

    Como no resto do projeto, tabela a ação do modelo em todas as observações e joga com essa
    tabela.

    Args:
        model (BaseAlgorithm): Modelo SB3 a avaliar. Unidade: sem unidade. Intervalo: qualquer
            modelo treinado no Blackjack original.
        env (gym.Env): Ambiente de avaliação. Unidade: sem unidade. Intervalo: ambiente com
            `FlattenObservation` por fora, ex. `ENVS["original"]()`.
        episodes (int): Mãos a jogar. Unidade: mãos. Intervalo: inteiro ≥ 1.

    Returns:
        dict[str, float]: `mean_return` e `std_return` (unidades de aposta por mão) e `win_rate`,
            `draw_rate` e `loss_rate` (frações entre 0 e 1).

    Raises:
        ValueError: Se `env` não tiver `FlattenObservation` por fora, ou se `episodes` ≤ 0.
    """

    table, _ = build_policy_table(env, model)
    return calculate_metrics(play_episodes(env, lambda obs: table[obs.tobytes()], episodes, EVAL_SEED))


def hand_frame(video: Video, env, header: str, lines: list[tuple[str, str]], reveal: bool) -> None:
    """Desenhar o ecrã de uma mão (imagem do jogo à esquerda, textos à direita), sem o gravar.

    Args:
        video (Video): Vídeo onde desenhar. Unidade: sem unidade. Intervalo: um `Video` ainda
            aberto.
        env (gym.Env): Ambiente com a mão em curso. Unidade: sem unidade. Intervalo: Blackjack com
            `render_mode="rgb_array"`.
        header (str): Cabeçalho; a primeira linha sai a negrito e cada linha seguinte com letra 4
            pontos mais pequena. Unidade: sem unidade. Intervalo: string com até 4 linhas.
        lines (list[tuple[str, str]]): Pares (texto, cor do matplotlib) escritos por baixo das mãos.
            Unidade: sem unidade. Intervalo: lista curta; cada linha desce 6,5% da altura.
        reveal (bool): Se verdadeiro, mostra a mão inteira do dealer no texto (ver `describe`).
            Unidade: sem unidade. Intervalo: True ou False.
    """
    fig = video.fig
    fig.clf()
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.01, 0.08, 0.47, 0.84])
    ax.imshow(env.render())
    ax.axis("off")
    for i, line in enumerate(header.split("\n")):
        fig.text(0.52, 0.9 - i * 0.055, line, fontsize=20 - 4 * i, weight="bold" if i == 0 else "normal")
    player, dealer = describe(env, reveal)
    fig.text(0.52, 0.74, player, fontsize=16)
    fig.text(0.52, 0.68, dealer, fontsize=16)
    for i, (text, color) in enumerate(lines):
        fig.text(0.52, 0.56 - i * 0.065, text, fontsize=15, color=color)


def play_shown_hand(video: Video, model, env, seed: int, header: str, optimal: dict) -> None:
    """Jogar uma mão no vídeo, mostrando em cada decisão a escolha do agente e a jogada ótima.

    Cada decisão fica 3 segundos no ecrã, com a probabilidade de pedir carta, a ação determinística
    do agente e se coincide com a política ótima. O resultado, com o dealer à vista, fica 2,5
    segundos.

    Args:
        video (Video): Vídeo onde desenhar. Unidade: sem unidade. Intervalo: um `Video` ainda
            aberto.
        model (BaseAlgorithm): Agente a mostrar. Unidade: sem unidade. Intervalo: PPO ou A2C (ver
            `hit_probability`).
        env (gym.Env): Blackjack original com `render_mode="rgb_array"`. Unidade: sem unidade.
            Intervalo: ex. `ENVS["original"](render_mode="rgb_array")`.
        seed (int): Seed da mão, ex. de `pick_hands`. Unidade: sem unidade. Intervalo: inteiro ≥ 0.
        header (str): Cabeçalho dos ecrãs (ver `hand_frame`). Unidade: sem unidade. Intervalo:
            string com até 4 linhas.
        optimal (dict): Política de `optimal_policy.solve()`, `(soma, carta do dealer, ás usável,
            can_double) -> ação`; usa-se a entrada `can_double = 0`. Unidade: sem unidade.
            Intervalo: qualquer dicionário; estados em falta contam como parar.
    """
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        game = env.unwrapped
        state = (sum_hand(game.player), game.dealer[0], int(usable_ace(game.player)), 0)
        p_hit = hit_probability(model, obs)
        action = int(model.predict(obs, deterministic=True)[0])
        best = optimal.get(state, 0)
        verdict = ("✓ igual à jogada ótima", "green") if action == best else (
            f"✗ a jogada ótima era: {ACTIONS[best]}", "firebrick")
        hand_frame(video, env, header, [
            (f"A rede dá {p_hit:.0%} de probabilidade a pedir carta", "black"),
            (f"O agente escolhe: {ACTIONS[action]}", "navy"),
            verdict,
        ], reveal=False)
        video.hold(3.0)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    hand_frame(video, env, header, [(f"Resultado: {OUTCOMES[int(np.sign(reward))]}", "black")], reveal=True)
    video.hold(2.5)


def curve_slides(video: Video, stage_points: list[tuple[int, float]], optimal_return: float, stick_return: float) -> None:
    """Desenhar aos poucos as curvas de aprendizagem do PPO no original e os pontos deste vídeo.

    Lê `results/curves/original_ppo_s<0-9>.csv` a partir da pasta atual. Acrescenta um ponto de cada
    curva por ecrã (0,25 segundos cada) e deixa o gráfico completo 6 segundos. Sem curvas, não
    desenha nada.

    Args:
        video (Video): Vídeo onde desenhar. Unidade: sem unidade. Intervalo: um `Video` ainda
            aberto.
        stage_points (list[tuple[int, float]]): Pontos (passos de treino, retorno médio) do agente
            deste vídeo, desenhados a laranja. Unidade: passos de treino e unidades de aposta por
            mão. Intervalo: lista não vazia, passos ≥ 0 (o ponto em 0 é desenhado em 1).
        optimal_return (float): Retorno da política ótima, linha verde. Unidade: unidades de aposta
            por mão. Intervalo: qualquer real.
        stick_return (float): Retorno de parar sempre, linha cinzenta. Unidade: unidades de aposta
            por mão. Intervalo: qualquer real.
    """

    curves = [pd.read_csv(p) for p in sorted(Path("results/curves").glob("original_ppo_s[0-9].csv"))]
    fig = video.fig
    n = min(len(c) for c in curves) if curves else 0
    for upto in range(1, n + 1):
        fig.clf()
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.08, 0.12, 0.62, 0.74])
        for c in curves:
            ax.plot(c.timesteps[:upto], c.mean_return[:upto], color="tab:blue", alpha=0.35, lw=1.5)
        if curves:
            mean = np.mean([c.mean_return[:upto] for c in curves], axis=0)
            ax.plot(curves[0].timesteps[:upto], mean, color="tab:blue", lw=3, label="PPO, média de 5 seeds")
        xs, ys = zip(*[(max(t, 1), r) for t, r in stage_points])
        ax.scatter(xs, ys, color="tab:orange", zorder=5, s=60, label="agente deste vídeo")
        ax.axhline(optimal_return, color="green", ls="--", label=f"ótimo ({fmt(optimal_return)})")
        ax.axhline(stick_return, color="gray", ls=":", label=f"parar sempre ({fmt(stick_return)})")
        ax.set_xscale("symlog", linthresh=2048)
        ax.set_xlim(0, 210_000)
        ax.set_xlabel("passos de treino (decisões)")
        ax.set_ylabel("retorno médio por mão")
        ax.set_title("Curva de aprendizagem no Blackjack original", fontsize=18)
        ax.legend(loc="lower right")
        fig.text(0.73, 0.75, "Como ler:", fontsize=15, weight="bold")
        for i, line in enumerate([
            "Cada ponto: 10 000 mãos",
            "jogadas com a política atual.",
            "",
            "Abaixo de 0 é normal: a casa",
            "tem vantagem, nenhuma",
            "política ganha dinheiro.",
            "",
            "Depois de ~30 000 passos",
            "as melhorias são pequenas.",
        ]):
            fig.text(0.73, 0.69 - i * 0.05, line, fontsize=13)
        video.hold(0.25 if upto < n else 6)


def policy_slide(video: Video, model, env, optimal: dict) -> float:
    """Desenhar a política do agente ao lado da ótima e devolver a concordância entre as duas.

    A concordância conta os 280 estados de decisão (`reachable_states`, com e sem ás usável); os
    mapas só mostram as somas duras de 4 a 21 contra cada carta do dealer, com as diferenças a azul.
    O ecrã fica 9 segundos no vídeo.

    Args:
        video (Video): Vídeo onde desenhar. Unidade: sem unidade. Intervalo: um `Video` ainda
            aberto.
        model (BaseAlgorithm): Agente treinado no original; `num_timesteps` aparece no título.
            Unidade: sem unidade. Intervalo: qualquer modelo SB3 do original.
        env (gym.Env): Blackjack original, usado para enumerar as observações. Unidade: sem unidade.
            Intervalo: ambiente com `FlattenObservation` por fora.
        optimal (dict): Política de `optimal_policy.solve()`; usa-se a entrada `can_double = 0`.
            Unidade: sem unidade. Intervalo: qualquer dicionário; estados em falta contam como
            parar.

    Returns:
        float: Fração dos 280 estados em que o agente escolhe a mesma ação que a política ótima.
            Unidade: sem unidade. Intervalo: 0 a 1.

    Raises:
        ValueError: Se `env` não tiver `FlattenObservation` por fora.
    """

    all_states, all_obs = enumerate_observations(env)
    index = {s: i for i, s in enumerate(all_states)}
    states = list(reachable_states())
    actions = model.predict(all_obs[[index[s] for s in states]], deterministic=True)[0]
    agent = {s: int(a) for s, a in zip(states, actions)}
    agreement = np.mean([agent[s] == optimal.get((*s, 0), 0) for s in states])

    sums = range(21, 3, -1)
    dealers = range(1, 11)
    fig = video.fig
    fig.clf()
    fig.patch.set_facecolor("white")
    for col, (name, pick) in enumerate([(f"Agente ({model.num_timesteps:,} passos)".replace(",", " "), agent),
                                        ("Política ótima", {s: optimal.get((*s, 0), 0) for s in states})]):
        ax = fig.add_axes([0.06 + col * 0.36, 0.1, 0.3, 0.75])
        grid = np.array([[pick[(s, d, 0)] for d in dealers] for s in sums])
        ax.imshow(grid, cmap="RdYlGn_r", vmin=-0.5, vmax=1.5, aspect="auto")
        for i, s in enumerate(sums):
            for j, d in enumerate(dealers):
                wrong = col == 0 and agent[(s, d, 0)] != optimal.get((s, d, 0, 0), 0)
                ax.text(j, i, "P" if grid[i, j] else "S", ha="center", va="center", fontsize=9,
                        weight="bold" if wrong else "normal", color="black" if not wrong else "blue")
        ax.set_xticks(range(10), ["A"] + [str(d) for d in range(2, 11)])
        ax.set_yticks(range(len(sums)), [str(s) for s in sums])
        ax.set_xlabel("carta visível do dealer")
        ax.set_ylabel("soma do jogador (sem ás usável)")
        ax.set_title(name, fontsize=16)
    fig.text(0.76, 0.75, "P = pedir carta", fontsize=14, color="firebrick")
    fig.text(0.76, 0.70, "S = parar", fontsize=14, color="green")
    fig.text(0.76, 0.6, f"Concordância: {agreement:.0%}", fontsize=16, weight="bold")
    fig.text(0.76, 0.55, "dos 280 estados de decisão", fontsize=13)
    fig.text(0.76, 0.45, "Letras azuis: onde o agente", fontsize=13, color="blue")
    fig.text(0.76, 0.41, "difere da política ótima.", fontsize=13, color="blue")
    if agreement >= 0.9:
        fig.text(0.76, 0.3, "São casos de fronteira, onde", fontsize=13)
        fig.text(0.76, 0.26, "pedir e parar dão retornos", fontsize=13)
        fig.text(0.76, 0.22, "parecidos.", fontsize=13)
    video.hold(9)
    return float(agreement)


def project_line() -> list[str]:
    """Devolver a linha com o retorno médio dos treinos finais do PPO no original.

    Lê `results/eval/original_ppo_s<0-9>.csv` a partir da pasta atual, para o vídeo não contradizer
    a apresentação.

    Returns:
        list[str]: Uma linha com o número de treinos e a média dos seus `mean_return` (unidades de
            aposta por mão), ou lista vazia se não houver ficheiros.
    """

    evals = [pd.read_csv(p).iloc[0] for p in sorted(Path("results/eval").glob("original_ppo_s[0-9].csv"))]
    if not evals:
        return []
    mean = np.mean([e.mean_return for e in evals])
    return [f"(Este vídeo é 1 treino. Nos {len(evals)} treinos finais do projeto, o PPO ficou em {fmt(mean)}.)"]


def make_video(out: Path, seed: int, stages=STAGES, eval_episodes: int = 50_000, model_out: Path | None = None) -> None:
    """Treinar um PPO no Blackjack original e gravar em `out` o vídeo explicativo da aprendizagem.

    O vídeo tem a introdução, a avaliação e as três mãos de `pick_hands` em cada fase de `stages`,
    a curva de aprendizagem, a política final contra a ótima e o resumo. Lê `results/curves` e
    `results/eval` a partir da pasta atual; se faltarem, a curva e a linha dos treinos finais ficam
    de fora. Põe o pygame sem janela (`SDL_VIDEODRIVER=dummy`, se ainda não estiver definido) e o
    torch com um só fio.

    Args:
        out (Path): Ficheiro de vídeo a gravar (H.264, 1280 × 720, 10 fotogramas por segundo).
            Unidade: sem unidade. Intervalo: qualquer caminho onde se possa escrever; é substituído
            se já existir.
        seed (int): Seed do PPO. Unidade: sem unidade. Intervalo: inteiro ≥ 0.
        stages (tuple[int, ...]): Momentos do treino em que o agente é mostrado. Unidade: passos de
            treino. Intervalo: inteiros ≥ 0 por ordem crescente; o PPO treina em blocos de 2048
            passos, por isso pode passar um pouco do pedido, e uma fase que não passe do total já
            treinado repete o mesmo modelo.
        eval_episodes (int): Mãos de cada avaliação (fases e "parar sempre"). Unidade: mãos.
            Intervalo: inteiro ≥ 1.
        model_out (Path | None): Onde gravar o PPO final (`.zip`), para usar no modo `human`; com
            None não grava. Unidade: sem unidade. Intervalo: caminho de ficheiro ou None.

    Raises:
        FileNotFoundError: Se o executável `ffmpeg` não for encontrado.
        RuntimeError: Se o ffmpeg falhar a escrever o vídeo.
    """

    import torch
    from stable_baselines3 import PPO

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    torch.set_num_threads(1)
    env = ENVS["original"](render_mode="rgb_array")
    eval_env = ENVS["original"]()
    optimal, optimal_return = solve()
    hands = pick_hands(env)
    stick_return = calculate_metrics(play_episodes(eval_env, lambda o: 0, eval_episodes, EVAL_SEED))["mean_return"]

    model = PPO("MlpPolicy", ENVS["original"](), seed=seed, device="cpu", n_steps=2048)
    video = Video(out)
    try:
        card_slide(video, "Um agente a aprender Blackjack", [
            "Ambiente: Blackjack-v1 do Gymnasium. Algoritmo: PPO (Stable-Baselines3).",
            "Objetivo: ficar mais perto de 21 do que o dealer, sem passar.",
            "Em cada passo o agente escolhe: parar ou pedir carta.",
            "Recompensa no fim da mão: +1 vitória, 0 empate, −1 derrota.",
            "O agente só vê: a sua soma, a carta visível do dealer e se tem ás usável.",
        ], 9)
        card_slide(video, "O que vamos ver", [
            f"O mesmo agente em {len(stages)} momentos do treino,",
            "sempre a jogar as mesmas 3 mãos (mesmas cartas),",
            "para se ver a decisão a mudar enquanto ele aprende.",
            "No fim: a curva de aprendizagem e a política final contra a ótima.",
        ], 7)

        stage_points = []
        for stage in stages:
            if stage > model.num_timesteps:
                model.learn(stage - model.num_timesteps, reset_num_timesteps=False)
            metrics = evaluate(model, eval_env, eval_episodes)
            stage_points.append((model.num_timesteps, metrics["mean_return"]))
            label = "Antes de treinar (pesos aleatórios)" if model.num_timesteps == 0 else \
                f"Após {model.num_timesteps:,} passos de treino".replace(",", " ")
            card_slide(video, label, [
                f"Retorno médio: {fmt(metrics['mean_return'])} por mão  (ótimo: {fmt(optimal_return)})",
                f"Vitórias: {metrics['win_rate']:.0%}   Empates: {metrics['draw_rate']:.0%}   "
                f"Derrotas: {metrics['loss_rate']:.0%}",
                f"(medido em {eval_episodes:,} mãos)".replace(",", " "),
            ], 4.5)
            for i, hand_seed in enumerate(hands):
                play_shown_hand(video, model, env, hand_seed, f"{label}\nmão {i + 1} de 3", optimal)

        curve_slides(video, stage_points, optimal_return, stick_return)
        agreement = policy_slide(video, model, eval_env, optimal)
        final = stage_points[-1][1]
        card_slide(video, "Resultado final", [
            f"Parar sempre: {fmt(stick_return)} por mão",
            f"Agente sem treino: {fmt(stage_points[0][1])}   →   agente treinado: {fmt(final)}",
            f"Política ótima (programação dinâmica, valor exato): {fmt(optimal_return)}",
            f"O agente fica a {fmt(abs(final - optimal_return))[1:]} do ótimo e concorda com ele em {agreement:.0%} dos estados.",
            "Perder um pouco é o melhor possível: a casa tem vantagem no Blackjack.",
        ] + project_line(), 11)
    finally:
        video.close()
        env.close()
        eval_env.close()
    if model_out is not None:
        model.save(str(model_out))


def main() -> None:
    """Ler os argumentos da linha de comandos e correr o modo `human` (janela ao vivo) ou `video`.

    Raises:
        SystemExit: Se os argumentos forem inválidos ou, no modo `human`, se o modelo não existir.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    live = sub.add_parser("human", help="janela ao vivo com o render do Gymnasium")
    live.add_argument("--model", type=Path, default=Path("results/models/video_ppo_s0.zip"))
    live.add_argument("--algo", default="ppo", choices=["ppo", "a2c", "dqn"])
    live.add_argument("--hands", type=int, default=10)
    live.add_argument("--seed", type=int, default=0)
    rec = sub.add_parser("video", help="treina um PPO e grava o vídeo explicativo")
    rec.add_argument("--out", type=Path, default=Path("docs/apresentacao/video-aprendizagem.mp4"))
    rec.add_argument("--seed", type=int, default=0)
    rec.add_argument("--save-model", type=Path, default=None, help="guardar o PPO final, para usar no modo human")
    args = parser.parse_args()

    if args.mode == "human":
        watch_live(args.model, args.algo, args.hands, args.seed)
    else:
        make_video(args.out, args.seed, model_out=args.save_model)


if __name__ == "__main__":
    main()
