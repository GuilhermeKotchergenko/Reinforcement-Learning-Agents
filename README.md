# Blackjack RL — Assignment 2 (CC3042)

Customizar o `Blackjack-v1` do Gymnasium, treinar um agente com Stable-Baselines3 e comparar com o ambiente original.

## Entregáveis

| Entregável | Onde |
|---|---|
| Código-fonte, documentado | [blackjack/](blackjack/) (pacote Python; cada módulo, classe e função tem docstring). Como correr: secções [Setup](#setup) e [Como correr](#como-correr) |
| Documentação do código (HTML) | [deliverables/documentacao-api/index.html](deliverables/documentacao-api/index.html): abrir no browser, a partir de um clone |
| Apresentação (PDF) | [deliverables/apresentacao.pdf](deliverables/apresentacao.pdf) |

## Resumo

Grupo PL3_WG03.

- **Ambientes:** original, penalidade por carta, dealer H17, dobrar a aposta, baralho finito e contagem de cartas. O casino é um caso de estudo, com 1 só seed.
- **Algoritmos:** PPO, A2C e DQN, com 5 seeds cada e 200 mil passos por treino.
- **Resultados:** tabelas e gráficos em [notebooks/resultados.ipynb](notebooks/resultados.ipynb).

**Material de apoio à apresentação** (em [docs/apresentacao/](docs/apresentacao/)): [slides editáveis (pptx)](docs/apresentacao/apresentacao.pptx), [guião e perguntas prováveis](docs/apresentacao/guiao-apresentacao.md), [vídeo do agente a jogar](docs/apresentacao/video-agente.mp4) e [vídeo explicativo da aprendizagem](docs/apresentacao/video-aprendizagem.mp4).

## Setup

```bash
python3.12 -m venv .venv        # só se .venv não existir
.venv/bin/python -m pip install -r requirements.txt
```

Os resultados finais foram corridos com Python 3.12.3, gymnasium 1.4.0, stable-baselines3 2.9.2 e torch 2.15.0 (CPU).

## Como correr

**Notebook de resultados.** Não treina nada: lê os CSVs de `results/` que estão no git e volta a gerar as figuras de `docs/figuras/`. Demora menos de um minuto. No VS Code ou no Jupyter, abrir [notebooks/resultados.ipynb](notebooks/resultados.ipynb) e fazer "Run All", ou então, na raiz do projeto:

```bash
.venv/bin/jupyter execute --inplace notebooks/resultados.ipynb
```

**Experiências finais.** Só é preciso para repetir os treinos (95 treinos e as avaliações; cerca de 5 horas com 6 processos em paralelo). Pode ser interrompido e retomado.

```bash
.venv/bin/python -m blackjack.run_all --jobs 6                       # treinos e referências
.venv/bin/python -m blackjack.run_all --stages challenges --jobs 6   # desafios, com os modelos já treinados
```

Os modelos não estão no git. Num clone novo, o `run_all` treina tudo de novo e substitui os CSVs dos treinos (`eval/`, `curves/` e `policies/`). Os CSVs dos desafios já vêm no clone e ele dá-os por feitos, por isso ficariam os dos modelos antigos. Antes da etapa `challenges`, é preciso apagá-los:

```bash
rm results/eval/original_*_s?_*_p*.csv   # 180 ficheiros: 15 modelos × 3 desafios × 4 intensidades
```

Os desafios da basic strategy (`results/references/s?/eval/original_basic_*_p*.csv`) e as outras referências não dependem dos modelos, por isso podem ficar.

**Ver o agente a jogar.** Dois modos, em [blackjack/watch.py](blackjack/watch.py):

```bash
# vídeo explicativo: treina um PPO (~3 min) e mostra-o a jogar as mesmas 3 mãos em 5 momentos do treino,
# depois a curva de aprendizagem e a política final contra a ótima
.venv/bin/python -m blackjack.watch video --out docs/apresentacao/video-aprendizagem.mp4 --save-model results/models/video_ppo_s0.zip

# ao vivo: abre a janela do Gymnasium (no WSL precisa do WSLg) e escreve cada decisão no terminal
.venv/bin/python -m blackjack.watch human --model results/models/video_ppo_s0.zip --hands 10
```

O vídeo já gerado está em [docs/apresentacao/video-aprendizagem.mp4](docs/apresentacao/video-aprendizagem.mp4). O modo vídeo precisa do `ffmpeg` instalado no sistema.

**Documentação do código.** Volta a gerar o HTML a partir das docstrings, com os templates em português de `docs/pdoc/`:

```bash
.venv/bin/pdoc -d google -t docs/pdoc -o deliverables/documentacao-api blackjack
```

**Testes** (cerca de 10 minutos):

```bash
.venv/bin/python -m pytest
```

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `blackjack/` | código: ambientes (`envs.py` junta-os em `make_env`), treino e avaliação (`train.py`, `evaluate.py`, `tune.py`), experiências finais (`run_all.py`) e leitura dos resultados (`analysis.py`) |
| `deliverables/` | o que se entrega: a apresentação em PDF e a documentação do código em HTML |
| `docs/` | `apresentacao/`: slides editáveis, guião e vídeos; `figuras/`: gráficos gerados pelo notebook; `pdoc/`: templates da documentação HTML |
| `tests/` | testes |
| `notebooks/` | `resultados.ipynb`: tabelas e gráficos finais |
| `results/` | saídas dos treinos. No git estão só os CSVs que o notebook lê; modelos, logs e ficheiros do ajuste (`tune-*`) ficam de fora |

Nota: o SB3 não aceita a observação `Tuple` do Blackjack; `make_env` já aplica `FlattenObservation` (vetor one-hot de 45).
