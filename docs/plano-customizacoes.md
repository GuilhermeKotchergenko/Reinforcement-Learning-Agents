# Plano de desenvolvimento: pipeline e customizações

Onze tarefas, cada uma para um agente. A **Tarefa 0** (pipeline de treino e avaliação) e as **Tarefas A–D** (ambientes) podem rodar em paralelo: os ambientes não dependem do pipeline para serem testados. As **Tarefas E** (desafios), **G** (hiperparâmetros) e **H** (referência ótima) mexem no `train.py` ou no `evaluate.py`, então só começam depois que a Tarefa 0 estiver na `main`. A **Tarefa F** (contar sem ser pego) reaproveita o sapato da Tarefa D e a política ótima com double down da Tarefa H, então só começa depois das duas; a Etapa 4 dela também precisa da Tarefa 0. A **Tarefa J** (terceiro algoritmo) mexe no `train.py` e no `tune.py`, então só começa depois das Tarefas 0 e G.

**Ordem de prioridade:** o enunciado fica coberto com cinco tarefas: **0 → C → G → J → I** (pipeline, uma customização, hiperparâmetros, terceiro algoritmo, apresentação). Essas vêm primeiro, até `docs/apresentacao.pdf` existir. A, B, H, E, D e F entram depois, nessa ordem, conforme sobrar tempo; cada uma acrescenta um ambiente à comparação da Tarefa I.

| Tarefa | Entrega | Tempo estimado | Depende de |
| --- | --- | --- | --- |
| 0. Pipeline | `train.py`, `evaluate.py`, `basic_strategy.py` | ~15h | — |
| A. Penalidade por carta | `blackjack/hit_penalty.py` | ~1h | — |
| B. Dealer H17 | `blackjack/dealer_h17.py` | ~2h | — |
| C. Double down | `blackjack/double_down.py` | ~3–4h | — |
| D. Baralho finito + contagem | `blackjack/card_counting.py` | ~1 dia | — |
| E. Desafios para o modelo treinado | `blackjack/challenges.py` | ~3h | Tarefa 0 |
| F. Contar cartas sem ser pego | `blackjack/casino.py` | ~2 dias | Tarefas D e H (e Tarefa 0 na Etapa 4) |
| G. Ajuste de hiperparâmetros | `blackjack/tune.py`, `docs/hiperparametros.md` | ~meio dia | Tarefa 0 |
| H. Referência ótima por programação dinâmica | `blackjack/optimal_policy.py` | ~2h | Tarefa 0 |
| J. Terceiro algoritmo (A2C) | `"a2c"` em `train.py` e `tune.py`, `docs/escolha-algoritmo.md`, `docs/hiperparametros.md` | ~meio dia (1–2h de código; o resto é máquina rodando) | Tarefas 0 e G |
| I. Experimentos finais, gráficos e apresentação | `blackjack/run_all.py`, `notebooks/resultados.ipynb`, `docs/resultados.md`, `docs/apresentacao.pdf` | ~1 dia (maior parte é máquina rodando) | Tarefas 0 e J + ambientes na `main` |

Para mandar um agente: *"Faça a Tarefa X de `docs/plano-customizacoes.md`. Leia antes a seção Convenções."*

---

## Convenções (valem para todas as tarefas)

**Ambiente de trabalho**
- [ ] Python 3.12.3 na `.venv` (crie-a com `python3.12 -m venv .venv`). Rode tudo com `.venv/bin/python`. Dependências em `requirements.txt` (instale com `.venv/bin/python -m pip install -r requirements.txt`).
- [ ] Cada agente trabalha no próprio branch: `feat/<nome-da-tarefa>` (ex.: `feat/hit-penalty`). Não faça merge na `main`.
- [ ] Testes: `.venv/bin/python -m pytest`. Todos precisam passar antes de entregar.

**Arquivos que cada tarefa pode tocar**
- [ ] O próprio módulo em `blackjack/` e o próprio teste em `tests/test_<nome>.py`.
- [ ] **Um `import` e uma entrada** (uma linha cada) em [blackjack/envs.py](../blackjack/envs.py), registrando o ambiente em `ENVS`. Nada mais nesse arquivo. `ENVS` tem uma entrada por linha para que o conflito de merge entre tarefas seja só "ficar com as duas linhas".
- [ ] Qualquer outro arquivo: não mexa. Se precisar, pare e descreva a mudança no resumo final.

**Interface de cada ambiente customizado**
- [ ] Expor uma função `make_<nome>_env(**kwargs) -> gym.Env` que devolve o ambiente **já com `FlattenObservation`**, igual a `make_env` em [blackjack/envs.py](../blackjack/envs.py).
- [ ] Não importar `blackjack.envs` dentro do módulo (evita import circular). Importe direto de `gymnasium`.
- [ ] **Mesmas regras do original:** o `original` é `gym.make("Blackjack-v1")`, registrado com `sab=True` (natural do jogador ganha +1, a menos que o dealer também tenha natural). Instanciar `BlackjackEnv(...)` direto usa o padrão da classe, `sab=False` (natural contra 21 de várias cartas do dealer vira empate), o que muda o retorno em ~0,35 ponto sem relação com a customização. Subclasses de `BlackjackEnv` usam `sab=True` por padrão, e os testes comparam com `ENVS["original"]`, não com a classe crua.
- [ ] O ambiente precisa passar no `check_env` do SB3. O teste [tests/test_envs.py](../tests/test_envs.py) já faz isso para tudo que está em `ENVS`.
- [ ] **Resultado real da mão:** no passo final de cada episódio, colocar em `info["game_reward"]` o ganho/perda real do jogo (+1, 0, -1; ou ×2 se dobrou; +1,5 em natural se ativado). Isso é o que a avaliação mede. A recompensa de treino pode ser diferente (ex.: Tarefa A), mas o `game_reward` é sempre o dinheiro de verdade. Em ambientes com várias mãos por episódio (Tarefa F), a chave aparece no passo final de **cada mão**. O teste [tests/test_envs.py](../tests/test_envs.py) cobra a chave no fim do episódio em todo ambiente de `ENVS`, menos o `original`.
- [ ] Usar sempre `self.np_random` (ou `env.unwrapped.np_random`) para sortear cartas, para que `reset(seed=...)` torne o episódio reprodutível.
- [ ] **Fim real vs limite de tempo:** quando o jogo acaba de verdade (mão terminada, agente expulso), devolver `terminated=True`. Quando o episódio é cortado por um limite (ex.: `max_hands` na Tarefa F), devolver `truncated=True`. O SB3 trata os dois de forma diferente; se um limite de tempo virar `terminated`, o agente aprende que o jogo acaba ali sem ver quanto tempo falta, e o estado deixa de ser Markov.

**Código**
- [ ] Comentários e docstrings em português; nomes de variáveis e funções em inglês.
- [ ] A lógica do jogo do Gymnasium está em `gymnasium/envs/toy_text/blackjack.py` (funções `draw_card`, `sum_hand`, `usable_ace`, `is_bust`, `score`, `cmp`, `is_natural`). Reaproveite essas funções em vez de reescrever.
- [ ] Hiperparâmetros dos algoritmos ficam nos padrões do SB3 em todas as tarefas, menos nas Tarefas G e J, que é onde o ajuste acontece.

**Velocidade** (medido nesta máquina, 8 CPUs lógicas, ambiente `original`)
- [ ] **A2C:** ~880 passos/s no `original` (medido em 11/12/2026, com 1 ambiente; PPO na mesma medição: ~1000). Atualizar a rede a cada 5 passos custa mais por passo que o PPO.
- [ ] **Uma thread do torch por processo:** `train.py` e `evaluate.py` chamam `torch.set_num_threads(1)` logo no início. A rede é pequena e não ganha nada com mais threads (PPO: ~1000 passos/s com 1 ou com 4).
- [ ] **Treinos em paralelo:** todo script que roda vários treinos (`tune.py`, `run_all.py`) roda um processo por treino, com `--jobs` (padrão: número de CPUs). Oito treinos ao mesmo tempo dão ~6500 passos/s no total, contra ~1000 em série.
- [ ] **Nunca rodar em paralelo sem a linha das threads:** com as 4 threads padrão do torch, oito treinos simultâneos não terminaram 40 mil passos cada em 9 minutos. Com 1 thread, o mesmo trabalho levou 54 segundos.
- [ ] **Avaliar pela tabela de política:** em toda avaliação com `deterministic=True`, fazer um `predict` só para todos os estados e depois jogar consultando a tabela (~14 mil mãos/s, contra ~2 mil chamando `predict` a cada passo). O resultado é idêntico, mão a mão.
- [ ] **Processos paralelos não escrevem no mesmo arquivo:** cada treino só grava arquivos com o próprio `<env>_<algo>_s<seed>` no nome. Arquivos de resumo (`results/tuning.csv`) são escritos só pelo processo principal, depois que os treinos terminam.
- [ ] **Não usar:** GPU (o gargalo é o custo fixo de cada chamada da rede, não o cálculo) nem vários ambientes no DQN (ele passaria a fazer menos atualizações da rede por passo, ou seja, treinaria menos).

**Avaliação (vale para toda comparação entre agentes)**
- [ ] Todos os agentes são avaliados com a **mesma seed de avaliação** (`--eval-seed`, padrão 10000), para que joguem as mesmas mãos enquanto as decisões coincidirem.
- [ ] O erro padrão do retorno médio é ~0,3 ponto percentual com 100 mil mãos e ~0,1 ponto com 1 milhão. Diferenças menores que isso são ruído. As Tarefas B e D precisam de 1 milhão de mãos por modelo.
- [ ] **Comparação entre grupos de seeds:** o erro padrão acima é por mão, dentro de um modelo, e não mede a variação de uma seed para outra, que costuma ser maior. Para comparar ambientes ou algoritmos (ex.: 5 seeds no `original` contra 5 no `double_down`), usar as médias por seed: t de Welch sobre as 5 médias de cada grupo, ou intervalo de confiança de 95% entre seeds. O critério de 2 erros padrão sozinho só vale para um modelo contra uma referência fixa (política ótima, basic strategy).
- [ ] Retorno não basta: toda hipótese sobre **comportamento** ("para mais cedo", "dobra com 11") é verificada na tabela de política (Tarefa 0, item 2), não no retorno.

**Entregável e verificação (vale para toda tarefa e toda etapa)**
- [ ] Cada tarefa, e cada etapa dentro de uma tarefa, termina com um bloco **Entregável** (arquivo que fica no repositório) e um bloco **Verificação** (teste do `pytest` ou comando com resultado esperado em número). Sem os dois, a etapa não está pronta.
- [ ] "Registrar no resumo" não conta como entregável. `results/` é ignorado pelo git, então números e decisões vão para um arquivo em `docs/`.
- [ ] Verificação que depende de sorte (simulação, treino) usa margem: a diferença tem que passar de 2 erros padrão.

**Resumo final de cada agente**
1. [ ] Arquivos criados ou alterados.
2. [ ] Saída do `pytest`.
3. [ ] Qualquer decisão tomada que não estava no plano, com o motivo.

---

## Tarefa 0 — Pipeline de treino e avaliação

**Objetivo:** treinar PPO ou DQN em qualquer ambiente de `ENVS` e medir o resultado real de jogo, para comparar original vs customizado.

**Entregas**
1. [x] `blackjack/train.py`, executável como:
   ```bash
   .venv/bin/python -m blackjack.train --env original --algo ppo --seed 0 --timesteps 200000
   ```
   - [x] `--algo` aceita `ppo` e `dqn`.
   - [x] Envolve o ambiente com `Monitor` do SB3 (log em `results/monitor/<env>_<algo>_s<seed>.monitor.csv`).
   - [x] Log do TensorBoard em `results/tb/`, com `tb_log_name=<env>_<algo>_s<seed>`. Com o nome padrão (`PPO`, `DQN`), dois treinos em paralelo podem escolher o mesmo número de execução e gravar na mesma pasta.
   - [x] Salva o modelo em `results/models/<env>_<algo>_s<seed>.zip`.
   - [x] Seed aplicada ao algoritmo (`seed=`) e ao ambiente.
   - [x] `torch.set_num_threads(1)` no início (ver Convenções, Velocidade).
   - [x] `--n-envs N` (padrão 1), só para PPO: cria `N` ambientes com `make_vec_env` e usa `n_steps = 2048 // N`, para a rodada continuar com 2048 passos. Com `N = 8` o PPO vai de ~1000 para ~1900 passos/s. Fica em 1 em todas as tarefas, menos na Tarefa F (treinos de 5 milhões de passos). Com `--algo dqn` e `N > 1`, terminar com erro.
   - [x] **Curva de aprendizado:** a cada `--eval-freq` passos (padrão 10000), joga `--eval-episodes` mãos (padrão 10000) com `deterministic=True` num ambiente separado, pela tabela de política (mesma função do `evaluate.py`), e grava `timesteps, mean_return` (medido pelo `game_reward`) em `results/curves/<env>_<algo>_s<seed>.csv`. O log do `Monitor` não serve para comparar: ele inclui a recompensa modelada (Tarefa A) e as jogadas aleatórias de exploração do DQN.
2. [x] `blackjack/evaluate.py`, executável como:
   ```bash
   .venv/bin/python -m blackjack.evaluate --env original --algo ppo --seed 0 --episodes 100000
   ```
   - [x] Carrega o modelo salvo e joga `--episodes` mãos com `deterministic=True`, numa seed de avaliação diferente da de treino.
   - [x] **Joga pela tabela de política**, não chamando `predict` a cada passo: monta a tabela (item "Tabela de política" abaixo) como um dicionário `observação achatada (obs.tobytes()) -> ação` e consulta a cada passo. A função que joga as mãos recebe qualquer função `observação -> ação`, para servir também à curva do `train.py`, ao `--policy basic` e ao `--stochastic`.
   - [x] Mede pela **soma** do `info["game_reward"]` de todos os passos do episódio em que a chave aparece (na Tarefa F um episódio tem até 300 mãos, cada uma com seu `game_reward`; nos outros ambientes a soma tem uma parcela só). Se a chave não aparecer em nenhum passo, usa a soma das recompensas do episódio.
   - [x] Grava `results/eval/<env>_<algo>_s<seed>.csv`, com uma linha, sobrescrito a cada execução: `env, algo, seed, episodes, eval_seed, mean_return, std_return, win_rate, draw_rate, loss_rate`. É um arquivo por avaliação, como em `curves/` e `policies/`: avaliar de novo não duplica linha, e as tarefas que acrescentam colunas (E) ou tags (G) não estragam um arquivo que já existe. Quem lê junta tudo com `glob`.
   - [x] Aceita `--policy basic` no lugar de um modelo, para avaliar a basic strategy (item 3). Nesse caso o arquivo é `results/eval/<env>_basic.csv` e a coluna `algo` vale `basic`. Vale em qualquer ambiente com a observação original (3 campos) e ações 0/1 (`original`, `hit_penalty`, `dealer_h17`); nos outros (ex.: `double_down`) termina com erro.
   - [x] `--eval-seed` (padrão 10000), igual para todos os agentes (ver Convenções).
   - [x] `--stochastic`: joga amostrando da política em vez de `deterministic=True`. Necessário na Tarefa F, onde a política ótima pode ser aleatória de propósito. Aqui a tabela não serve: chama `predict(deterministic=False)` a cada passo.
   - [x] **Tabela de política:** grava em `results/policies/<env>_<algo>_s<seed>.csv` a ação escolhida em **cada estado possível**. Enumerar o produto dos campos `Discrete` do espaço de observação original (antes do `FlattenObservation`), achatar e chamar `predict` uma vez só. Colunas: uma por campo da observação + `action`. É a base dos mapas soma × carta do dealer.
3. [x] `blackjack/basic_strategy.py`: função `basic_strategy_action(player_sum, dealer_card, usable_ace) -> int` com a tabela de parar/pedir carta da basic strategy para baralho infinito e dealer que para em 17. Serve de referência no ambiente original (só ações 0 e 1).
4. [x] `tests/test_pipeline.py`:
   - [x] Treino de 1000 passos com PPO e com DQN no `original` roda sem erro e gera o `.zip`.
   - [x] A avaliação da basic strategy em 50000 mãos dá `mean_return` entre -0,10 e 0,00 (valor conhecido: cerca de -0,05).
   - [x] O treino de 1000 passos com `--eval-freq 500 --eval-episodes 200` gera o CSV da curva com 2 linhas no DQN e 4 no PPO. O PPO coleta 2048 passos por rodada mesmo pedindo 1000 (medido no SB3 2.9.2), então avalia em 500, 1000, 1500 e 2000.
   - [x] Avaliar o mesmo modelo duas vezes deixa um arquivo só em `results/eval/`, com uma linha.
   - [x] A tabela de política do `original` tem 704 linhas (32 × 11 × 2) e só ações 0 e 1.
   - [x] Em 2000 mãos com a mesma seed, jogar pela tabela de política e jogar chamando `predict(deterministic=True)` a cada passo dão a mesma lista de resultados.
   - [x] PPO com `--n-envs 4` treina 1000 passos e o modelo salvo tem `n_steps == 512`; DQN com `--n-envs 4` termina com erro.
   - [x] Use `tmp_path` do pytest para não sujar `results/`.

**Fora do escopo:** gráficos, notebooks, rodar todas as seeds, ajuste de hiperparâmetros (Tarefa G), política ótima por programação dinâmica (Tarefa H).

**Pronto quando:** os dois comandos acima funcionam no `original` e o `pytest` passa.

---

## Tarefa A — Penalidade por pedir carta

**Hipótese:** com uma penalidade de -0,1 por carta pedida, o agente para mais cedo (fica mais conservador) e o retorno real de jogo piora um pouco em relação ao original.

**Enquadramento teórico:** a penalidade muda o objetivo, logo muda a política ótima. É o aviso da teórica, "a recompensa diz o quê, não como": equivale a recompensar a captura de peças no xadrez. Na apresentação, descrever como mudança de objetivo, não como ajuda ao aprendizado. Verificar "para mais cedo" na tabela de política.

**Entregas**
1. [x] `blackjack/hit_penalty.py` com:
   - [x] Um `gym.Wrapper` que soma `penalty` (padrão `-0.1`) à recompensa sempre que a ação for 1 (pedir carta).
   - [x] Guarda o resultado real em `info["game_reward"]` no passo final (a recompensa original, sem a penalidade).
   - [x] `make_hit_penalty_env(penalty=-0.1, **kwargs)`.
2. [x] Registro: `"hit_penalty": make_hit_penalty_env` em `ENVS`.
3. [x] `tests/test_hit_penalty.py`:
   - [x] Pedir carta sem estourar dá recompensa -0,1.
   - [x] No passo final, `game_reward` está em {-1, 0, 1}. Se a última ação foi pedir carta (estourou), `reward = game_reward - 0,1`; se foi parar, `reward = game_reward`.
   - [x] `penalty=0` se comporta igual ao original com a mesma seed.

**Pronto quando:** o `pytest` passa e o ambiente aparece em `ENVS`.

---

## Tarefa B — Dealer pede carta com 17 "soft" (H17)

**Hipótese:** quando o dealer também pede carta com 17 "soft" (17 contando um ás como 11), o retorno médio do agente cai cerca de 0,2 ponto percentual e a política **não muda**.

**Valores de conferência (programação dinâmica, baralho infinito):** o retorno ótimo vai de -0,0431 para -0,0453 (queda de 0,22 ponto), e a política ótima de parar/pedir é idêntica nos 280 estados alcançáveis. Se a tabela de política do agente mudar perto de 17, é ruído de treino, não efeito da regra.

**Atenção:** com 100 mil mãos de avaliação o erro padrão é ~0,3 ponto, maior que o efeito. Avaliar com 1 milhão de mãos por modelo (ver Convenções).

**Entregas**
1. [x] `blackjack/dealer_h17.py` com:
   - [x] Uma subclasse de `BlackjackEnv` que sobrescreve `step`. Ao parar (ação 0), o dealer pede carta enquanto `sum_hand(dealer) < 17` **ou** (`sum_hand(dealer) == 17` **e** `usable_ace(dealer)`). O resto do `step` fica igual ao original.
   - [x] `info["game_reward"]` no passo final (igual à recompensa, já que não há modelagem de recompensa).
   - [x] `make_dealer_h17_env(**kwargs)`, com `FlattenObservation`. Não precisa registrar no `gym.register`; instancie a classe direto.
2. [x] Registro: `"dealer_h17": make_dealer_h17_env` em `ENVS`.
3. [x] `tests/test_dealer_h17.py`:
   - [x] Montando a mão do dealer à mão (ex.: `[1, 6]`, 17 soft), ao parar o dealer pede mais carta.
   - [x] Com `[10, 7]` (17 "hard"), o dealer para.
   - [x] Com a mesma seed, uma mão em que o dealer nunca chega a 17 soft dá o mesmo resultado do original.

**Pronto quando:** o `pytest` passa e o ambiente aparece em `ENVS`.

---

## Tarefa C — Ação "double down"

**Hipótese:** com a opção de dobrar a aposta, o agente aprende a dobrar com 10 ou 11 contra cartas fracas do dealer (como a basic strategy) e o retorno médio melhora em relação ao original.

**Regras**
- [x] Ações: `0` = parar, `1` = pedir carta, `2` = dobrar.
- [x] Dobrar só é permitido na primeira decisão da mão (com 2 cartas). Recebe exatamente 1 carta, o dealer joga, e a recompensa é multiplicada por 2 (estourar ao dobrar = -2).
- [x] Dobrar depois da primeira decisão é tratado como pedir carta (ação 1). O SB3 sem `sb3-contrib` não tem máscara de ações, então a ação inválida não pode quebrar o episódio.
- [x] A observação ganha um campo `can_double` (`Discrete(2)`), para o agente saber se dobrar vale naquele momento. Fica: `(soma do jogador, carta do dealer, ás usável, can_double)`.

**Entregas**
1. [x] `blackjack/double_down.py` com:
   - [x] Uma subclasse de `BlackjackEnv` com `action_space = Discrete(3)` e o `observation_space` ampliado.
   - [x] `info["game_reward"]` no passo final (igual à recompensa, já que o ×2 é dinheiro de verdade).
   - [x] `make_double_down_env(**kwargs)`, com `FlattenObservation` (vetor de 47 posições).
2. [x] Registro: `"double_down": make_double_down_env` em `ENVS`.
3. [x] `tests/test_double_down.py`:
   - [x] Dobrar na primeira decisão termina o episódio com recompensa em {-2, 0, 2}.
   - [x] `can_double` é 1 no `reset` e 0 depois de pedir carta.
   - [x] Ação 2 depois de pedir carta se comporta como ação 1.
   - [x] Episódios só com ações 0 e 1 dão o mesmo resultado do original com a mesma seed.

**Aviso para a Tarefa 0:** a basic strategy da Tarefa 0 não usa dobrar. Para comparar com este ambiente, a referência justa é a política ótima com double down, que sai da Tarefa H (`--policy optimal`).

**Pronto quando:** o `pytest` passa e o ambiente aparece em `ENVS`.

---

## Tarefa D — Baralho finito com contagem de cartas

**Hipótese (revisada):** num baralho finito, o agente que vê a contagem de cartas obtém retorno médio maior que o mesmo agente sem a contagem.

**Por que revisada:** a ideia inicial era "superar a basic strategy". Sem poder variar a aposta, contar cartas só ajuda nas decisões de parar ou pedir carta, e o ganho esperado é pequeno (ver Avaliação). A comparação justa é baralho finito **com** contagem vs baralho finito **sem** contagem. Variar a aposta conforme a contagem fica como extensão opcional, fora desta tarefa.

**Enquadramento teórico:** sem a contagem (`finite_deck`), o agente não vê tudo o que importa para o futuro: é um POMDP. A contagem é um resumo do histórico que aproxima o estado de Markov (`card_counting`). A comparação mede quanto vale esse resumo.

**Avaliação:** avaliar com 1 milhão de mãos por modelo; juntando 5 seeds o erro padrão de cada grupo cai para ~0,04 ponto, e o da diferença entre os dois grupos fica em ~0,06 ponto.

**Por que 2 baralhos:** estimativa do ganho máximo da contagem nas decisões de parar/pedir (política ótima para a composição média do sapato em cada true count): ~0,05 ponto com 6 baralhos e penetração de 75%, ~0,19 ponto com 2 baralhos e 85%. O primeiro fica abaixo de 1 erro padrão da diferença, então nem um agente perfeito sairia do ruído; o segundo dá ~3 erros padrão. O ganho se concentra nos true counts extremos (-5 e +5).

**Regras**
- [x] Sapato de `n_decks` baralhos (padrão 2), embaralhado com `self.np_random`. As cartas saem do sapato sem reposição.
- [x] Reembaralha no `reset` quando restar menos de 15% das cartas (parâmetro `penetration`, padrão 0,85). Também rebaralha antes de distribuir se faltarem cartas para garantir uma mão completa. Com dois baralhos, a reserva é de 22 cartas, pelo que o corte pode ocorrer antes de atingir os 85%. O sapato **persiste entre episódios**; só é recriado ao reembaralhar.
- [x] Contagem Hi-Lo: cartas 2–6 valem +1, 7–9 valem 0, 10 e ás valem -1. A contagem considera todas as cartas já vistas: as do jogador e a carta aberta do dealer durante a mão, e a mão inteira do dealer quando ela termina.
- [x] "True count" = contagem corrida ÷ baralhos restantes, arredondada e limitada a [-5, 5]. Na observação vira `Discrete(11)` (valor + 5). O CSV de política guarda esse índice (0 a 10) em `true_count_index`. Para obter a contagem de jogo, subtrair 5. Nos CSVs anteriores, a coluna `true_count` também guardava o índice. No arredondamento, .5 afasta-se do zero (2,5 → 3, -2,5 → -3), não o `round()` do Python, que arredonda .5 para o par (2,5 → 2). `reset(seed=...)` recria o sapato a partir do gerador novo: sem isso, a mesma seed não daria as mesmas mãos num ambiente já usado (ex.: a avaliação periódica do `train.py`, que reaproveita o ambiente).

**Entregas**
1. [x] `blackjack/card_counting.py` com:
   - [x] Uma subclasse de `BlackjackEnv` que sobrescreve `reset` e `step` para tirar cartas do sapato em vez de `draw_card`.
   - [x] Parâmetro `show_count: bool`. Com `True`, a observação é `(soma, carta do dealer, ás usável, true_count)`. Com `False`, a observação é a original, e o resto do jogo é idêntico (é o grupo de controle).
   - [x] `info["game_reward"]` no passo final e `info["true_count"]` em todo passo (mesmo com `show_count=False`, para análise).
   - [x] `make_card_counting_env(show_count=True, n_decks=2, penetration=0.85, **kwargs)`, com `FlattenObservation`.
   - [x] O sapato e a contagem Hi-Lo ficam numa classe separada e reutilizável (ex.: `Shoe`, com `draw()`, `running_count`, `true_count` e `needs_shuffle`), porque a Tarefa F usa a mesma lógica.
2. [x] Registro de **dois** ambientes em `ENVS`: `"finite_deck": lambda **kw: make_card_counting_env(show_count=False, **kw)` e `"card_counting": make_card_counting_env`.
3. [x] `tests/test_card_counting.py`:
   - [x] Um sapato de 1 baralho tem 52 cartas, com 4 de cada valor de 1 a 9 e 16 de valor 10.
   - [x] Depois de várias mãos sem reembaralhar, o número de cartas restantes cai certinho.
   - [x] A contagem corrida bate com o Hi-Lo calculado à mão sobre as cartas vistas.
   - [x] Reembaralha quando passa da penetração, e a contagem volta a 0.
   - [x] Mesma seed → mesma sequência de mãos.

**Pronto quando:** o `pytest` passa e os dois ambientes aparecem em `ENVS`.

---

## Tarefa E — Desafios para o modelo treinado

**Ideia:** as Tarefas A–D mudam o ambiente **antes** do treino. Aqui o agente é treinado normalmente e depois enfrenta um jogo alterado **sem retreinar**. A pergunta é: quanto ele perde quando o jogo muda sem aviso, e PPO ou DQN aguenta melhor?

Cada desafio tem uma intensidade `p` entre 0 e 1. Com `p = 0` o jogo é idêntico ao original.

| Desafio | O que acontece | Hipótese |
| --- | --- | --- |
| **Dealer trapaceiro** | Com probabilidade `p`, cada carta que o dealer tira é escolhida entre duas: fica com a melhor para ele (a que chega mais perto de 21 sem estourar) | O retorno cai de forma proporcional a `p`; o agente continua jogando como se o dealer fosse honesto |
| **Baralho viciado** | Os 10 (10, J, Q, K) ficam `p` × 50% menos prováveis | O retorno cai: menos 10 favorecem o dealer, e a política aprendida pede carta de menos |
| **Empate é derrota** | Com probabilidade `p`, um empate vira derrota (-1) | O retorno cai cerca de `p` × taxa de empate (~9%); a política não muda porque o agente não sabe da regra |

**Entregas**
1. [x] `blackjack/challenges.py` com:
   - [x] Um wrapper ou subclasse por desafio, cada um com parâmetro `p`.
   - [x] Os desafios que mudam como as cartas saem (trapaceiro, baralho viciado) sobrescrevem o sorteio usando `self.np_random`.
   - [x] **Com `p = 0`, chamar o sorteio original, sem consumir nenhum número aleatório a mais.** Sortear com pesos (`choice(deck, p=...)`) ou sortear "trapaceia ou não" gasta o gerador de outro jeito: com a mesma seed, `choice(deck)` e `choice(deck, p=uniforme)` dão cartas diferentes, e o teste de `p = 0` falha sem haver bug de lógica.
   - [x] `info["game_reward"]` no passo final, com o resultado já alterado pelo desafio.
   - [x] Um dicionário `CHALLENGES = {"cheating_dealer": ..., "stacked_deck": ..., "push_loses": ...}`, cada valor uma função `make(p, **kwargs) -> gym.Env` já com `FlattenObservation`. **Não** registrar em `ENVS`: desafios não são ambientes de treino.
2. [x] Em `blackjack/evaluate.py` (da Tarefa 0): opções `--challenge <nome>` e `--p <valor>`. O modelo treinado no ambiente `--env` é avaliado no ambiente do desafio. O arquivo de saída ganha o sufixo `_<challenge>_p<p>` (ex.: `results/eval/original_ppo_s0_cheating_dealer_p0.25.csv`) e as colunas `challenge` e `p`.
3. [x] `tests/test_challenges.py`:
   - [x] Com `p = 0`, cada desafio dá o mesmo resultado do original com a mesma seed.
   - [x] Dealer trapaceiro com `p = 1`: em 20 mil mãos, a taxa de estouro do dealer é menor que no original.
   - [x] Empate é derrota com `p = 1`: nenhum `game_reward` é 0.

**Experimento sugerido:** avaliar os modelos treinados no `original` com `p ∈ {0; 0,1; 0,25; 0,5}` em cada desafio, para PPO, DQN e basic strategy. O gráfico de retorno × `p` mostra qual agente é mais robusto.

**Fora do escopo:** treinar no ambiente com desafio (dá para fazer depois, registrando o desafio em `ENVS`).

**Pronto quando:** o `pytest` passa e `evaluate.py --challenge cheating_dealer --p 0.25` roda num modelo do `original`.

---

## Tarefa F — Contar cartas sem ser pego

**Ideia:** o agente escolhe quanto apostar antes de cada mão e pode ganhar dinheiro apostando alto quando a contagem está favorável. Só que a casa vigia: se as apostas acompanharem a contagem de forma óbvia, o agente é expulso e perde todas as mãos que ainda jogaria. Ele precisa aprender a explorar a contagem **e** a disfarçar.

**Hipótese:** o agente aprende a variar a aposta com a contagem, mas menos do que um contador "ingênuo", e às vezes aposta alto com contagem ruim para disfarçar. Ele termina a sessão com lucro maior que (a) não apostar nunca (lucro 0), (b) apostar sempre o mínimo e (c) seguir uma regra fixa de contador que é expulsa cedo.

### Regras do jogo (definidas em 03/12/2026)

Este ambiente **não** usa as regras puras do `Blackjack-v1`. Usa três mudanças a favor do jogador:

- [x] **Natural paga 3:2:** mão inicial de ás + 10 que ganha paga 1,5 × a aposta (a mesma regra de `natural=True` do Gymnasium).
- [x] **Double down:** a mesma regra da Tarefa C. Só na primeira decisão da mão; recebe exatamente 1 carta, o dealer joga, e o resultado vale ×2.
- [x] **Sapato de 2 baralhos, penetração de 85%:** os padrões do `Shoe` da Tarefa D.

**Por quê:** com as regras puras, contar não dá lucro. Simulação de 48 milhões de mãos por configuração, com basic strategy: com 6 baralhos nenhum true count tem retorno positivo, com ou sem natural 3:2; com 2 baralhos e natural 3:2 só o true count +5 tem, e são +0,5% por mão. Nesse jogo o contador ingênuo perde mais que quem aposta sempre 1, e a melhor política é não apostar. Com double down e natural 3:2 a vantagem da casa cai de ~4,7% para ~1%, e a contagem alta passa a dar lucro.

**Retorno por mão em cada true count** (32 milhões de mãos, política ótima de parar/pedir/dobrar do baralho infinito, regras acima; erro padrão ≤ 0,10 ponto):

| True count | -5 | -4 | -3 | -2 | -1 | 0 | +1 | +2 | +3 | +4 | +5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| % das mãos | 13,5 | 4,1 | 6,0 | 8,5 | 11,4 | 16,2 | 10,7 | 7,7 | 5,6 | 3,8 | 12,6 |
| Retorno (%) | -4,99 | -2,50 | -2,00 | -1,65 | -1,31 | -0,82 | -0,52 | +0,08 | +0,52 | +0,84 | +2,16 |

**Lucro por sessão de 300 mãos** (4000 sessões simuladas, sem vigilância, salvo indicação):

| Política | Lucro médio | Erro padrão |
| --- | --- | --- |
| Não apostar nunca | 0 | 0 |
| `flat_bettor` (sempre 1) | -3,0 | 0,3 |
| `naive_counter` | +2,8 | 0,9 |
| `naive_counter` com a vigilância inicial | +0,2 (expulso em 100% das sessões, em média na mão 32) | 0,3 |
| Teto: apostar 8 só nos true counts de retorno positivo (calculado da tabela acima) | +8,1 | 1,3 |

O teto é pequeno perto do ruído: +8 unidades por sessão contra um desvio de ~80. Por isso as avaliações desta tarefa usam 4000 sessões, não 1000.

### Etapa 1 — Reproduzir a tabela (fazer antes de tudo)

A tabela acima saiu de um script de auditoria, não do código do repositório. Esta etapa confirma que o `Shoe` e as regras implementadas dão o mesmo jogo.

1. [x] Usando o `Shoe` da Tarefa D e a política de `solve(allow_double=True, natural=True)` da Tarefa H, simular 4 milhões de mãos e medir o retorno médio **por true count** (de -5 a +5).
2. [x] **Se o true count +5 não der retorno positivo, ou algum true count ficar a mais de 4 erros padrão da tabela acima, parar aqui e reportar:** há uma diferença nas regras ou um bug no sapato.

**Entregável**
- [x] `blackjack/casino_study.py` com o comando `edge`: `.venv/bin/python -m blackjack.casino_study edge --hands 4000000`. Grava `results/casino/edge_by_count.csv` com `true_count, hands, mean_return, std_error`.
- [x] `docs/casino.md`, seção "Etapa 1": a tabela retorno × true count medida, ao lado da tabela deste plano, e a decisão (seguir ou parar).

**Verificação**
- [x] `tests/test_casino_study.py`: `edge` com 20 mil mãos gera o CSV com 11 linhas (true count de -5 a +5).
- [x] Critério para seguir: na tabela de `docs/casino.md`, o true count +5 tem `mean_return - 2 × std_error > 0`, e nenhum true count difere da tabela deste plano em mais de 4 × `std_error` (com 4 milhões de mãos, isso dá de 0,3 a 1,1 ponto, conforme a frequência do true count).

### Etapa 2 — Ambiente

**Sessão:** um episódio é uma sessão no cassino: várias mãos seguidas no mesmo sapato (que reembaralha normalmente). A sessão acaba quando o agente é expulso (`terminated=True`) ou depois de `max_hands` mãos, padrão 300 (`truncated=True`; ver Convenções).

**Duas fases por mão, com um único `Discrete(6)`** (o SB3 exige um só espaço de ações):
- [x] **Fase de aposta:** a ação escolhe a aposta em `bets = [0, 1, 2, 4, 6, 8]`. Aposta 0 = ficar de fora desta mão (o sapato anda mesmo assim, como se outro jogador jogasse).
- [x] **Fase de jogo:** `ação % 3`: 0 = parar, 1 = pedir carta, 2 = dobrar. São duas ações para cada jogada, então um agente novo não começa favorecendo nenhuma.
- [x] Dobrar depois da primeira decisão da mão é tratado como pedir carta, igual à Tarefa C.

**Recompensa:** `aposta × resultado da mão` no passo final de cada mão; 0 nos demais passos. O resultado da mão fica em {-2, -1, 0, +1, +1,5, +2}. Ser expulso encerra a sessão; o custo é perder as mãos restantes. Parâmetro `caught_penalty` (padrão 0) para testar uma punição extra.

**Vigilância da casa** (valores iniciais, confirmar na Etapa 3):
- [x] A casa guarda as últimas `window` mãos (padrão 30) com a aposta e o true count de cada uma. **Mãos com aposta 0 entram na janela**, com aposta 0: se ficassem de fora, apostar 0 na contagem ruim e 8 na boa daria uma janela de apostas todas iguais, correlação 0, e o agente nunca seria pego.
- [x] A partir de 10 mãos jogadas, calcula a correlação entre aposta e true count nessa janela. Se as apostas forem todas iguais, a correlação é 0.
- [x] A cada mão, a chance de expulsão é `min(1, rate × max(0, corr − threshold))`, com `threshold = 0,3` e `rate = 0,2`. Exemplo: correlação 0,8 → 10% de chance por mão.

**Observação:** `(soma do jogador, carta do dealer, ás usável, can_double, true_count, fase, suspeita)`.
- [x] Na fase de aposta, soma, carta do dealer e `can_double` valem 0.
- [x] `can_double` (`Discrete(2)`) vale 1 só na primeira decisão da mão.
- [x] `suspeita` é a correlação atual dividida em 5 faixas (`Discrete(5)`).
- [x] Parâmetro `show_suspicion` (padrão `True`). Com `False`, o agente não vê a suspeita e tem que inferir o risco sozinho (variante mais difícil).

**`info`:** `game_reward` (aposta × resultado) no fim de cada mão, `true_count`, `suspicion`, `bet` e `caught` (bool) em todo passo.

**Entregas**
1. [x] `blackjack/casino.py` com a subclasse e `make_casino_env(show_suspicion=True, **kwargs)`, com `FlattenObservation`.
2. [x] Registro de **dois** ambientes em `ENVS`: `"casino"` e `"casino_hidden"` (`show_suspicion=False`).
3. [x] Políticas de referência em `blackjack/casino.py`, para comparar na avaliação. As duas jogam a política de `solve(allow_double=True, natural=True)` da Tarefa H:
   - [x] `flat_bettor`: aposta sempre 1.
   - [x] `naive_counter`: aposta 1 com true count ≤ 2, 2 com +3, 4 com +4 e 8 com +5. É a regra simulada na tabela de lucro acima.
4. [x] `tests/test_casino.py`:
   - [x] A fase alterna certo: aposta → jogo → … → aposta.
   - [x] Aposta 0 não muda a recompensa, mas o sapato anda.
   - [x] Dobrar na primeira decisão encerra a mão com `game_reward` em aposta × {-2, 0, +2}.
   - [x] Uma mão montada à mão com ás + 10 que ganha dá `game_reward` = aposta × 1,5.
   - [x] `flat_bettor` nunca é expulso (correlação 0).
   - [x] `naive_counter` em 50 sessões é expulso em pelo menos metade delas.
   - [x] Com `rate = 0`, ninguém é expulso.
   - [x] Chegar a `max_hands` devolve `truncated=True` e `terminated=False`; ser expulso devolve `terminated=True`.

**Verificação:** o `pytest` passa e `"casino"` e `"casino_hidden"` aparecem em `ENVS` (o `check_env` e o teste de `game_reward` de `tests/test_envs.py` cobrem os dois).

### Etapa 3 — Confirmar a vigilância

Rodar `flat_bettor` e `naive_counter` em 4000 sessões cada. A vigilância está boa quando:
- [x] `naive_counter` sem vigilância (`rate = 0`) lucra mais que `flat_bettor`;
- [x] `naive_counter` com vigilância é expulso, em média, antes da metade da sessão;
- [x] `flat_bettor` nunca é expulso.

Na simulação da auditoria, os valores iniciais (`threshold = 0,3`, `rate = 0,2`) já cumprem os três (ver tabela de lucro acima). Só ajustar se o ambiente implementado der outro resultado.

**Entregável**
- [x] Comando `calibrate` em `blackjack/casino_study.py`: `.venv/bin/python -m blackjack.casino_study calibrate --sessions 4000`. Grava `results/casino/calibration.csv` com `policy, rate, threshold, mean_profit, std_error, caught_rate, mean_hands_played`.
- [x] Os valores finais de `threshold` e `rate` viram os padrões de `make_casino_env`.
- [x] `docs/casino.md`, seção "Etapa 3": a tabela de calibração e os valores escolhidos.

**Verificação** (números na tabela de `docs/casino.md`, com os padrões finais)
- [x] `naive_counter` com `rate = 0`: `mean_profit` maior que o do `flat_bettor` por mais de 2 erros padrão.
- [x] `naive_counter` com vigilância: `mean_hands_played` < 150 (metade de `max_hands`).
- [x] `flat_bettor`: `caught_rate` = 0.

### Etapa 4 — Verificar que dá para aprender (precisa da Tarefa 0)

A Etapa 1 mostra que contar dá lucro; não mostra que o agente consegue aprender isso. A vantagem é de ~2% da aposta no true count +5, contra um desvio de ~1,1 × a aposta por mão, então o sinal é fraco.

1. [x] Treinar PPO **sem vigilância** (`rate = 0`) com 1 seed, `gamma = 0.9`, `--n-envs 8` e 5 milhões de passos (com 8 ambientes o PPO roda ~2× mais rápido; ver Tarefa 0). Sem vigilância a aposta só afeta a mão atual, que acaba em poucos passos; um desconto alto só soma ao retorno o ruído das mãos seguintes.
2. [x] Avaliar em 4000 sessões contra "não apostar nunca" (lucro 0), `flat_bettor` e `naive_counter`.
3. [x] **Se o agente não tiver lucro positivo, parar aqui e reportar.** Superar o `flat_bettor` não basta: quem aposta 0 em todas as mãos termina em 0 e supera o `flat_bettor` (-3,0) sem ter aprendido a contar. Sem aprender a apostar com a contagem, não há o que disfarçar, e o experimento com vigilância não mostra nada.

**Entregável**
- [x] O comando exato de treino e o conteúdo do arquivo correspondente em `results/eval/`, copiados para `docs/casino.md`, seção "Etapa 4", junto com o lucro médio por sessão (± erro padrão) do PPO, do `flat_bettor` e do `naive_counter`, e a decisão (seguir ou parar).

**Verificação**
- [x] Critério para seguir: lucro médio por sessão do PPO **maior que 0** por mais de 2 erros padrão.
- [x] A tabela de política (`results/policies/`) mostra aposta média crescente com o true count na fase de aposta; colar esse resumo (aposta média por true count) em `docs/casino.md`.

**Avaliação do agente final:** rodar o `evaluate.py` com e sem `--stochastic`. Apostar alto "às vezes" com contagem ruim é um comportamento aleatório de propósito, e `deterministic=True` o apaga. Só o PPO consegue aprender esse tipo de política; a do DQN é sempre gulosa. Registrar os dois resultados.

**Fora do escopo:** split, seguro (insurance), rendição, treino completo com várias seeds (fica para o pipeline da Tarefa 0).

**Resultado (11/12/2026):** a Etapa 4 mandou parar, porque o PPO aprendeu a nunca apostar (lucro 0); ver [casino.md](casino.md).

**Pronto quando:** o `pytest` passa e `docs/casino.md` tem as seções das Etapas 1, 3 e 4 preenchidas, cada uma com a tabela e a decisão. Se uma etapa mandar parar, a tarefa termina ali, com `docs/casino.md` preenchido até aquela etapa.

**Atenção para o treino com vigilância:** as sessões têm centenas de passos e o custo de ser expulso aparece muito depois da aposta que causou a suspeita. Aqui, ao contrário da Etapa 4, vale treinar com `gamma` alto (0,995 ou mais) e mais passos que nos outros ambientes.

---

## Tarefa G — Ajuste de hiperparâmetros

**Por que existe:** o enunciado exige experimentar hiperparâmetros e documentar as mudanças e os motivos. Os padrões do SB3 foram pensados para problemas maiores; no DQN, `target_update_interval=10000` dá só 20 atualizações da rede-alvo em 200 mil passos.

**Método:** variar **um hiperparâmetro de cada vez** em torno do padrão (não a grade completa), no ambiente `original`, com 3 seeds e 200 mil passos por execução. Comparar pelo `mean_return` final e pela curva de aprendizado.

| Algoritmo | Hiperparâmetro | Valores (padrão em negrito) | O que controla |
| --- | --- | --- | --- |
| Ambos | `gamma` | **0,99**; 1,0 | Desconto. O Blackjack é episódico e sempre termina, então 1,0 é válido |
| Ambos | `learning_rate` | PPO: **3e-4**, 1e-3 · DQN: **1e-4**, 1e-3 | Tamanho do passo |
| PPO | `ent_coef` | **0**; 0,01 | Exploração: quanto a política é empurrada a continuar aleatória |
| DQN | `exploration_fraction` | **0,1**; 0,5 | Exploração: por quanto tempo o ε cai |
| DQN | `exploration_final_eps` | **0,05**; 0,01 | Exploração: ε final |
| DQN | `target_update_interval` | **10000**; 500 | Frequência de atualização da rede-alvo |
| DQN | `buffer_size` | **1000000**; 50000 | Tamanho da memória de replay |

**Entregas**
1. [x] Em `blackjack/train.py`: opção `--hp chave=valor` (repetível), repassada ao construtor do algoritmo. Em `blackjack/train.py` e `blackjack/evaluate.py`: `--tag <nome>`, acrescentada ao nome de todos os arquivos de saída (`<env>_<algo>_s<seed>_<tag>`: modelo, curva, política e avaliação) para não sobrescrever a execução padrão; o arquivo de avaliação ganha a coluna `tag`.
2. [x] `blackjack/tune.py`: roda a lista acima (treino + avaliação), um processo por treino, `--jobs` de cada vez (padrão: número de CPUs; ver Convenções, Velocidade). Quando todos terminam, o processo principal lê os arquivos de `results/eval/` e grava `results/tuning.csv` com `algo, hp, value, seed, mean_return`.
3. [x] `docs/hiperparametros.md`: tabela com média ± desvio por valor, o valor escolhido e **o motivo** em uma frase cada. Conferir os padrões na versão instalada do SB3 antes de escrever a tabela.
4. [x] Checagem de exploração, em `docs/hiperparametros.md`, seção "Exploração": para o melhor DQN e o melhor PPO, a porcentagem de estados alcançáveis em que a ação coincide com `basic_strategy_action`, separada em "com ás usável" e "sem ás usável". Concordância bem menor nos estados com ás usável (mais raros) indica exploração insuficiente.
5. [x] `tests/test_tune.py`: `--hp gamma=1.0 --tag g1` treina 1000 passos e gera um `.zip` com a tag no nome.

**Confirmação no ambiente customizado:** o enunciado pede o ajuste do agente no ambiente customizado. Depois de escolher os valores no `original`, rodar a configuração padrão e a escolhida, com 3 seeds, no ambiente customizado principal (`double_down`, ou o primeiro que estiver na `main`). Se a escolhida não for melhor lá, registrar e manter a padrão nesse ambiente. Entra em `results/tuning.csv` (coluna `env`) e numa seção "Ambiente customizado" de `docs/hiperparametros.md`.

**O que foi feito (10/12/2026):** a escolhida no `original` foi a padrão em tudo, então não havia escolhida para confirmar. No `double_down`, a padrão foi comparada com uma alternativa explícita por algoritmo (`tune.py confirm --ppo-alt ent_coef=0.01 --dqn-alt target_update_interval=500`), com 3 seeds. O `ent_coef=0,01` foi melhor no PPO (+0,31 p.p., p = 0,0003); o DQN ficou com a padrão. Detalhes em `docs/hiperparametros.md`.

**Fora do escopo:** Optuna ou busca automática; repetir a busca inteira em cada ambiente customizado.

**Verificação**
- [x] O `pytest` passa.
- [x] `results/tuning.csv` tem 3 seeds para cada configuração: a padrão mais uma por valor alternativo da tabela acima (PPO: 4 configurações × 3 = 12 linhas; DQN: 7 configurações × 3 = 21 linhas).
- [x] `docs/hiperparametros.md` tem, para cada hiperparâmetro: média ± desvio por valor, valor escolhido, motivo; a seção "Exploração" com as quatro porcentagens; e a seção "Ambiente customizado" com padrão contra alternativa explícita, já que a escolhida foi a padrão (2 algoritmos × 2 configurações × 3 seeds = 12 linhas a mais no CSV).

**Pronto quando:** as três verificações acima valem.

---

## Tarefa H — Referência ótima por programação dinâmica

**Por que existe:** com baralho infinito, as probabilidades de cada carta são conhecidas, então a política ótima sai exata por programação dinâmica, sem treino. Isso dá a referência "melhor possível" para cada ambiente customizado e resolve a pendência da Tarefa C (basic strategy com double down) sem digitar tabela à mão.

**Entregas**
1. [x] `blackjack/optimal_policy.py` com:
   - [x] `solve(hit_penalty=0.0, dealer_hits_soft_17=False, allow_double=False, natural=False, gamma=1.0)`, que devolve a ação ótima por estado e o valor esperado do jogo. Calcula primeiro a distribuição do total final do dealer para cada carta aberta, depois resolve os estados do jogador do maior total para o menor.
   - [x] `OPTIMAL = {"original": ..., "hit_penalty": ..., "dealer_h17": ..., "double_down": ...}`: os argumentos de `solve` para cada ambiente.
2. [x] Em `blackjack/evaluate.py`: `--policy optimal`, que usa `OPTIMAL[env]`. A avaliação continua medindo pelo `game_reward`.
3. [x] `tests/test_optimal_policy.py`:
   - [x] No `original`, a política coincide com `basic_strategy_action` em todos os estados alcançáveis.
   - [x] O valor esperado do `original` fica entre -0,10 e 0,00, e a simulação de 200 mil mãos bate com ele (diferença < 0,01).
   - [x] Com `allow_double=True`, o valor esperado é maior que o do `original` e a ação em (11, dealer 6, sem ás) é dobrar.
   - [x] Com `hit_penalty=-0.1`, nenhum estado troca de "parar" para "pedir carta" em relação ao `original`.

**Valores de conferência** (calculados na auditoria de 03/12/2026; o teste pode exigir cada um com folga de 0,001):

| Chamada | Valor esperado do jogo |
| --- | --- |
| `solve()` (original) | -0,0431 |
| `solve(dealer_hits_soft_17=True)` | -0,0453 |
| `solve(allow_double=True)` | -0,0306 |
| `solve(natural=True)` | -0,0257 |
| `solve(allow_double=True, natural=True)` | -0,0132 |

Com `hit_penalty=-0.1`, 18 estados trocam de "pedir carta" para "parar", e o retorno real dessa política (sem contar a penalidade) é -0,0523.

Os valores acima seguem as regras do `original` (`sab=True`; ver Convenções), menos os com `natural=True`: no Gymnasium, `sab=True` ignora `natural`, então o 3:2 só existe com `sab=False` (natural contra 21 de várias cartas do dealer empata). Com `sab=False` e sem 3:2, os três primeiros valores seriam -0,0466, -0,0489 e -0,0340.

**Não vale para:** Tarefas D e F (baralho finito: o estado inclui o sapato inteiro) e Tarefa E (o agente não conhece o desafio). Nelas a referência continua sendo a basic strategy; na Tarefa F é a política de `solve(allow_double=True, natural=True)`, que os apostadores de referência usam para jogar as mãos.

**Pronto quando:** o `pytest` passa e `evaluate.py --env double_down --policy optimal` roda.

---

## Tarefa J — Terceiro algoritmo (A2C)

**Por que existe:** o enunciado pede três algoritmos do Stable-Baselines3, de preferência de famílias diferentes. O plano tinha dois (PPO e DQN).

**Por que o A2C:** no SB3 base, só PPO, A2C e DQN aceitam ações discretas (DDPG, SAC e TD3 só funcionam com ações contínuas). Na taxonomia da OpenAI, o A2C fica na mesma família do PPO (otimização de política), mas o contraste existe: ele atualiza a rede a cada 5 passos (`n_steps=5`), uma vez por rodada, sem o *clipping* e sem as várias épocas do PPO. A pergunta que ele responde na apresentação é o que o PPO ganha com o *clipping* e as épocas extras num jogo de recompensa tão ruidosa. A alternativa de outra família seria o ARS (busca aleatória, do `sb3-contrib`), descartado por exigir uma dependência nova.

**Entregas**
1. [x] `blackjack/train.py`: `"a2c": A2C` em `ALGORITHMS`, com os hiperparâmetros nos padrões do SB3. Com `--n-envs` maior que 1, terminar com erro, como no DQN: com 1 ambiente, os três algoritmos veem o mesmo número de mãos por passo.
2. [x] `blackjack/tune.py`: A2C em `GRID` e em `DEFAULTS`. Trocar as tuplas fixas `("ppo", "dqn")` por `tuple(GRID)` (padrão de `grid_runs`, laços do relatório e ordenação) e acrescentar `--a2c-hp` e `--a2c-alt` ao `confirm`. Antes, conferir os padrões na versão instalada do SB3 (na 2.9.2: `learning_rate=7e-4`, `n_steps=5`, `ent_coef=0.0`, `gamma=0.99`).

   | Hiperparâmetro | Valores (padrão em negrito) | Por que testar o valor alternativo |
   | --- | --- | --- |
   | `gamma` | **0,99**; 1,0 | Mesmo teste do PPO e do DQN |
   | `learning_rate` | **7e-4**; 1e-4 | O padrão já é alto; com recompensa ruidosa, um passo menor pode estabilizar |
   | `ent_coef` | **0**; 0,01 | Foi o que ajudou o PPO no `double_down` |
   | `n_steps` | **5**; 32 | Rodada mais longa, estimativa do gradiente menos ruidosa |
3. [x] Rodar o `tune.py` só para o A2C, no `original` (5 configurações × 3 seeds = 15 linhas novas em `results/tuning.csv`). Depois, a confirmação no `double_down` com a configuração escolhida (ou, se a escolhida for a padrão, com uma alternativa explícita, como na Tarefa G).
4. [x] `docs/hiperparametros.md`: as linhas do A2C na tabela, a porcentagem de concordância com a basic strategy do melhor A2C na seção "Exploração" e o A2C na seção "Ambiente customizado".
5. [x] `docs/escolha-algoritmo.md`: tirar o A2C da tabela de descartados e dar a ele uma seção, como o PPO e o DQN têm, com o motivo acima.
6. [x] Testes:
   - [x] `tests/test_pipeline.py`: o treino de 1000 passos com A2C no `original` gera o `.zip`; com `--eval-freq 500 --eval-episodes 200`, a curva tem 2 linhas; com `--n-envs 4`, termina com erro.
   - [x] `tests/test_tune.py`: `grid_runs(algos=("a2c",), seeds=1)` devolve 5 execuções (a padrão mais 4 alternativas).

**Fora do escopo:** `--n-envs` no A2C; algoritmos do `sb3-contrib`.

**Verificação**
- [x] O `pytest` passa.
- [x] Os passos/s do A2C no `original` estão medidos e anotados na seção Velocidade das Convenções. Rodadas de 5 passos atualizam a rede com muito mais frequência que o PPO, então ele deve ser mais lento por passo.

**Pronto quando:** as duas verificações valem e o `docs/hiperparametros.md` tem o A2C nas três seções.

---

## Tarefa I — Experimentos finais, gráficos e apresentação

Só começa depois que as Tarefas 0 e J e os ambientes escolhidos estiverem revisados e juntados na `main`. Usa os hiperparâmetros da Tarefa G, se ela já estiver pronta; senão, os padrões.

### Etapa 1 — Rodar tudo

**Entregável:** `blackjack/run_all.py`, que treina e avalia 5 seeds × {PPO, A2C, DQN} × todos os ambientes de `ENVS` (opção `--envs` para escolher), pulando o que já tem modelo salvo. Roda um processo por treino, `--jobs` de cada vez (padrão: número de CPUs; ver Convenções, Velocidade). Avalia também `--policy basic` e, onde existir, `--policy optimal`. No `double_down`, o PPO treina com os padrões e também com `ent_coef=0.01` (resultado da Tarefa G), numa execução com tag própria, para separar o efeito do ambiente do efeito do hiperparâmetro. O mesmo vale para o A2C, se a confirmação da Tarefa J escolher um valor diferente do padrão.

**Verificação**
- [x] `tests/test_run_all.py`: com `--envs original --seeds 2 --timesteps 1000`, gera 6 modelos e 6 arquivos de agente em `results/eval/`, tanto com `--jobs 1` quanto com `--jobs 4`; rodar de novo não treina nada.
- [x] Depois da execução completa: `results/eval/` tem 15 arquivos de agente por ambiente (5 seeds × 3 algoritmos) e existe um CSV de curva e um de política para cada um.

### Etapa 2 — Gráficos

**Entregável:** `notebooks/resultados.ipynb`, que lê só os CSVs de `results/` (não treina nada) e salva as figuras em `docs/figuras/`.

**Verificação:** "Run All" roda sem erro num kernel limpo, e `docs/figuras/` tem os três gráficos abaixo para cada ambiente.

**Gráficos mínimos por ambiente**
1. [x] Curva de aprendizado (de `results/curves/`), média ± desvio das 5 seeds, PPO, A2C e DQN no mesmo gráfico.
2. [x] Retorno final com intervalo de confiança, ao lado da referência (política ótima da Tarefa H ou basic strategy).
3. [x] Mapa de política (soma do jogador × carta do dealer, um para cada valor de ás usável), lado a lado: original, customizado e referência. Marcar os estados em que diferem.

### Etapa 3 — Resultados por hipótese

**Entregável:** `docs/resultados.md`, com uma linha por hipótese das Tarefas A–F: a hipótese, o número que a testa (com erro padrão), a figura correspondente e o veredito (confirmada, refutada ou dentro do ruído).

**Verificação**
- [x] Toda hipótese do plano tem linha na tabela, e nenhum veredito "confirmada" ou "refutada" se apoia numa diferença menor que 2 erros padrão.
- [x] Toda comparação entre grupos de seeds (customizado contra original, algoritmos dois a dois: PPO, A2C e DQN) traz o p-valor do t de Welch sobre as médias por seed, ou o intervalo de confiança de 95% entre seeds (ver Convenções, Avaliação). Veredito "confirmada" ou "refutada" só com p < 0,05.

### Etapa 4 — Apresentação

O enunciado pede uma apresentação que resuma os resultados. É a entrega final do trabalho.

**Entregável:** `docs/apresentacao.pptx` (editável), `docs/apresentacao.pdf` (os slides exportados) e `docs/guiao-apresentacao.md` (guião e perguntas prováveis).

**Regras oficiais da cadeira (12/12/2026; prevalecem sobre o resto desta etapa)**

A. Slides principais: no máximo 10, por esta ordem:
- [x] 1: título, com o ID do grupo (PL3_WG03).
- [x] 2 e 3: o ambiente `Blackjack-v1` original: estados, perceções (o que o agente observa e o que não vê, como a carta tapada do dealer), ações e recompensas.
- [x] 4: alterações ao ambiente (recompensa, regras, estado) e porquê.
- [x] 5: alterações às ações do agente (dobrar no `double_down`; escolher a aposta no casino).
- [x] 6: os três algoritmos (PPO, DQN, A2C), a família de cada um na taxonomia da OpenAI, o motivo da escolha e os hiperparâmetros com a razão. Assumir que o PPO e o A2C são da mesma família (otimização de política) e o DQN de outra (Q-learning), e justificar: no SB3 base só estes três aceitam ações discretas, e PPO contra A2C ajuda a ver o que acrescentam o *clipping* e as várias épocas por rodada.
- [x] 7 a 9: parte experimental e análise: método (seeds, passos, mãos, teste estatístico), customizado contra original (aprendizagem e desempenho final), eficácia e adequação de cada algoritmo, e o que as customizações implicam para o agente.
- [x] 10: conclusões, com análise crítica e trabalho futuro.

B. Slides de reserva: no máximo 10, depois dos principais e marcados como reserva, para o que não couber:
- [x] tabelas completas com p-valores, mapas de política, curvas por ambiente, ajuste de hiperparâmetros, desafios da Tarefa E, caso de estudo do casino, exemplo detalhado de uma mão jogada pelo agente.

C. Apresentação oral: no máximo 10 minutos, feita por uma só pessoa.
- [x] `docs/guiao-apresentacao.md`: o texto a dizer em cada slide principal e o tempo de cada um, a somar cerca de 9 minutos (~130 palavras por minuto).
- [ ] Todos os membros têm de saber responder a perguntas: 10 a 15 perguntas prováveis do professor, com resposta curta e o slide de reserva que a apoia.

**Verificação:** cada item que o enunciado lista tem pelo menos um slide:
1. [x] As modificações do ambiente (o que mudou e por quê).
2. [x] Os três algoritmos usados e o motivo de cada escolha (de `docs/escolha-algoritmo.md`).
3. [x] Os hiperparâmetros escolhidos e os motivos (de `docs/hiperparametros.md`).
4. [x] Os resultados comparativos, customizado contra original (figuras de `docs/figuras/`).
5. [x] O que as customizações implicam para o desempenho do agente (vereditos de `docs/resultados.md`).
6. [x] A eficácia de cada algoritmo e a adequação dele ao Blackjack: qual chegou mais perto da referência, qual aprendeu mais rápido (curvas) e qual variou mais entre seeds, no original e nos customizados.

**O que a apresentação também precisa dizer (ligação com a teórica)**
- [x] **Qual é o melhor resultado possível:** no jogo original, o retorno ótimo é -0,043 por mão, com ~43% de vitórias (Tarefa H). O tutorial da disciplina (`sigarra/Gymnasium QuickStart.ipynb`) dá 42–45% de vitórias numa célula, o que bate com este valor, e 49% noutra, com retorno entre -0,02 e +0,01. Os 49% e esse retorno são impossíveis nestas regras. Dizer isso num slide, para que um agente com -0,05 não pareça mal treinado.
- [x] **Por que rede neural num problema de 704 estados:** a teórica diz que com poucos estados se usam métodos tabulares. Usamos rede porque o enunciado exige o SB3, que só tem métodos com aproximação. A política ótima da Tarefa H é a referência tabular.
- [x] **Curva de treino do DQN:** ele aprende a política gulosa, mas joga com ε durante o treino (o caso do Cliff Walking). Por isso as curvas vêm da avaliação periódica, não do log de treino.
- [x] **Desconto:** qual `gamma` foi usado e por quê (Tarefa G).
- [x] **Exploração:** ε-greedy no DQN, política estocástica + entropia no PPO e no A2C, e o que o ajuste mostrou (Tarefa G).
