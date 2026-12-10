# Ajuste de hiperparâmetros (Tarefa G)

*10/12/2026 · stable-baselines3 2.9.2, gymnasium 1.4.0, torch 2.15.0, Python 3.12*

## Resumo

Mantemos **os valores padrão do SB3 em tudo, exceto no PPO no `double_down`**, onde a Tarefa I treina com `ent_coef` = 0 e 0,01. No ambiente `original`, nenhuma alternativa foi melhor do que o padrão: no PPO, duas foram significativamente piores (`gamma=1,0` e `ent_coef=0,01`); no DQN, todas ficaram dentro do ruído e, em média, abaixo do padrão. No `double_down`, o PPO com `ent_coef=0,01` foi melhor do que o padrão (+0,31 p.p., p = 0,0003). Por isso, na Tarefa I o PPO treina no `double_down` com os dois valores.

## Método

- **Um hiperparâmetro de cada vez:** cada configuração muda um só valor em relação ao padrão, para que qualquer diferença tenha uma só causa.
- **Treino:** ambiente `original`, 200 mil passos, seeds 0, 1 e 2.
- **Avaliação:** 1 milhão de mãos por modelo, com a política determinística e `eval_seed` 10000, medindo o dinheiro real de cada mão (`game_reward`).
- **Critério, fixado antes de ver os resultados:** só se troca o padrão se a alternativa for melhor **e** o teste t de Welch sobre as 3 médias por seed der p < 0,05.
- **Valores padrão:** conferidos no SB3 instalado (`tests/test_tune.py` falha se mudarem).
- **Comandos:** `python -m blackjack.tune grid --jobs 8` (33 treinos, ~38 min num Ryzen 7 5700U), depois `report` e `agreement`. Os dados estão em `results/tuning.csv`.
- **Referência:** a melhor política possível no `original` vale cerca de −0,0431 por mão (valor da auditoria do plano; a Tarefa H vai reproduzi-lo).

## Resultados no ambiente `original`

Média ± desvio-padrão entre as 3 seeds do retorno médio por mão. A diferença está em pontos percentuais (p.p.): −0,48 quer dizer menos 0,0048 por mão, em unidades da aposta inicial (no `double_down`, uma mão dobrada conta ×2).

| Algoritmo | Hiperparâmetro | Valor | Média ± desvio | Dif. vs padrão (p.p.) | p (Welch) | Decisão |
| --- | --- | --- | --- | --- | --- | --- |
| PPO | (padrão) | | −0,0458 ± 0,0004 | | | |
| PPO | `ent_coef` (padrão 0) | 0,01 | −0,0506 ± 0,0006 | −0,48 | 0,001 | manter padrão |
| PPO | `gamma` (padrão 0,99) | 1,0 | −0,0483 ± 0,0004 | −0,25 | 0,001 | manter padrão |
| PPO | `learning_rate` (padrão 3e-4) | 1e-3 | −0,0476 ± 0,0012 | −0,18 | 0,100 | manter padrão |
| DQN | (padrão) | | −0,0525 ± 0,0012 | | | |
| DQN | `buffer_size` (padrão 1 000 000) | 50 000 | −0,0626 ± 0,0051 | −1,01 | 0,069 | manter padrão |
| DQN | `exploration_final_eps` (padrão 0,05) | 0,01 | −0,0532 ± 0,0049 | −0,07 | 0,828 | manter padrão |
| DQN | `exploration_fraction` (padrão 0,1) | 0,5 | −0,0530 ± 0,0064 | −0,05 | 0,914 | manter padrão |
| DQN | `gamma` (padrão 0,99) | 1,0 | −0,0562 ± 0,0054 | −0,37 | 0,352 | manter padrão |
| DQN | `learning_rate` (padrão 1e-4) | 1e-3 | −0,0550 ± 0,0048 | −0,25 | 0,457 | manter padrão |
| DQN | `target_update_interval` (padrão 10 000) | 500 | −0,0558 ± 0,0031 | −0,33 | 0,199 | manter padrão |

## Valores escolhidos

| Algoritmo | Hiperparâmetro | Escolhido | Motivo |
| --- | --- | --- | --- |
| PPO | `gamma` | 0,99 | Com 1,0 o retorno foi 0,25 p.p. pior, com p = 0,001. |
| PPO | `learning_rate` | 3e-4 | Com 1e-3 foi 0,18 p.p. pior e três vezes mais instável entre seeds (p = 0,10). |
| PPO | `ent_coef` | 0 (no `double_down`, também 0,01) | No `original`, 0,01 foi 0,48 p.p. pior (p = 0,001); no `double_down` foi 0,31 p.p. melhor (ver Ambiente customizado). |
| DQN | `gamma` | 0,99 | Com 1,0 foi 0,37 p.p. pior, dentro do ruído (p = 0,35). |
| DQN | `learning_rate` | 1e-4 | Com 1e-3 foi 0,25 p.p. pior, dentro do ruído (p = 0,46). |
| DQN | `exploration_fraction` | 0,1 | Com 0,5 deu praticamente o mesmo (−0,05 p.p., p = 0,91). |
| DQN | `exploration_final_eps` | 0,05 | Com 0,01 deu praticamente o mesmo (−0,07 p.p., p = 0,83). |
| DQN | `target_update_interval` | 10 000 | Com 500 foi 0,33 p.p. pior (p = 0,20), e pior também no `double_down`: as 20 atualizações da rede-alvo em 200 mil passos não se mostraram um problema. |
| DQN | `buffer_size` | 1 000 000 | Com 50 000 foi a maior perda da grelha (−1,01 p.p.), perto do limiar (p = 0,069). |

Ficar com o padrão é um resultado, não a falta dele. No PPO o desvio entre seeds é muito pequeno, o teste deteta diferenças de 0,2 p.p. e mostra que as alternativas são piores ou não são melhores. O padrão fica a 0,27 p.p. do ótimo, por isso há pouca margem para melhorar. No DQN nenhuma alternativa se mostrou melhor, mas a prova é mais fraca (ver Ressalvas).

## Exploração

Percentagem dos estados alcançáveis em que a ação do agente coincide com a basic strategy, média das 3 seeds. São 280 estados de decisão: 180 sem ás usável (soma dura de 4 a 21 × 10 cartas do dealer) e 100 com ás usável (soma de 12 a 21 × 10). A melhor configuração de cada algoritmo é a padrão.

| Algoritmo | Configuração | Retorno médio | Sem ás usável | Com ás usável |
| --- | --- | --- | --- | --- |
| PPO | padrão (melhor) | −0,0458 | 96,9% | 96,7% |
| DQN | padrão (melhor) | −0,0525 | 93,5% | 97,7% |

A concordância com ás usável fica 0,2 p.p. abaixo da concordância sem ás no PPO e 4,2 p.p. acima no DQN. Estas percentagens descrevem as decisões da política final. A frequência de visita a cada estado durante o treino exigiria uma medição própria. O DQN difere da basic strategy em cerca de 12 dos 180 estados sem ás, e o PPO em cerca de 6 sem ás e 3 com ás.

## Ambiente customizado (`double_down`)

Com a configuração escolhida igual à padrão, não havia "escolhida" para confirmar. Comparámos o padrão com uma alternativa por algoritmo, com 3 seeds e as mesmas condições:
- **PPO, `ent_coef=0,01`:** com 3 ações, a exploração pode pesar mais.
- **DQN, `target_update_interval=500`:** é a hipótese do plano de que 10 000 atualiza a rede-alvo poucas vezes.

Comando: `python -m blackjack.tune confirm --env double_down --ppo-alt ent_coef=0.01 --dqn-alt target_update_interval=500 --jobs 8` (12 treinos, ~15 min).

| Algoritmo | Hiperparâmetro | Valor | Média ± desvio | Dif. vs padrão (p.p.) | p (Welch) | Decisão |
| --- | --- | --- | --- | --- | --- | --- |
| PPO | (padrão) | | −0,0405 ± 0,0003 | | | |
| PPO | `ent_coef` (padrão 0) | 0,01 | −0,0374 ± 0,0003 | +0,31 | 0,0003 | melhor |
| DQN | (padrão) | | −0,0516 ± 0,0043 | | | |
| DQN | `target_update_interval` (padrão 10 000) | 500 | −0,0633 ± 0,0129 | −1,17 | 0,25 | manter padrão |

- **PPO:** no `double_down`, `ent_coef=0,01` é melhor do que o padrão, ao contrário do `original`. Na Tarefa I, o PPO no `double_down` treina com os dois valores. Assim a comparação `original` contra `double_down` com o padrão continua limpa, e o efeito do `ent_coef` aparece em separado.
- **DQN:** `target_update_interval=500` voltou a ser pior, e muito mais instável entre seeds (desvio de 1,29 p.p.). Fica o padrão.

Como análise de sensibilidade, emparelhámos os retornos do PPO no `double_down` pela seed de treino. Os ganhos de `ent_coef=0,01` sobre o padrão nas seeds 0, 1 e 2 foram 0,3619, 0,2405 e 0,3306 p.p. O teste t bilateral sobre as três diferenças dá t = 8,5464, com 2 graus de liberdade e p = 0,0134. A melhoria também satisfaz o limiar de 5% nesta análise. A decisão principal segue o critério de Welch definido no método.

## Curvas de aprendizagem

Durante o treino, o `train.py` avalia o modelo a cada 10 mil passos em 10 mil mãos (seed inicial de avaliação 10000). A tabela mostra o retorno nesses pontos, média ± desvio das 3 seeds (`python -m blackjack.tune curves --env <ambiente>`).

**`original`**

| Algoritmo | Configuração | 20k | 50k | 100k | 200k |
| --- | --- | --- | --- | --- | --- |
| PPO | padrão | −0,0666 ± 0,0104 | −0,0660 ± 0,0044 | −0,0577 ± 0,0097 | −0,0633 ± 0,0061 |
| PPO | `ent_coef=0,01` | −0,0682 ± 0,0013 | −0,0556 ± 0,0013 | −0,0602 ± 0,0052 | −0,0629 ± 0,0043 |
| PPO | `gamma=1,0` | −0,0693 ± 0,0086 | −0,0540 ± 0,0051 | −0,0583 ± 0,0095 | −0,0543 ± 0,0040 |
| PPO | `learning_rate=1e-3` | −0,0691 ± 0,0040 | −0,0631 ± 0,0083 | −0,0580 ± 0,0096 | −0,0538 ± 0,0112 |
| DQN | padrão | −0,0625 ± 0,0042 | −0,0645 ± 0,0058 | −0,0618 ± 0,0068 | −0,0616 ± 0,0015 |
| DQN | `buffer_size=50 000` | −0,0625 ± 0,0042 | −0,0645 ± 0,0058 | −0,0645 ± 0,0046 | −0,0667 ± 0,0067 |
| DQN | `exploration_final_eps=0,01` | −0,0599 ± 0,0078 | −0,0688 ± 0,0074 | −0,0604 ± 0,0078 | −0,0619 ± 0,0044 |
| DQN | `exploration_fraction=0,5` | −0,0649 ± 0,0004 | −0,0628 ± 0,0103 | −0,0614 ± 0,0058 | −0,0567 ± 0,0109 |
| DQN | `gamma=1,0` | −0,0658 ± 0,0008 | −0,0706 ± 0,0031 | −0,0642 ± 0,0009 | −0,0642 ± 0,0114 |
| DQN | `learning_rate=1e-3` | −0,0661 ± 0,0148 | −0,0686 ± 0,0036 | −0,0719 ± 0,0123 | −0,0633 ± 0,0025 |
| DQN | `target_update_interval=500` | −0,0561 ± 0,0043 | −0,0578 ± 0,0023 | −0,0652 ± 0,0044 | −0,0626 ± 0,0016 |

**`double_down`**

| Algoritmo | Configuração | 20k | 50k | 100k | 200k |
| --- | --- | --- | --- | --- | --- |
| PPO | padrão | −0,0712 ± 0,0099 | −0,0485 ± 0,0084 | −0,0511 ± 0,0047 | −0,0483 ± 0,0042 |
| PPO | `ent_coef=0,01` | −0,0661 ± 0,0078 | −0,0518 ± 0,0098 | −0,0466 ± 0,0078 | −0,0458 ± 0,0014 |
| DQN | padrão | −0,0719 ± 0,0029 | −0,0604 ± 0,0090 | −0,0651 ± 0,0046 | −0,0675 ± 0,0117 |
| DQN | `target_update_interval=500` | −0,0693 ± 0,0049 | −0,0668 ± 0,0088 | −0,0608 ± 0,0060 | −0,0707 ± 0,0169 |

Leitura:
- Cada ponto usa 10 mil mãos, com um erro padrão de cerca de 1 p.p. por modelo. As curvas permitem acompanhar a evolução, mas dão pouca resolução para ordenar configurações próximas. Aos 200 mil passos no `original`, a maior média do PPO na curva é a de `learning_rate=1e-3` (−0,0538), seguida de `gamma=1,0` (−0,0543). Na avaliação final, a maior média é a do padrão (−0,0458).
- No PPO, o callback mede o retorno durante a recolha de transições. O ponto dos 200 mil passos precede a última atualização da política, que ocorre depois de completar a recolha aos 200 704 passos. A avaliação final usa o modelo guardado após essa atualização e um milhão de mãos. A política avaliada e o tamanho da amostra podem, portanto, contribuir para a diferença.

- **No DQN, `buffer_size=50 000` é igual ao padrão até aos 50 mil passos.** Até a memória encher, nenhuma jogada é descartada, por isso os dois treinos são o mesmo. `target_update_interval=500` está um pouco acima do padrão aos 20 e 50 mil passos (~0,6 p.p.), dentro do ruído, e a diferença desaparece aos 100 mil.

## Ressalvas

- **A prova no DQN é fraca.** Com 3 seeds e desvios de ~0,5 p.p. entre seeds nas alternativas, o teste só deteta diferenças acima de ~1 p.p. "Não significativo" não quer dizer "igual".
- **`buffer_size=50 000` ficou perto do limiar** (p = 0,069). Com mais seeds poderia passar a ser significativamente pior; não há sinal de que seja melhor.
- **As alternativas do DQN são mais instáveis do que o padrão.** O desvio entre seeds vai de 0,31 a 0,64 p.p., contra 0,12 no padrão; no `double_down`, `target_update_interval=500` chega a 1,29 p.p.
- **A causa de o PPO com `gamma=1,0` ser pior no `original` é desconhecida.** Nas tabelas de política, decide de forma diferente do padrão em 17, 13 e 7 estados (seeds 0, 1 e 2). Nenhum estado muda nas 3 seeds, e as mudanças vão nos dois sentidos. Em média, afasta-se da basic strategy em 14 estados, contra 9 no padrão. O desconto quase não devia importar em mãos de 1 a 3 jogadas, e não encontrámos um padrão que o explique.
- **A causa de `ent_coef=0,01` ser melhor no `double_down` e pior no `original` também é desconhecida.** O número de estados em que o PPO escolhe dobrar não muda de forma consistente: 38, 36 e 43 com o padrão, contra 35, 56 e 30 com 0,01; nas duas versões dobra com somas de 9 a 11.
- **O DQN tira menos proveito do double down do que o PPO (hipótese, não causa provada).** Face ao `original`, o PPO melhora com a nova ação (−0,0405 contra −0,0458), mas o DQN fica praticamente igual (−0,0516 contra −0,0525). Nas tabelas de política do padrão, nas primeiras decisões, o PPO dobra em 38, 36 e 43 estados (seeds 0, 1 e 2), sobretudo com somas duras de 10 e 11 e com ás e 12 a 19. O DQN dobra só em 9 e 12 estados nas seeds 0 e 2 (quase só com 11 duro), e em 74 na seed 1, incluindo com ás e 20 ou 21, onde dobrar é claramente mau. Uma hipótese é que o DQN não aprendeu bem a ação nova em 200 mil passos; as tabelas não o provam.
- Todos os modelos começam a avaliação com `eval_seed=10000`. No mesmo ambiente, a sequência de cartas coincide enquanto as decisões coincidem. Quando as decisões divergem, podem consumir números aleatórios diferentes e alterar também as mãos seguintes. Os desvios entre seeds e os valores-p caracterizam os modelos para esta seed de avaliação. A variabilidade entre seeds de avaliação fica por medir.
- **Só testámos uma alternativa por hiperparâmetro**, sem combinações; possíveis interações entre hiperparâmetros não foram medidas.
