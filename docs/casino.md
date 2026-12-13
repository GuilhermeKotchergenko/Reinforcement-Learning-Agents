# Cassino: contar cartas sem ser pego (Tarefa F)

Ambiente em [blackjack/casino.py](../blackjack/casino.py), estudos em [blackjack/casino_study.py](../blackjack/casino_study.py). Regras: natural paga 3:2, double down na primeira decisão, sapato de 2 baralhos com penetração de 85% (o `Shoe` da Tarefa D). As mãos são jogadas pela política de `solve(allow_double=True, natural=True)` da Tarefa H.

**Nota (13/12/2026), dados em bruto:** os ficheiros de `results/` citados nesta página (estudos, treinos e tabelas de política do casino) não estão no git nem nesta máquina. Ficaram só os valores resumidos desta página. A comparação final da Tarefa I não usa esses dados.

## Etapa 1: retorno por true count

```bash
.venv/bin/python -m blackjack.casino_study edge --hands 4000000
```

De `results/casino/edge_by_count.csv` (4 milhões de mãos, seed 0, aposta 1, true count medido antes de distribuir a mão). A linha "Plano" é a tabela da auditoria em [plano-customizacoes.md](plano-customizacoes.md).

| True count | -5 | -4 | -3 | -2 | -1 | 0 | +1 | +2 | +3 | +4 | +5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Plano (%) | -4,99 | -2,50 | -2,00 | -1,65 | -1,31 | -0,82 | -0,52 | +0,08 | +0,52 | +0,84 | +2,16 |
| Medido (%) | -4,95 | -2,54 | -2,04 | -1,51 | -1,31 | -0,86 | -0,78 | +0,06 | +0,62 | +0,70 | +1,56 |
| Erro padrão (pontos) | 0,16 | 0,27 | 0,23 | 0,18 | 0,16 | 0,13 | 0,16 | 0,19 | 0,23 | 0,26 | 0,16 |
| Diferença (erros padrão) | +0,2 | -0,1 | -0,2 | +0,8 | +0,0 | -0,3 | -1,6 | -0,1 | +0,4 | -0,5 | -3,8 |
| % das mãos (plano) | 13,5 | 4,1 | 6,0 | 8,5 | 11,4 | 16,2 | 10,7 | 7,7 | 5,6 | 3,8 | 12,6 |
| % das mãos (medido) | 12,0 | 4,3 | 5,7 | 9,0 | 12,2 | 16,4 | 11,5 | 8,2 | 5,4 | 4,1 | 11,2 |

Critérios:
- True count +5: `mean_return - 2 × std_error` = +1,25% > 0. **Cumpre.**
- Nenhum true count a mais de 4 erros padrão do plano. O pior é o +5, a 3,8. **Cumpre**, mas por pouco.

**Por que o +5 e as frequências dos extremos ficam abaixo do plano:** o `Shoe` da Tarefa D rebaralha quando restam menos cartas que a reserva de uma mão completa. Com 2 baralhos, essa reserva é de 22 cartas, então o corte cai em ~79% do sapato, antes dos 85% (a regra está no plano, Tarefa D). As contagens extremas aparecem no fim do sapato, e esse fim é cortado. Com a mesma simulação e reserva de 12 cartas (corte nos 85%; 4 milhões de mãos, seed 1), o +5 dá +2,08% ± 0,15 e as frequências dos extremos ficam em 13,4% (-5) e 12,6% (+5), iguais às do plano. Então as regras e a contagem estão certas, e o `Shoe` não foi alterado.

**Decisão:** seguir.

## Etapa 3: calibração da vigilância

```bash
.venv/bin/python -m blackjack.casino_study calibrate --sessions 4000
```

De `results/casino/calibration.csv` (4000 sessões de até 300 mãos, seed 0).

| Política | `rate` | `threshold` | Lucro médio | Erro padrão | Taxa de expulsão | Mãos jogadas |
| --- | --- | --- | --- | --- | --- | --- |
| `flat_bettor` | 0,2 | 0,3 | -2,99 | 0,30 | 0 | 300,0 |
| `naive_counter` | 0 | 0,3 | +1,93 | 0,86 | 0 | 300,0 |
| `naive_counter` | 0,2 | 0,3 | +0,03 | 0,28 | 1,00 | 29,7 |

Critérios:
- `naive_counter` sem vigilância lucra mais que `flat_bettor`: diferença de 4,91, com erro padrão de 0,92 (5,4 erros padrão). **Cumpre.**
- `naive_counter` com vigilância joga em média 29,7 mãos, menos que 150. **Cumpre.**
- `flat_bettor` nunca é expulso. **Cumpre.**

Os números batem com a tabela de lucro do plano (+2,8 ± 0,9 sem vigilância; +0,2 e expulsão na mão 32 com vigilância).

**Valores escolhidos:** `threshold = 0,3` e `rate = 0,2`, os valores iniciais, que continuam sendo os padrões de `CasinoEnv`.

## Etapa 4: dá para aprender?

Treino sem vigilância (`casino_unwatched`, que é `make_casino_env(rate=0.0)`):

```bash
.venv/bin/python -m blackjack.train --env casino_unwatched --algo ppo --seed 0 --timesteps 5000000 --n-envs 8 --hp gamma=0.9 --eval-freq 250000 --eval-episodes 200
.venv/bin/python -m blackjack.evaluate --env casino_unwatched --algo ppo --seed 0 --episodes 4000
```

Conteúdo de `results/eval/casino_unwatched_ppo_s0.csv`:

```
env,algo,seed,episodes,eval_seed,tag,challenge,p,mean_return,std_return,win_rate,draw_rate,loss_rate
casino_unwatched,ppo,0,4000,10000,,,,0.0,0.0,0.0,1.0,0.0
```

Lucro por sessão em 4000 sessões sem vigilância, todas com a mesma seed de avaliação (10000):

| Política | Lucro médio por sessão | Erro padrão |
| --- | --- | --- |
| PPO (sem vigilância) | 0,00 | 0,00 |
| Não apostar nunca | 0 | 0 |
| `flat_bettor` | -2,88 | 0,29 |
| `naive_counter` | +2,81 | 0,86 |

Curva de aprendizagem (`results/curves/casino_unwatched_ppo_s0.csv`, 200 sessões por ponto): de -4,1 em 250 mil passos, oscila entre -3 e -0,1 até 2,5 milhões e fica em exatamente 0 de 2,75 milhões até o fim. A partir daí o agente não aposta mais.

Aposta média do PPO por true count (fase de aposta, `results/policies/casino_unwatched_ppo_s0.csv`; igual em todas as faixas de suspeita e nas mãos de fato jogadas):

| True count | -5 | -4 | -3 | -2 | -1 | 0 | +1 | +2 | +3 | +4 | +5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Aposta média | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| P(aposta > 0), política estocástica, suspeita 0 | 0,0001 | 0,0000 | 0,0001 | 0,0000 | 0,0004 | 0,0000 | 0,0001 | 0,018 | 0,001 | 0,058 | 0,040 |

Critério: lucro do PPO maior que 0 por mais de 2 erros padrão. **Não cumpre:** o PPO termina em 0 porque aprendeu a nunca apostar. Ele supera o `flat_bettor`, mas, como o plano avisa, isso não mostra que aprendeu a contar. Restou só um resquício do sinal: a política estocástica ainda aposta de 2% a 6% das vezes nos true counts de +2 a +5, contra quase 0 nos outros.

**Por que é difícil:** só 12% das mãos (true count +5) dão retorno claramente positivo, +1,6% da aposta, contra um desvio de ~1,1 × a aposta por mão. Apostar em qualquer outra contagem perde dinheiro, e no começo do treino as apostas são aleatórias, com lucro médio negativo. O caminho mais fácil para o gradiente é parar de apostar em tudo. Quando a aposta vai a 0, o agente deixa de ver o ganho do +5 e não volta mais.

**Decisão:** parar aqui, como manda o plano. Sem aprender a apostar com a contagem, não há o que disfarçar, e o treino com vigilância não mostraria nada. Possíveis próximos passos (fora desta tarefa): mais seeds, coeficiente de entropia maior (`ent_coef`) para manter a exploração das apostas, ou mais passos.

## Extra 1 (fora do plano): dá para lucrar sem ser pego?

Pergunta: com a vigilância padrão (`threshold = 0,3`, `rate = 0,2`), existe alguma regra fixa de aposta que lucra **e** escapa da expulsão? Se não existir, nenhum agente vai aprender a disfarçar, e treinar com vigilância só encontraria, no máximo, a melhor regra que é pega.

```bash
.venv/bin/python -m blackjack.casino_study disguise --sessions 4000  # threshold padrão, 0,3
```

Regra testada (`disguised_bettor`): aposta `high_bet` com true count >= `trigger`; abaixo disso aposta `base_bet`, mas com chance `decoy` aposta `high_bet` mesmo assim (isca, para baixar a correlação). Grade: `high_bet` em {2, 4, 8}, `trigger` em {4, 5}, `base_bet` em {0, 1}, `decoy` em {0; 0,05; 0,1; 0,2; 0,3}: 60 regras, 4000 sessões cada (`results/casino/disguise.csv`).

Por chance de isca (mínimo e máximo nas 12 regras de cada linha):

| `decoy` | Lucro médio por sessão | Taxa de expulsão | Mãos jogadas |
| --- | --- | --- | --- |
| 0 | -0,33 a +0,70 | 1,00 | 34 a 42 |
| 0,05 | -0,48 a +0,87 | 1,00 | 39 a 52 |
| 0,1 | -0,82 a +0,16 | 0,99 a 1,00 | 47 a 62 |
| 0,2 | -2,06 a +0,12 | 0,98 a 0,99 | 60 a 81 |
| 0,3 | -3,11 a -0,21 | 0,93 a 0,99 | 73 a 104 |

As três melhores, confirmadas com outra seed (seed 1, 4000 sessões), para não ficar com a sorte da melhor de 60:

| `high_bet` | `trigger` | `base_bet` | `decoy` | Lucro médio | Erro padrão | Taxa de expulsão | Mãos jogadas |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 5 | 0 | 0,05 | +1,18 | 0,38 | 0,998 | 50,9 |
| 8 | 5 | 0 | 0 | +0,93 | 0,29 | 1,000 | 42,2 |
| 8 | 4 | 0 | 0 | +0,54 | 0,30 | 1,000 | 33,7 |

Conclusões:
- **Ninguém escapa.** Nenhuma das 60 regras fica abaixo de 93% de expulsão. A isca adia a expulsão (de ~40 para ~100 mãos com 30% de iscas), mas cada isca é uma aposta alta em contagem ruim e custa mais do que a sessão mais longa rende.
- **Dá para lucrar sendo pego.** A melhor regra é contar sem disfarçar: apostar 8 só no +5, ficar de fora no resto e aceitar a expulsão por volta da mão 50. Isso rende cerca de +1 por sessão (3 erros padrão acima de 0), porque ser expulso só custa as mãos restantes (`caught_penalty = 0`) e ficar de fora não custa nada.
- **Para a Tarefa F, isso significa** que, com a vigilância padrão, o comportamento que a hipótese procura (disfarçar e continuar lucrando) não existe entre regras desse tipo. Um agente treinado com essa vigilância, no máximo, aprenderia a contar e ser pego.

## Extra 2 (fora do plano): quanta vigilância o cassino precisa?

### Como ler o `threshold`: é a tolerância da casa

O `threshold` não mede o rigor da casa, e sim a tolerância: quanto mais alto, mais o jogador pode acompanhar a contagem antes de a casa começar a desconfiar. Na apresentação, vale chamá-lo de **"tolerância da casa"**, porque "limiar" soa como "nível de segurança", que é o contrário.

A cada mão, a casa calcula a correlação entre aposta e true count nas últimas 30 mãos. Correlação 0 quer dizer que a aposta não tem relação com a contagem (quem aposta sempre 1, por exemplo). Correlação 1 quer dizer que a aposta sobe exatamente quando a contagem sobe. A chance de expulsão naquela mão é

```
chance = min(1; 0,2 × max(0; correlação − threshold))
```

e a casa só começa a desconfiar acima do `threshold`. Para um contador com correlação 0,8:

| `threshold` | Conta | Chance de expulsão por mão |
| --- | --- | --- |
| 0,3 | 0,2 × (0,8 − 0,3) | 10%: expulso em poucas mãos |
| 0,7 | 0,2 × (0,8 − 0,7) | 2%: dura bem mais |
| 0,9 | 0,8 fica abaixo de 0,9 | 0%: nunca é expulso |

Com 0,3 (o padrão), a casa desconfia de qualquer padrão: até um contador disfarçado passa de 0,3, e por isso ninguém escapa (Extra 1). Com 0,9, a casa só desconfia de quem é quase uma máquina de contar; o jogador pode seguir bastante a contagem, mantendo a correlação abaixo de 0,9, sem ser pego.

### Resultados

Mesma grade de 60 regras do Extra 1, agora com `threshold` de 0,3 a 0,9 (`rate = 0,2`). Triagem com 1000 sessões por regra (`results/sweep/casino/disguise.csv`):

```bash
.venv/bin/python -m blackjack.casino_study --results-dir results/sweep disguise --sessions 1000 --thresholds 0.3 0.4 0.5 0.6 0.7 0.8 0.9
```

A melhor regra da triagem em cada threshold foi rejogada com 4000 sessões e outra seed (seed 1), junto com o `naive_counter` (`results/sweep/casino/confirm.csv`). A triagem superestima a melhor de 60 (sorte), e a confirmação corrige isso.

| `threshold` | Melhor regra (`high_bet`, `trigger`, `base_bet`, `decoy`) | Lucro médio | Erro padrão | Expulsão | Mãos jogadas | `naive_counter`: lucro | `naive_counter`: expulsão | `naive_counter`: mãos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0,3 | 8, 4, 0, 0 | +0,54 | 0,30 | 100% | 34 | +0,11 ± 0,28 | 100% | 30 |
| 0,4 | 8, 4, 0, 0,1 | -0,15 | 0,51 | 100% | 60 | +0,38 ± 0,30 | 100% | 36 |
| 0,5 | 8, 4, 0, 0,2 | +0,16 | 0,85 | 88% | 125 | +0,86 ± 0,34 | 100% | 48 |
| 0,6 | 8, 5, 0, 0 | +1,71 | 0,48 | 91% | 114 | +0,87 ± 0,41 | 99% | 70 |
| 0,7 | 8, 5, 0, 0,05 | +2,93 | 0,80 | 46% | 223 | +1,02 ± 0,54 | 90% | 120 |
| 0,8 | 8, 4, 0, 0,1 | +1,99 | 1,08 | 18% | 270 | +0,59 ± 0,75 | 50% | 214 |
| 0,9 | 8, 5, 0, 0,05 | +2,54 | 0,93 | 0,6% | 299 | +2,15 ± 0,84 | 4% | 293 |

Referências sem vigilância: `naive_counter` +2,81 ± 0,86 (Etapa 4) e teto teórico de ~+8 por sessão (apostar 8 só nos true counts de retorno positivo, ver plano).

Leitura:
- **Até 0,5 o cassino está protegido.** Todo contador é expulso cedo, e o melhor lucro fica perto de 0. A exceção é a regra do Extra 1 em 0,3: contar sem disfarce e ser pego rende ~+1 por sessão.
- **De 0,6 em diante, a casa perde o controle.** O lucro máximo sobe para +2 a +3 por sessão, perto do `naive_counter` sem vigilância.
- **Só em 0,9 dá para lucrar sem ser pego** (0,6% de expulsão, +2,5 por sessão). Em 0,7 e 0,8, as melhores regras ainda são expulsas em parte das sessões, mas lucram mesmo assim.
- **O critério da Etapa 3** (`naive_counter` expulso antes de 150 mãos) vale até 0,7 e falha em 0,8 (214 mãos).
- **Limite deste estudo:** a grade só tem regras de duas apostas (base e alta) com iscas aleatórias. Uma regra mais esperta pode lucrar mais, então os lucros acima são um piso do quanto cada vigilância deixa explorar, não um teto.

## Extra 3 (fora do plano): bônus de exploração (`ent_coef`)

O PPO da Etapa 4 parou de apostar aos 2,75 milhões de passos e não voltou mais. O mesmo treino com `ent_coef = 0,01` (bônus por manter a política espalhada entre as ações; o padrão do SB3 é 0) testa se o problema é falta de exploração:

```bash
.venv/bin/python -m blackjack.train --env casino_unwatched --algo ppo --seed 0 --timesteps 5000000 --n-envs 8 --hp gamma=0.9 --hp ent_coef=0.01 --tag ent0.01 --eval-freq 250000 --eval-episodes 200
.venv/bin/python -m blackjack.evaluate --env casino_unwatched --algo ppo --seed 0 --episodes 4000 --tag ent0.01
```

Curva: em 0 de 500 mil a 4,25 milhões de passos (sem apostar), depois -6,1, -1,9 e -1,7 nos três últimos pontos. O agente voltou a apostar no fim do treino.

Aposta da política determinística na fase de aposta (`results/policies/casino_unwatched_ppo_s0_ent0.01.csv`, suspeita 0):

| True count | -5 | -4 | -3 | -2 | -1 | 0 | +1 | +2 | +3 | +4 | +5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Aposta | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 1 | 4 |
| P(aposta > 0), estocástica | 0,07 | 0,37 | 0,04 | 0,06 | 0,09 | 0,29 | 0,43 | 0,61 | 0,95 | 0,94 | 0,79 |

**Neste treino, a aposta seguiu a contagem:** na faixa de suspeita 0, a única que esta tabela mostra, só aposta nos true counts de +2 a +5, exatamente onde o retorno é positivo (Etapa 1), e fica de fora no resto. Foi o único dos três treinos sem vigilância em que isso aconteceu (ver Etapa 4 e Extra 4).

Mas o lucro ainda é negativo, e a culpa é da jogada, não da aposta (4000 sessões, seed de avaliação 10000):

| Política | Lucro médio por sessão | Erro padrão |
| --- | --- | --- |
| Agente (aposta e jogada dele) | -0,88 | 0,18 |
| Apostas do agente + jogada ótima (Tarefa H) | **+0,51** | 0,17 |

A jogada do agente coincide com a ótima em 84% dos 560 estados alcançáveis (fase de jogo, true count 0). Cada mão mal jogada custa mais do que a contagem rende. A estratégia de aposta sozinha já lucra (3 erros padrão acima de 0).

**Próximo passo:** treinos de 15 milhões de passos, para a jogada melhorar, sem vigilância (`gamma = 0,9`) e com vigilância (`casino`, `threshold = 0,3`, `gamma = 0,995`, como o plano manda para o treino com vigilância), ambos com `ent_coef = 0,01`.

## Extra 4 (fora do plano): treinos de 15 milhões de passos

Mesmo `ent_coef = 0,01` do Extra 3, três vezes mais passos. Sem vigilância (`gamma = 0,9`) e com a vigilância padrão (`casino`, `threshold = 0,3`, `gamma = 0,995`, como o plano manda para o treino com vigilância):

```bash
.venv/bin/python -m blackjack.train --env casino_unwatched --algo ppo --seed 0 --timesteps 15000000 --n-envs 8 --hp gamma=0.9 --hp ent_coef=0.01 --tag ent0.01-15m --eval-freq 500000 --eval-episodes 200
.venv/bin/python -m blackjack.train --env casino --algo ppo --seed 0 --timesteps 15000000 --n-envs 8 --hp gamma=0.995 --hp ent_coef=0.01 --tag ent0.01-15m --eval-freq 500000 --eval-episodes 200
.venv/bin/python -m blackjack.evaluate --env <ambiente> --algo ppo --seed 0 --episodes 4000 --tag ent0.01-15m [--stochastic]
```

4000 sessões, seed de avaliação 10000:

| Treino | Avaliação | Lucro médio por sessão | Erro padrão | Expulsão | Mãos jogadas |
| --- | --- | --- | --- | --- | --- |
| Sem vigilância, 5M (Extra 3) | determinística | -0,88 | 0,18 | — | 300 |
| Sem vigilância, 15M | determinística | -2,76 | 0,32 | — | 300 |
| Sem vigilância, 15M: apostas do agente + jogada ótima | determinística | -1,32 | 0,32 | — | 300 |
| Com vigilância, 15M | determinística | -0,57 | 0,15 | 100% | 34 |
| Com vigilância, 15M | estocástica | -1,90 | 0,29 | — | — |
| Com vigilância, 15M: apostas do agente + jogada ótima | determinística | -0,14 | 0,15 | 100% | 35 |
| Referência: melhor regra fixa com vigilância (Extra 1) | — | +0,9 a +1,2 | 0,3 a 0,4 | ~100% | 42 a 51 |

Jogada igual à ótima (fase de jogo, true count 0, 560 estados): 79% sem vigilância e 72% com vigilância, contra 84% no treino de 5M.

Leitura:
- **Mais passos pioraram o treino sem vigilância.** Com 5M, a aposta seguia a contagem (só +2 a +5). Com 15M, a política determinística aposta 1 ou 2 em contagens de -5 a +5, sem padrão claro. As apostas sozinhas, com a jogada ótima, já perdem (-1,32). A curva oscila entre -15 e -4 nos últimos 5 milhões de passos: o treino não convergiu e perdeu o que tinha aprendido.
- **Com vigilância, o agente é expulso em todas as sessões** e ainda perde dinheiro. Ele não chegou à melhor regra fixa ("contar e ser pego", ~+1 por sessão). A aposta muda com a faixa de suspeita, mas sem um padrão que proteja da expulsão.
- **A jogada não melhorou com mais passos** (72% a 79% contra 84%). A fase de jogo divide a rede com a fase de aposta, e o ruído das apostas grandes (até 8 × 2 por mão) domina o gradiente.
- **Uma hipótese, não testada:** a observação de suspeita multiplica por 5 os estados da fase de aposta. Sem vigilância ela não carrega informação útil, e o agente gasta treino a aprender apostas diferentes para cada faixa.

**Conclusão da Tarefa F:** com a vigilância padrão, não existe regra fixa que lucre sem ser pega (Extra 1), e o PPO, com 1 seed, também não encontrou a melhor regra que é pega. O caminho de aprendizagem que chegou mais perto foi o de 5M com `ent_coef = 0,01` (Extra 3): nesse treino, e só nesse, a aposta seguiu a contagem, mas o agente não jogou as mãos bem o bastante para lucrar.
