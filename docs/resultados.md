# Resultados (Tarefa I)

*Critérios fixados em 12/12/2026, antes do primeiro treino. Os resultados entram abaixo, depois dos treinos, sem alterar esta parte.*

## Critérios, fixados antes dos treinos

### O que se corre

- **Treino:** 6 ambientes (`original`, `hit_penalty`, `dealer_h17`, `double_down`, `finite_deck`, `card_counting`) × {PPO, A2C, DQN} × 5 seeds (0 a 4), 200 mil passos, hiperparâmetros padrão do SB3: 90 treinos. Mais 5 do PPO no `double_down` com `ent_coef=0.01` (tag `ent0.01`), porque foi melhor no ajuste ([hiperparametros.md](hiperparametros.md)). O A2C fica só com os padrões.
- **Avaliação:** 1 milhão de mãos por modelo, política determinística, medida pelo dinheiro real de cada mão (`game_reward`).
- **Referências:** política ótima por programação dinâmica (`original`, `hit_penalty`, `dealer_h17`, `double_down`) e basic strategy (`original`, `hit_penalty`, `dealer_h17`, `finite_deck`). A referência do `card_counting` é a basic strategy avaliada no `finite_deck`, que tem o mesmo jogo.
- **Desafios (Tarefa E):** os 15 modelos do `original`, sem retreinar, e a basic strategy, nos 3 desafios com p em {0; 0,1; 0,25; 0,5} e 1 milhão de mãos cada.

### Desvios ao plano

1. **Casino fora do treino completo.** `casino`, `casino_hidden` e `casino_unwatched` não entram nos 90 treinos: nem 5 a 15 milhões de passos deram lucro e cada episódio tem até 300 mãos. Entram como caso de estudo, com os números de [casino.md](casino.md), que vêm de 1 só seed de treino.
2. **Seed de avaliação 10000 + s**, em vez de 10000 para todos. O modelo da seed de treino `s` joga as mãos da seed de avaliação 10000 + `s`.
   - **Porquê:** com as mesmas mãos para as 5 seeds, a sorte dessas mãos é comum ao grupo e não aparece na variação entre seeds, por isso o t de Welch não a vê. Medimos uma correlação de cerca de 0,8 entre três modelos PPO nas mesmas mãos (12 conjuntos de 100 mil mãos). Com 1 milhão de mãos, essa sorte ronda 0,1 p.p. por ambiente, contra efeitos esperados de 0,22 p.p. (`dealer_h17`) e no máximo 0,19 p.p. (contagem).
   - **O que se mantém:** na mesma seed, os três algoritmos e as referências jogam a partir da mesma seed de avaliação. As referências jogam os 5 conjuntos.
3. **Curvas de aprendizagem com 50 mil mãos por ponto**, em vez de 10 mil, e com a mesma seed 10000 + `s`. O erro padrão de cada ponto desce de ~1 p.p. para ~0,4 p.p. O `train.py` ganha para isto um parâmetro opcional `eval_seed`, com o valor antigo (10000) por omissão.

### Como se decide um veredito

- **Vereditos possíveis:** "confirmada" ou "refutada" só com p < 0,05 **e** diferença acima de 2 erros padrão. Nos outros casos, "dentro do ruído", o que **não** quer dizer que sejam iguais.
- **Entre grupos de seeds:** t de Welch bilateral sobre as 5 médias por seed, com a diferença e o IC de 95%.
- **Modelo contra referência fixa:** diferença acima de 2 erros padrão.
- **Que algoritmo decide:** o PPO, que é o algoritmo principal ([escolha-algoritmo.md](escolha-algoritmo.md)). O DQN e o A2C são reportados ao lado.
- **Hipóteses do tipo "não muda":** um teste não prova igualdade. Diferença significativa dá "refutada"; caso contrário, "dentro do ruído, compatível com a hipótese".
- **Seeds más não se excluem.** Se a média enganar, mostram-se os valores por seed. "Presa em parar sempre" quer dizer que a política escolhe parar em todos os estados alcançáveis.
- **Testes múltiplos:** os p-valores não são corrigidos. Diz-se quantos testes foram feitos.

### Medida de cada hipótese

| Hipótese | Medida | Critério |
| --- | --- | --- |
| A1. A penalidade faz o agente parar mais cedo | N.º dos 280 estados alcançáveis em que pede carta, `hit_penalty` contra `original` | Confirmada se for menor (Welch). A política ótima prevê menos 18 |
| A2. O retorno real piora um pouco | Retorno por mão, `hit_penalty` contra `original` | Confirmada se for menor (Welch) |
| B1. Com H17 o retorno cai cerca de 0,2 p.p. | Retorno por mão, `dealer_h17` contra `original` | Confirmada se for menor (Welch). Compara-se o IC com a previsão de −0,22 p.p. |
| B2. Com H17 a política não muda | N.º dos 280 estados diferentes da política ótima, que é a mesma nos dois jogos | Refutada se houver diferença (Welch) |
| C1. Dobra com 10 ou 11 contra cartas fracas do dealer | Fração dobrada na primeira decisão nos 10 estados: soma dura de 10 ou 11 contra dealer 2 a 6 | Confirmada se o IC de 95% entre seeds ficar acima de 50%; refutada se ficar abaixo |
| C2. O retorno melhora com a ação de dobrar | Retorno por mão, `double_down` contra `original`, PPO com os padrões | Confirmada se for maior (Welch). O `ent_coef=0.01` é reportado à parte |
| D. Ver a contagem melhora o retorno | Retorno por mão, `card_counting` contra `finite_deck` | Confirmada se for maior (Welch) |
| E1. Dealer trapaceiro: cai de forma proporcional a p | Perda face a p = 0, por seed, dividida por p, para p = 0,1, 0,25 e 0,5 | Queda: perda acima de 0. Proporcional: perda/p não difere entre os valores de p |
| E2. Baralho viciado: o retorno cai, e o agente pede carta de menos | Perda face a p = 0; n.º de estados em que pede carta contra a política ótima desse baralho | Queda: perda acima de 0. Pede de menos: menos estados do que a ótima |
| E3. Empate é derrota: cai cerca de p × taxa de empate | Perda face a p = 0, contra p × taxa de empate medida com p = 0 | Compatível se a diferença ficar dentro de 2 erros padrão |
| E4. PPO ou DQN aguenta melhor | Perda entre p = 0 e p = 0,5, por seed | Welch entre algoritmos |
| F. No casino o agente varia a aposta, disfarça e lucra mais do que as três regras fixas | Números de [casino.md](casino.md) | O veredito vale só para o modelo treinado (1 seed) e não se generaliza |

"A política não muda" nos desafios é verdade por construção, porque não há retreino. Não conta como resultado.

### Rapidez de aprendizagem

- **Medida principal:** a média dos pontos da curva de cada treino (um a cada 10 mil passos). É o que entra nos testes.
- **Medida descritiva:** o primeiro ponto a partir do qual a curva fica, até ao fim do treino, a menos de **2 p.p.** e a menos de **1 p.p.** da referência. A referência (política ótima onde existir, basic strategy nos outros) joga as mesmas 50 mil mãos. Se um treino nunca lá chegar, escreve-se "não chegou".

---

# Resultados

*Treinos, referências e desafios corridos em 12/12/2026 com Python 3.12.3, stable-baselines3 2.9.2, gymnasium 1.4.0 e torch 2.15.0 (CPU). Comandos: `python -m blackjack.run_all --jobs 6` e depois `--stages challenges`. Tabelas e figuras: [notebooks/resultados.ipynb](../notebooks/resultados.ipynb), que só lê os CSVs.*

## Resumo

1. **Perder pouco é o máximo possível.** A melhor política no `original` perde 0,0431 por mão e ganha ~43% das mãos. O PPO fica a 0,20 p.p. dela.
2. **O PPO foi o algoritmo mais eficaz.** Ficou mais perto da referência do que o DQN em 5 dos 6 ambientes. Em 3 deles a diferença tem p < 0,05, tal como em 4 contra o A2C, mas sem correção para tantos testes (ver Limites). A exceção é a penalidade por carta, em que o DQN perde menos dinheiro (ver A2).
3. **A penalidade de −0,1 por carta foi o que mais mudou o PPO.** Fê-lo parar em mais 35 dos 280 estados e custou-lhe 2,0 p.p. de dinheiro real. O valor foi escolhido por nós: já na política ótima custa 0,91 p.p., contra 0,22 do H17. Com outro valor, a ordem podia ser outra.
4. **Só no PPO vimos melhoria com a ação de dobrar.** Ganhou 0,54 p.p. dos 1,25 possíveis. No DQN e no A2C a diferença ficou dentro do ruído.
5. **Ver a contagem não deu ganho mensurável.** O ganho máximo possível (~0,19 p.p.) é menor do que o que 5 seeds conseguem detetar (~0,43 p.p.).
6. **O A2C falha de vez em quando por completo.** 2 dos 30 treinos acabaram presos em "parar sempre".

## Vereditos

O veredito é o do PPO. Diferenças de retorno em p.p. (1 p.p. = 0,01 por mão), com o IC de 95% entre seeds.

| Hipótese | Número que a testa (PPO) | p | Figura | Veredito | DQN e A2C |
| --- | --- | --- | --- | --- | --- |
| **A1.** Com a penalidade para mais cedo | Pede carta em 129,8 estados, contra 164,6: −34,8 [−41,9; −27,7]. A ótima prevê −18 | < 0,0001 | [mapa](figuras/mapa_hit_penalty.png) | **Confirmada** | DQN confirmada (−16,0; p = 0,0009); A2C dentro do ruído (p = 0,29) |
| **A2.** Com a penalidade o retorno real piora | −2,01 [−2,75; −1,28] | 0,0014 | [efeito](figuras/efeito_customizacoes.png) | **Confirmada** | DQN (+0,45; p = 0,13) e A2C (−2,89; p = 0,30) dentro do ruído |
| **B1.** Com H17 o retorno cai ~0,2 p.p. | −0,59 [−1,02; −0,16]; a previsão de −0,22 cabe no IC | 0,0181 | [efeito](figuras/efeito_customizacoes.png) | **Confirmada** | Dentro do ruído: DQN −0,54 (p = 0,08); A2C −0,58 (p = 0,12) |
| **B2.** Com H17 a política não muda | Estados diferentes da ótima: 17,8, contra 8,6: +9,2 [+3,3; +15,1] | 0,0107 | [mapa](figuras/mapa_dealer_h17.png) | **Refutada** no PPO (ver leitura) | Dentro do ruído, compatíveis: DQN +1,8 (p = 0,37); A2C −0,8 (p = 0,88) |
| **C1.** Dobra com 10 ou 11 contra dealer 2 a 6 | Dobra em 100% dos 10 estados, nas 5 seeds | — | [mapa](figuras/mapa_double_down.png) | **Confirmada** | DQN 80% [46%; 114%], dentro do ruído; A2C 0% nas 5 seeds, refutada |
| **C2.** Com a ação de dobrar o retorno melhora | +0,54 [+0,22; +0,87] | 0,0078 | [efeito](figuras/efeito_customizacoes.png) | **Confirmada** | Dentro do ruído: DQN −0,15 (p = 0,72); A2C −2,50 (p = 0,37) |
| **D.** Ver a contagem melhora o retorno | −0,14 [−0,57; +0,29] | 0,4539 | [efeito](figuras/efeito_customizacoes.png) | **Dentro do ruído** | Dentro do ruído: DQN −0,03 (p = 0,88); A2C +0,27 (p = 0,57) |
| **E1.** Dealer trapaceiro: cai em proporção a p | Com p = 0,5 perde 10,52 [9,97; 11,06]. Perda/p: 21,8, 21,6 e 21,0 | 0,33 a 0,76 entre valores de p | [desafios](figuras/desafios.png) | **Queda confirmada**; proporção dentro do ruído, compatível | Igual nos dois |
| **E2.** Baralho viciado: cai, e pede carta de menos | Com p = 0,5 perde 1,65 [1,37; 1,94]. Pede carta em 164,6 [161,6; 167,6] estados; a ótima desse baralho pede em 181 | — | [desafios](figuras/desafios.png) | **Confirmada** | DQN: queda dentro do ruído (0,36 [−0,05; 0,76]) e pede carta em 178,8; A2C: queda confirmada (0,88), pede em 163,0 [145,2; 180,8] |
| **E3.** Empate é derrota: cai ~p × taxa de empate | Com p = 0,5 perde 4,51, contra 4,45 previstos: +0,06 [−0,01; +0,12] | — | [desafios](figuras/desafios.png) | **Queda confirmada**; valor previsto dentro do ruído (ver leitura) | DQN compatível; A2C fora do previsto por 0,08 p.p. |
| **E4.** PPO ou DQN aguenta melhor | Com p = 0,5 o DQN perde menos 1,52 (trapaceiro) e menos 1,30 (viciado), e mais 0,24 (empate) | 0,0006; 0,0001; 0,0077 | [desafios](figuras/desafios.png) | **Depende do desafio:** DQN nos dois primeiros, PPO no terceiro | Ver tabela E4 |
| **F.** No casino varia a aposta, disfarça e lucra mais do que as regras fixas | Com vigilância: −0,57 ± 0,15 por sessão e 100% de expulsões; não apostar dá 0 | — | — | **Refutada só para este modelo** (1 seed) | Não treinados |

"A política não muda" em E3 é verdade por construção, porque não há retreino, e não conta como resultado.

## Leitura de cada hipótese

### A. Penalidade por carta

- **O PPO travou mais do que devia.** Parou em mais 35 estados, quando a política ótima do jogo com penalidade só para em mais 18. Por isso perde mais (−2,01 p.p.) do que a ótima perderia (−0,91 p.p.).
- **O DQN perde menos dinheiro porque liga menos à penalidade.** Pede 0,69 cartas por mão, contra 0,44 do PPO e 0,52 da ótima. Na recompensa com que treinaram, que conta a penalidade, o PPO é melhor: −0,1091 contra −0,1170 (+0,79 p.p., p = 0,0034; análise exploratória).
- **A referência deste ambiente não é um teto em dinheiro real.** É a política ótima do objetivo penalizado (−0,0523 por mão). A basic strategy, que ignora a penalidade, faz −0,0431. Por isso o DQN aparece "acima" da referência.
- **Uma seed do A2C (a 3) ficou presa em "parar sempre"** (−0,1844). As outras quatro vão de −0,0563 a −0,0764.

### B. Dealer H17

- **A queda existe, mas não vem toda da regra.** A regra custa 0,22 p.p. a quem joga de forma ótima. O resto da queda do PPO vem de ele jogar pior neste ambiente: está a 0,55 p.p. da ótima, contra 0,20 p.p. no `original`.
- **O que foi refutado é que o PPO aprende uma política igualmente próxima da ótima.** A política ótima não muda (confirmado pela programação dinâmica). O que mudou foi a distância do PPO a ela, em decisões de fronteira (16 contra 10, 17 e 18 com ás) e em somas raras (4). Não sabemos a causa. Como só um dos três algoritmos o mostra, e fizemos perto de 100 testes, pode ser acaso.

### C. Double down

- **O PPO aprendeu a dobrar onde deve**, e num número de estados parecido com o da ótima (35 a 43 em 270, contra 36).
- **Aproveitou menos de metade do ganho:** +0,54 p.p. dos 1,25 possíveis.
- **`ent_coef=0,01` ajuda:** −0,0365 contra −0,0399 (+0,34 p.p. [+0,02; +0,67], p = 0,0411). **Esta confirmação é fraca:** as seeds 0 a 2 são os mesmos modelos que serviram para escolher este valor (ver Limites). Nas duas seeds novas, a diferença foi de +0,66 e −0,03 p.p.
- **O DQN é irregular:** dobra em 9, 74, 12, 30 e 36 estados, conforme a seed.
- **O A2C quase nunca dobra.** Só uma seed dobra, em 9 estados, e nenhum é dos 10 testados. A seed 4 ficou presa em "parar sempre" (−0,1824).

### D. Contagem de cartas

- **O teste não tinha força para ver este efeito.** O ganho máximo possível ronda 0,19 p.p. (estimativa do plano), e com a variação que houve entre seeds só diferenças acima de ~0,43 p.p. dariam p < 0,05. O resultado não mostra que a contagem seja inútil.
- **O PPO usa a contagem, e no sentido certo.** Com muitas cartas altas no baralho (true count +5) para com 12 contra dealer 3 a 6; com true count 0 ou −5 pede carta ([mapa](figuras/mapa_contagem_por_count.png)). Mas também erra: com +5 para com 5 ou 6 contra algumas cartas baixas do dealer, onde pedir carta é sempre melhor.
- **O estado custa mais a aprender:** são 3080 estados alcançáveis, contra 280.

### E. Desafios, sem retreinar

- **Dealer trapaceiro é o mais duro:** com p = 0,5, o PPO passa de −0,045 para −0,151 por mão.
- **Baralho viciado é o mais suave.** Dos 1,65 p.p. que o PPO perde com p = 0,5, 0,87 são inevitáveis, porque a própria política ótima desse baralho passa de −0,0431 para −0,0518. O PPO já pedia carta em menos estados do que a ótima no jogo normal (164,6 contra 170), por isso nem toda a falta vem do desafio.
- **O DQN aguenta melhor os dois primeiros.** Com p = 0,5 chega a ter mais retorno do que o PPO (+0,84 e +0,62 p.p.; exploratório). Hipótese não testada: o DQN pede carta em mais estados, o que ajuda quando há menos cartas 10 ou quando parar vale menos.
- **E3 falha o critério por pouco.** A regra era "compatível até 2 erros padrão", e o PPO fica entre 2,1 e 2,5; sem p < 0,05 também não é refutada. O desvio é de 0,06 p.p. em 4,5. Em valor esperado, a perda é exatamente p × taxa de empate, pela forma como o desafio é feito. Por isso lemos estes desvios, incluindo o do A2C (p < 0,05), como sorte das mãos: os jogos com p = 0 e com p > 0 usam sequências de cartas diferentes.

### F. Casino (caso de estudo, 1 seed)

Os números vêm de [casino.md](casino.md). O treino custa 5 a 15 milhões de passos e só há uma seed, por isso **nada daqui se generaliza**.

- **Só 1 de 3 treinos sem vigilância apostou conforme a contagem:** o de 5 milhões de passos com `ent_coef=0,01`, que só aposta com true count de +2 a +5 (na faixa de suspeita 0, a única que a tabela mostra). Com `ent_coef=0`, aprendeu a nunca apostar (lucro 0). Com 15 milhões de passos, a aposta deixou de seguir a contagem (−2,76 ± 0,32).
- **Nenhum lucrou.** O que seguiu a contagem perdeu 0,88 ± 0,18 por sessão. Com as mesmas apostas e a jogada ótima daria +0,51 ± 0,17, por isso o que falha é a forma de jogar a mão.
- **Não disfarçou:** com vigilância, 15 milhões de passos deram −0,57 ± 0,15 por sessão e expulsão em 100% delas.

## Retorno final

| Ambiente | Algoritmo | Retorno | Desvio entre seeds (p.p.) | IC 95% | Distância à referência (p.p.) | Por seed (0 a 4) | Seeds presas em parar sempre |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original | PPO | −0,0453 | 0,09 | [−0,0465; −0,0442] | −0,20 [−0,28; −0,11] | −0,0461 / −0,0442 / −0,0450 / −0,0450 / −0,0464 | — |
| Original | DQN | −0,0521 | 0,52 | [−0,0586; −0,0456] | −0,87 [−1,51; −0,24] | −0,0535 / −0,0501 / −0,0486 / −0,0606 / −0,0478 | — |
| Original | A2C | −0,0591 | 0,61 | [−0,0666; −0,0516] | −1,57 [−2,37; −0,77] | −0,0534 / −0,0568 / −0,0646 / −0,0542 / −0,0666 | — |
| Penalidade por carta | PPO | −0,0655 | 0,60 | [−0,0728; −0,0581] | −1,23 [−1,91; −0,54] | −0,0735 / −0,0670 / −0,0587 / −0,0604 / −0,0676 | — |
| Penalidade por carta | DQN | −0,0476 | 0,23 | [−0,0505; −0,0447] | +0,56 [+0,36; +0,76] | −0,0489 / −0,0457 / −0,0495 / −0,0445 / −0,0494 | — |
| Penalidade por carta | A2C | −0,0880 | 5,45 | [−0,1557; −0,0204] | −3,48 [−10,34; +3,37] | −0,0563 / −0,0764 / −0,0646 / −0,1844 / −0,0584 | 3 |
| Dealer H17 | PPO | −0,0512 | 0,35 | [−0,0556; −0,0469] | −0,55 [−0,98; −0,11] | −0,0532 / −0,0469 / −0,0543 / −0,0479 / −0,0538 | — |
| Dealer H17 | DQN | −0,0575 | 0,26 | [−0,0607; −0,0543] | −1,18 [−1,50; −0,85] | −0,0588 / −0,0585 / −0,0606 / −0,0550 / −0,0548 | — |
| Dealer H17 | A2C | −0,0649 | 0,42 | [−0,0701; −0,0597] | −1,91 [−2,42; −1,40] | −0,0654 / −0,0635 / −0,0589 / −0,0662 / −0,0704 | — |
| Double down | PPO | −0,0399 | 0,27 | [−0,0432; −0,0366] | −0,88 [−1,23; −0,53] | −0,0407 / −0,0379 / −0,0400 / −0,0438 / −0,0370 | — |
| Double down | PPO (ent_coef = 0,01) | −0,0365 | 0,10 | [−0,0377; −0,0352] | −0,54 [−0,67; −0,40] | −0,0371 / −0,0350 / −0,0357 / −0,0372 / −0,0373 | — |
| Double down | DQN | −0,0537 | 0,75 | [−0,0629; −0,0444] | −2,26 [−3,21; −1,30] | −0,0536 / −0,0524 / −0,0446 / −0,0654 / −0,0523 | — |
| Double down | A2C | −0,0841 | 5,52 | [−0,1526; −0,0156] | −5,30 [−12,16; +1,57] | −0,0551 / −0,0665 / −0,0577 / −0,0585 / −0,1824 | 4 |
| Baralho finito | PPO | −0,0452 | 0,35 | [−0,0495; −0,0409] | −0,35 [−0,77; +0,07] | −0,0478 / −0,0431 / −0,0435 / −0,0498 / −0,0416 | — |
| Baralho finito | DQN | −0,0487 | 0,27 | [−0,0521; −0,0454] | −0,71 [−1,06; −0,35] | −0,0491 / −0,0484 / −0,0460 / −0,0531 / −0,0472 | — |
| Baralho finito | A2C | −0,0574 | 0,85 | [−0,0680; −0,0467] | −1,57 [−2,67; −0,46] | −0,0559 / −0,0702 / −0,0609 / −0,0505 / −0,0493 | — |
| Contagem de cartas | PPO | −0,0466 | 0,17 | [−0,0487; −0,0444] | −0,49 [−0,73; −0,25] | −0,0470 / −0,0493 / −0,0452 / −0,0450 / −0,0463 | — |
| Contagem de cartas | DQN | −0,0490 | 0,31 | [−0,0529; −0,0452] | −0,73 [−1,10; −0,37] | −0,0496 / −0,0496 / −0,0490 / −0,0441 / −0,0528 | — |
| Contagem de cartas | A2C | −0,0546 | 0,58 | [−0,0618; −0,0475] | −1,29 [−1,94; −0,64] | −0,0601 / −0,0527 / −0,0553 / −0,0458 / −0,0593 | — |

Figuras: [original](figuras/retorno_original.png), [hit_penalty](figuras/retorno_hit_penalty.png), [dealer_h17](figuras/retorno_dealer_h17.png), [double_down](figuras/retorno_double_down.png), [finite_deck](figuras/retorno_finite_deck.png), [card_counting](figuras/retorno_card_counting.png).

### Referências

| Ambiente | Política | Retorno por mão | IC 95% (5 conjuntos de mãos) | Valor exato | Vitórias | Empates |
| --- | --- | --- | --- | --- | --- | --- |
| Original | Ótima | −0,0434 | [−0,0442; −0,0425] | −0,0431 | 43,3% | 9,1% |
| Original | Basic strategy | −0,0434 | [−0,0442; −0,0425] |  | 43,3% | 9,1% |
| Penalidade por carta | Ótima | −0,0532 | [−0,0543; −0,0521] | −0,0523 | 43,3% | 8,0% |
| Penalidade por carta | Basic strategy | −0,0434 | [−0,0442; −0,0425] |  | 43,3% | 9,1% |
| Dealer H17 | Ótima | −0,0458 | [−0,0463; −0,0453] | −0,0453 | 43,2% | 9,1% |
| Dealer H17 | Basic strategy | −0,0458 | [−0,0463; −0,0453] |  | 43,2% | 9,1% |
| Double down | Ótima | −0,0311 | [−0,0320; −0,0302] | −0,0306 | 43,2% | 9,0% |
| Baralho finito | Basic strategy | −0,0417 | [−0,0427; −0,0407] |  | 43,4% | 9,0% |

**Vitórias:** no `original`, nenhuma política ganha mais de 43,5% das mãos (`max_win_rate` em [analysis.py](../blackjack/analysis.py), conta exata). O tutorial da cadeira dá dois valores: 42–45% de vitórias numa célula, o que bate certo com os nossos, e cerca de 49% noutra. Os 49%, e o retorno entre −0,02 e +0,01 que também indica, não são possíveis com estas regras.

**Vitórias e empates dos agentes** (média das 5 seeds, colunas `win_rate` e `draw_rate` de `results/eval/`; parâmetros padrão)

| Ambiente | PPO | DQN | A2C |
| --- | --- | --- | --- |
| Original | 43,3% / 8,9% | 42,7% / 9,4% | 42,5% / 9,2% |
| Penalidade por carta | 42,9% / 7,7% | 43,1% / 9,0% | 41,5% / 8,2% |
| Dealer H17 | 43,1% / 8,6% | 42,3% / 9,6% | 42,2% / 9,1% |
| Double down | 43,1% / 8,5% | 41,9% / 9,4% | 41,6% / 8,3% |
| Baralho finito | 43,3% / 8,9% | 42,9% / 9,3% | 42,5% / 9,3% |
| Contagem de cartas | 43,3% / 8,8% | 42,9% / 9,3% | 42,6% / 9,4% |

No `original`, o PPO ganha tantas mãos como a política ótima (43,3%), mas empata um pouco menos (8,9% contra 9,1%). Na penalidade e no double down, a média do A2C inclui uma seed presa em "parar sempre".

### Customizado contra original

| Comparação | Algoritmo | Diferença (p.p.) | IC 95% | p (Welch) | Significativa |
| --- | --- | --- | --- | --- | --- |
| Penalidade por carta − Original | PPO | −2,01 | [−2,75; −1,28] | 0,0014 | sim |
| Penalidade por carta − Original | DQN | +0,45 | [−0,19; +1,09] | 0,1320 | não |
| Penalidade por carta − Original | A2C | −2,89 | [−9,63; +3,85] | 0,3017 | não |
| Dealer H17 − Original | PPO | −0,59 | [−1,02; −0,16] | 0,0181 | sim |
| Dealer H17 − Original | DQN | −0,54 | [−1,18; +0,10] | 0,0845 | não |
| Dealer H17 − Original | A2C | −0,58 | [−1,36; +0,20] | 0,1223 | não |
| Double down − Original | PPO | +0,54 | [+0,22; +0,87] | 0,0078 | sim |
| Double down − Original | PPO (ent_coef = 0,01) | +0,89 | [+0,75; +1,03] | < 0,0001 | sim |
| Double down − Original | DQN | −0,15 | [−1,11; +0,81] | 0,7178 | não |
| Double down − Original | A2C | −2,50 | [−9,32; +4,33] | 0,3701 | não |
| Baralho finito − Original | PPO | +0,02 | [−0,41; +0,44] | 0,9275 | não |
| Baralho finito − Original | DQN | +0,34 | [−0,31; +0,98] | 0,2462 | não |
| Baralho finito − Original | A2C | +0,17 | [−0,93; +1,28] | 0,7217 | não |
| Contagem de cartas − Baralho finito | PPO | −0,14 | [−0,57; +0,29] | 0,4539 | não |
| Contagem de cartas − Baralho finito | DQN | −0,03 | [−0,45; +0,40] | 0,8807 | não |
| Contagem de cartas − Baralho finito | A2C | +0,27 | [−0,82; +1,36] | 0,5711 | não |

### Algoritmos dois a dois

| Ambiente | Comparação | Diferença (p.p.) | IC 95% | p (Welch) | Significativa |
| --- | --- | --- | --- | --- | --- |
| Original | PPO − A2C | +1,38 | [+0,63; +2,13] | 0,0066 | sim |
| Original | PPO − DQN | +0,68 | [+0,03; +1,32] | 0,0429 | sim |
| Original | DQN − A2C | +0,70 | [−0,13; +1,53] | 0,0886 | não |
| Penalidade por carta | PPO − A2C | +2,26 | [−4,48; +9,00] | 0,4078 | não |
| Penalidade por carta | PPO − DQN | −1,78 | [−2,51; −1,06] | 0,0013 | sim |
| Penalidade por carta | DQN − A2C | +4,04 | [−2,72; +10,80] | 0,1724 | não |
| Dealer H17 | PPO − A2C | +1,37 | [+0,80; +1,93] | 0,0006 | sim |
| Dealer H17 | PPO − DQN | +0,63 | [+0,17; +1,09] | 0,0136 | sim |
| Dealer H17 | DQN − A2C | +0,73 | [+0,21; +1,26] | 0,0135 | sim |
| Double down | PPO − A2C | +4,42 | [−2,43; +11,26] | 0,1479 | não |
| Double down | PPO − DQN | +1,38 | [+0,46; +2,29] | 0,0117 | sim |
| Double down | DQN − A2C | +3,04 | [−3,78; +9,86] | 0,2869 | não |
| Baralho finito | PPO − A2C | +1,22 | [+0,17; +2,26] | 0,0297 | sim |
| Baralho finito | PPO − DQN | +0,36 | [−0,10; +0,82] | 0,1101 | não |
| Baralho finito | DQN − A2C | +0,86 | [−0,18; +1,91] | 0,0868 | não |
| Contagem de cartas | PPO − A2C | +0,80 | [+0,10; +1,51] | 0,0330 | sim |
| Contagem de cartas | PPO − DQN | +0,25 | [−0,14; +0,63] | 0,1725 | não |
| Contagem de cartas | DQN − A2C | +0,56 | [−0,15; +1,27] | 0,1042 | não |

## Aprendizagem

Figuras: [todos os ambientes](figuras/curvas_todos.png), ou um a um em `figuras/curva_<ambiente>.png`.

- **O DQN parte de um ponto alto.** Aos 10 mil passos já está entre −0,05 e −0,06, quando o PPO ainda está entre −0,11 e −0,15. Depois quase não melhora.
- **O PPO começa mais abaixo, mas passa o DQN** entre os 40 e os 60 mil passos, exceto na penalidade.
- **As mudanças também afetaram a aprendizagem.** Na média da curva, com a penalidade o PPO fica a 2,51 p.p. da referência, contra 1,18 no `original` (p < 0,0001). Com a ação de dobrar, o DQN fica mais 1,59 p.p. longe (p = 0,0027) e o A2C mais 6,55 (p = 0,0211). No H17 não há diferença significativa.
- **Na medida principal (média da curva), PPO e DQN não se distinguem** em 5 dos 6 ambientes. O A2C é o mais lento: fica abaixo do DQN nos 6 e abaixo do PPO em 4, com significância.

| Ambiente | Algoritmo | Média da curva | IC 95% | Distância média à referência (p.p.) | Passos até 2 p.p. (seeds 0 a 4) | Passos até 1 p.p. (seeds 0 a 4) |
| --- | --- | --- | --- | --- | --- | --- |
| Original | PPO | −0,0529 | [−0,0585; −0,0473] | −1,18 | 20k / 60k / 30k / 30k / 20k | 70k / 160k / 50k / 160k / 50k |
| Original | DQN | −0,0511 | [−0,0572; −0,0451] | −1,01 | 150k / 80k / 130k / 50k / 10k | 200k / 200k / 150k / não chegou / 70k |
| Original | A2C | −0,0647 | [−0,0735; −0,0559] | −2,36 | 190k / não chegou / não chegou / 160k / não chegou | não chegou / não chegou / não chegou / não chegou / não chegou |
| Penalidade por carta | PPO | −0,0788 | [−0,0857; −0,0720] | −2,51 | não chegou / 150k / 140k / 70k / 140k | não chegou / não chegou / não chegou / 190k / não chegou |
| Penalidade por carta | DQN | −0,0492 | [−0,0545; −0,0438] | +0,45 | 10k / 10k / 10k / 10k / 10k | 60k / 10k / 10k / 10k / 10k |
| Penalidade por carta | A2C | −0,1140 | [−0,1715; −0,0564] | −6,03 | 180k / não chegou / 160k / não chegou / 50k | 200k / não chegou / não chegou / não chegou / não chegou |
| Dealer H17 | PPO | −0,0595 | [−0,0650; −0,0539] | −1,52 | 30k / 50k / 40k / 40k / 40k | 180k / 190k / 180k / 90k / 50k |
| Dealer H17 | DQN | −0,0570 | [−0,0650; −0,0489] | −1,27 | 160k / não chegou / 10k / 90k / 60k | não chegou / não chegou / não chegou / não chegou / 190k |
| Dealer H17 | A2C | −0,0693 | [−0,0779; −0,0606] | −2,50 | não chegou / não chegou / 170k / não chegou / não chegou | não chegou / não chegou / não chegou / não chegou / não chegou |
| Double down | PPO | −0,0517 | [−0,0613; −0,0421] | −2,15 | 40k / 70k / 30k / não chegou / 40k | 160k / não chegou / não chegou / não chegou / 150k |
| Double down | PPO (ent_coef = 0,01) | −0,0472 | [−0,0522; −0,0421] | −1,69 | 30k / 110k / 30k / 50k / 50k | 90k / não chegou / 180k / 160k / 50k |
| Double down | DQN | −0,0562 | [−0,0653; −0,0471] | −2,59 | não chegou / não chegou / não chegou / não chegou / 190k | não chegou / não chegou / não chegou / não chegou / não chegou |
| Double down | A2C | −0,1193 | [−0,1761; −0,0626] | −8,91 | não chegou / não chegou / não chegou / não chegou / não chegou | não chegou / não chegou / não chegou / não chegou / não chegou |
| Baralho finito | PPO | −0,0530 | [−0,0555; −0,0505] | −1,16 | 90k / 30k / 30k / 30k / 30k | 200k / 160k / 40k / 40k / 120k |
| Baralho finito | DQN | −0,0504 | [−0,0557; −0,0451] | −0,90 | 10k / 160k / 10k / 10k / 110k | não chegou / não chegou / 110k / 200k / 180k |
| Baralho finito | A2C | −0,0631 | [−0,0649; −0,0612] | −2,17 | não chegou / não chegou / 200k / 170k / 180k | não chegou / não chegou / não chegou / não chegou / não chegou |
| Contagem de cartas | PPO | −0,0548 | [−0,0565; −0,0531] | −1,34 | 50k / não chegou / 30k / 30k / 50k | 160k / não chegou / 50k / 180k / 130k |
| Contagem de cartas | DQN | −0,0519 | [−0,0569; −0,0468] | −1,05 | 170k / 20k / 10k / 10k / 10k | não chegou / não chegou / 200k / 80k / não chegou |
| Contagem de cartas | A2C | −0,0776 | [−0,1016; −0,0535] | −3,62 | 190k / não chegou / 140k / 140k / não chegou | não chegou / não chegou / 190k / 200k / não chegou |

**Média da curva, algoritmos dois a dois**

| Ambiente | Comparação | Diferença (p.p.) | IC 95% | p (Welch) | Significativa |
| --- | --- | --- | --- | --- | --- |
| Original | PPO − A2C | +1,18 | [+0,29; +2,07] | 0,0168 | sim |
| Original | PPO − DQN | −0,18 | [−0,86; +0,51] | 0,5697 | não |
| Original | DQN − A2C | +1,36 | [+0,45; +2,26] | 0,0093 | sim |
| Penalidade por carta | PPO − A2C | +3,52 | [−2,22; +9,25] | 0,1653 | não |
| Penalidade por carta | PPO − DQN | −2,97 | [−3,70; −2,24] | < 0,0001 | sim |
| Penalidade por carta | DQN − A2C | +6,48 | [+0,74; +12,22] | 0,0349 | sim |
| Dealer H17 | PPO − A2C | +0,98 | [+0,10; +1,86] | 0,0336 | sim |
| Dealer H17 | PPO − DQN | −0,25 | [−1,08; +0,58] | 0,4995 | não |
| Dealer H17 | DQN − A2C | +1,23 | [+0,25; +2,21] | 0,0201 | sim |
| Double down | PPO − A2C | +6,76 | [+1,13; +12,39] | 0,0286 | sim |
| Double down | PPO − DQN | +0,44 | [−0,66; +1,54] | 0,3804 | não |
| Double down | DQN − A2C | +6,32 | [+0,68; +11,95] | 0,0355 | sim |
| Baralho finito | PPO − A2C | +1,01 | [+0,75; +1,27] | < 0,0001 | sim |
| Baralho finito | PPO − DQN | −0,26 | [−0,78; +0,27] | 0,2728 | não |
| Baralho finito | DQN − A2C | +1,27 | [+0,75; +1,79] | 0,0016 | sim |
| Contagem de cartas | PPO − A2C | +2,28 | [−0,12; +4,68] | 0,0581 | não |
| Contagem de cartas | PPO − DQN | −0,29 | [−0,79; +0,21] | 0,1906 | não |
| Contagem de cartas | DQN − A2C | +2,57 | [+0,19; +4,95] | 0,0397 | sim |

**Distância média da curva à referência, customizado contra original**

| Comparação | Algoritmo | Diferença (p.p.) | IC 95% | p (Welch) | Significativa |
| --- | --- | --- | --- | --- | --- |
| Penalidade por carta − Original | PPO | −1,33 | [−1,74; −0,92] | < 0,0001 | sim |
| Penalidade por carta − Original | DQN | +1,46 | [+1,00; +1,92] | < 0,0001 | sim |
| Penalidade por carta − Original | A2C | −3,67 | [−9,42; +2,09] | 0,1530 | não |
| Dealer H17 − Original | PPO | −0,34 | [−0,80; +0,12] | 0,1245 | não |
| Dealer H17 − Original | DQN | −0,27 | [−0,81; +0,28] | 0,2927 | não |
| Dealer H17 − Original | A2C | −0,14 | [−1,24; +0,96] | 0,7726 | não |
| Double down − Original | PPO | −0,97 | [−2,08; +0,15] | 0,0756 | não |
| Double down − Original | DQN | −1,59 | [−2,38; −0,79] | 0,0027 | sim |
| Double down − Original | A2C | −6,55 | [−11,51; −1,59] | 0,0211 | sim |
| Baralho finito − Original | PPO | +0,02 | [−0,56; +0,61] | 0,9286 | não |
| Baralho finito − Original | DQN | +0,10 | [−0,60; +0,81] | 0,7356 | não |
| Baralho finito − Original | A2C | +0,19 | [−0,58; +0,97] | 0,5809 | não |
| Contagem de cartas − Baralho finito | PPO | −0,18 | [−0,81; +0,44] | 0,5160 | não |
| Contagem de cartas − Baralho finito | DQN | −0,15 | [−0,91; +0,62] | 0,6674 | não |
| Contagem de cartas − Baralho finito | A2C | −1,45 | [−3,80; +0,91] | 0,1695 | não |

## Eficácia de cada algoritmo e adequação ao Blackjack

| Ambiente | Algoritmo | Distância final à referência (p.p.) | Distância média durante o treino (p.p.) | Desvio entre seeds (p.p.) | Seeds presas |
| --- | --- | --- | --- | --- | --- |
| Original | PPO | −0,20 | −1,18 | 0,09 | 0 |
| Original | DQN | −0,87 | −1,01 | 0,52 | 0 |
| Original | A2C | −1,57 | −2,36 | 0,61 | 0 |
| Penalidade por carta | PPO | −1,23 | −2,51 | 0,60 | 0 |
| Penalidade por carta | DQN | +0,56 | +0,45 | 0,23 | 0 |
| Penalidade por carta | A2C | −3,48 | −6,03 | 5,45 | 1 |
| Dealer H17 | PPO | −0,55 | −1,52 | 0,35 | 0 |
| Dealer H17 | DQN | −1,18 | −1,27 | 0,26 | 0 |
| Dealer H17 | A2C | −1,91 | −2,50 | 0,42 | 0 |
| Double down | PPO | −0,88 | −2,15 | 0,27 | 0 |
| Double down | DQN | −2,26 | −2,59 | 0,75 | 0 |
| Double down | A2C | −5,30 | −8,91 | 5,52 | 1 |
| Baralho finito | PPO | −0,35 | −1,16 | 0,35 | 0 |
| Baralho finito | DQN | −0,71 | −0,90 | 0,27 | 0 |
| Baralho finito | A2C | −1,57 | −2,17 | 0,85 | 0 |
| Contagem de cartas | PPO | −0,49 | −1,34 | 0,17 | 0 |
| Contagem de cartas | DQN | −0,73 | −1,05 | 0,31 | 0 |
| Contagem de cartas | A2C | −1,29 | −3,62 | 0,58 | 0 |

![Distância de cada algoritmo à referência](figuras/distancia_referencia.png)

| | PPO | DQN | A2C |
| --- | --- | --- | --- |
| **Distância à referência no `original`** | −0,20 p.p., a menor | −0,87 p.p. | −1,57 p.p., a maior |
| **Nos customizados** | O mais próximo em 4 dos 5; a exceção é a penalidade | Segundo em 4 dos 5 | O mais distante nos 5 |
| **Rapidez** | Arranca devagar e passa o DQN | O que arranca melhor, mas estabiliza cedo | O mais lento |
| **Variação entre seeds** | 0,09 a 0,60 p.p. | 0,23 a 0,75 p.p. | 0,42 a 0,85 p.p. sem seeds presas; ~5,5 com uma seed presa |
| **Adequação ao Blackjack** | **Boa.** É a escolha por omissão | **Razoável.** Útil com poucos passos; aproveita mal a ação nova | **Fraca** com estes parâmetros e 200 mil passos |

- **Nenhum algoritmo iguala a política ótima no `original`.** Mesmo o PPO fica abaixo dela por mais de 2 erros padrão (−0,20 p.p. [−0,28; −0,11]).
- **O que torna o Blackjack difícil é a sorte, e não o tamanho.** São 280 estados de decisão e 1 a 3 jogadas por mão, mas o resultado de uma mão varia ~0,95 para diferenças de 0,01 entre políticas.
- **Uma rede neural não é necessária aqui.** A programação dinâmica resolve o jogo original de forma exata. Usamos redes porque o trabalho pede o SB3.
- **PPO contra A2C:** são da mesma família, e o PPO foi melhor e mais estável. É coerente com a ideia de que o *clipping* e as várias épocas ajudam com recompensas ruidosas, mas não o prova: os dois também diferem no tamanho da rodada (2048 contra 5 passos) e na taxa de aprendizagem.

## O que as customizações implicam

| Tipo de mudança | Ambiente | O que aconteceu ao agente |
| --- | --- | --- |
| Recompensa | `hit_penalty` | Com −0,1 por carta, muda muito o comportamento. O agente otimiza o que lhe pagam, não o que queremos, e o PPO exagera |
| Regra | `dealer_h17` | O jogo fica um pouco pior e a estratégia certa é a mesma, mas o PPO ficou mais longe dela |
| Ação | `double_down` | Há mais a ganhar, e só no PPO vimos melhoria, e só em parte. Durante o treino, o DQN e o A2C ficam mais longe da referência do que no `original` |
| Estado e transições | `finite_deck` | Nenhuma diferença detetável (PPO +0,02 p.p., p = 0,93) |
| Informação no estado | `card_counting` | 11 vezes mais estados para um ganho possível muito pequeno. Nenhum ganho detetável |

## Desafios: tabelas

| Desafio | Agente | Retorno com p = 0 | Perda com p = 0,1 (p.p.) | p = 0,25 | p = 0,5 |
| --- | --- | --- | --- | --- | --- |
| Dealer trapaceiro | PPO | −0,0453 | 2,18 [2,01; 2,35] | 5,39 [5,10; 5,69] | 10,52 [9,97; 11,06] |
| Dealer trapaceiro | DQN | −0,0521 | 1,84 [1,65; 2,03] | 4,54 [4,26; 4,81] | 8,99 [8,46; 9,53] |
| Dealer trapaceiro | A2C | −0,0591 | 1,89 [1,62; 2,17] | 4,72 [4,01; 5,44] | 9,35 [7,98; 10,72] |
| Dealer trapaceiro | Basic strategy | −0,0434 | 2,13 [2,02; 2,24] | 5,29 [5,20; 5,39] | 10,24 [10,16; 10,32] |
| Baralho viciado | PPO | −0,0453 | 0,28 [0,13; 0,44] | 0,78 [0,56; 1,00] | 1,65 [1,37; 1,94] |
| Baralho viciado | DQN | −0,0521 | 0,16 [0,07; 0,25] | 0,23 [0,00; 0,46] | 0,36 [−0,05; 0,76] |
| Baralho viciado | A2C | −0,0591 | 0,19 [0,06; 0,33] | 0,39 [0,03; 0,75] | 0,88 [0,15; 1,61] |
| Baralho viciado | Basic strategy | −0,0434 | 0,26 [0,11; 0,41] | 0,69 [0,58; 0,79] | 1,43 [1,27; 1,59] |
| Empate é derrota | PPO | −0,0453 | 0,94 [0,88; 1,01] | 2,27 [2,18; 2,37] | 4,51 [4,37; 4,64] |
| Empate é derrota | DQN | −0,0521 | 0,97 [0,83; 1,10] | 2,38 [2,25; 2,51] | 4,75 [4,62; 4,88] |
| Empate é derrota | A2C | −0,0591 | 0,83 [0,72; 0,94] | 2,20 [2,03; 2,37] | 4,50 [4,22; 4,78] |
| Empate é derrota | Basic strategy | −0,0434 | 0,93 [0,83; 1,04] | 2,30 [2,20; 2,41] | 4,59 [4,50; 4,67] |

**E1: perda dividida por p, com p-valores de Welch**

| Algoritmo | perda/p com 0,1 | com 0,25 | com 0,5 | p: 0,1 vs 0,25 | p: 0,25 vs 0,5 | p: 0,1 vs 0,5 |
| --- | --- | --- | --- | --- | --- | --- |
| PPO | 21,80 | 21,57 | 21,03 | 0,7645 | 0,3851 | 0,3306 |
| DQN | 18,39 | 18,15 | 17,98 | 0,7704 | 0,7730 | 0,6251 |
| A2C | 18,94 | 18,90 | 18,70 | 0,9803 | 0,8901 | 0,8682 |

**E2: estados em que pede carta**

| p | Algoritmo | Pede carta em | IC 95% | Ótima desse baralho pede em | Retorno da ótima desse baralho |
| --- | --- | --- | --- | --- | --- |
| 0,10 | PPO | 164,6 | [161,6; 167,6] | 173 | −0,0454 |
| 0,10 | DQN | 178,8 | [173,4; 184,2] | 173 | −0,0454 |
| 0,10 | A2C | 163,0 | [145,2; 180,8] | 173 | −0,0454 |
| 0,25 | PPO | 164,6 | [161,6; 167,6] | 175 | −0,0482 |
| 0,25 | DQN | 178,8 | [173,4; 184,2] | 175 | −0,0482 |
| 0,25 | A2C | 163,0 | [145,2; 180,8] | 175 | −0,0482 |
| 0,50 | PPO | 164,6 | [161,6; 167,6] | 181 | −0,0518 |
| 0,50 | DQN | 178,8 | [173,4; 184,2] | 181 | −0,0518 |
| 0,50 | A2C | 163,0 | [145,2; 180,8] | 181 | −0,0518 |

**E3: perda contra a previsão**

| Algoritmo | p | Perda medida (p.p.) | Previsão (p.p.) | Diferença [IC 95%] | Em erros padrão | Leitura |
| --- | --- | --- | --- | --- | --- | --- |
| PPO | 0,10 | 0,94 | 0,89 | +0,05 [−0,01; +0,11] | 2,5 | dentro do ruído |
| PPO | 0,25 | 2,27 | 2,22 | +0,05 [−0,02; +0,12] | 2,1 | dentro do ruído |
| PPO | 0,50 | 4,51 | 4,45 | +0,06 [−0,01; +0,12] | 2,5 | dentro do ruído |
| DQN | 0,10 | 0,97 | 0,94 | +0,03 [−0,11; +0,16] | 0,6 | compatível |
| DQN | 0,25 | 2,38 | 2,35 | +0,02 [−0,11; +0,16] | 0,5 | compatível |
| DQN | 0,50 | 4,75 | 4,71 | +0,04 [−0,09; +0,18] | 0,9 | compatível |
| A2C | 0,10 | 0,83 | 0,92 | −0,09 [−0,16; −0,02] | 3,4 | fora do previsto |
| A2C | 0,25 | 2,20 | 2,29 | −0,09 [−0,16; −0,02] | 3,4 | fora do previsto |
| A2C | 0,50 | 4,50 | 4,58 | −0,08 [−0,15; −0,01] | 3,3 | fora do previsto |

**E4: diferença na perda com p = 0,5** (negativo = o primeiro perde menos)

| Desafio | Comparação | Diferença na perda (p.p.) | IC 95% | p (Welch) | Significativa |
| --- | --- | --- | --- | --- | --- |
| Dealer trapaceiro | DQN − PPO | −1,52 | [−2,16; −0,89] | 0,0006 | sim |
| Dealer trapaceiro | A2C − PPO | −1,17 | [−2,52; +0,18] | 0,0771 | não |
| Dealer trapaceiro | A2C − DQN | +0,36 | [−0,99; +1,70] | 0,5313 | não |
| Baralho viciado | DQN − PPO | −1,30 | [−1,72; −0,88] | 0,0001 | sim |
| Baralho viciado | A2C − PPO | −0,78 | [−1,49; −0,06] | 0,0390 | sim |
| Baralho viciado | A2C − DQN | +0,52 | [−0,21; +1,25] | 0,1318 | não |
| Empate é derrota | DQN − PPO | +0,24 | [+0,08; +0,40] | 0,0077 | sim |
| Empate é derrota | A2C − PPO | −0,01 | [−0,29; +0,27] | 0,9404 | não |
| Empate é derrota | A2C − DQN | −0,25 | [−0,53; +0,03] | 0,0680 | não |

## Análises exploratórias

Pensadas **depois** de ver os resultados. Ajudam a ler os vereditos, mas não os mudam.

**Com o valor exato de cada política, sem a sorte das mãos.** As conclusões de A2, B1 e C2 mantêm-se nos três algoritmos.

| Comparação | Algoritmo | Diferença entre as políticas ótimas (p.p.) | Diferença (p.p.) | IC 95% | p (Welch) | Significativa |
| --- | --- | --- | --- | --- | --- | --- |
| Penalidade por carta − Original | PPO | −0,91 | −1,97 | [−2,68; −1,25] | 0,0015 | sim |
| Penalidade por carta − Original | DQN | −0,91 | +0,41 | [−0,27; +1,10] | 0,1787 | não |
| Penalidade por carta − Original | A2C | −0,91 | −2,86 | [−9,57; +3,85] | 0,3057 | não |
| Dealer H17 − Original | PPO | −0,22 | −0,54 | [−0,92; −0,17] | 0,0157 | sim |
| Dealer H17 − Original | DQN | −0,22 | −0,53 | [−1,21; +0,16] | 0,1069 | não |
| Dealer H17 − Original | A2C | −0,22 | −0,60 | [−1,46; +0,26] | 0,1424 | não |
| Double down − Original | PPO | +1,25 | +0,52 | [+0,21; +0,83] | 0,0094 | sim |
| Double down − Original | DQN | +1,25 | −0,13 | [−1,17; +0,91] | 0,7714 | não |
| Double down − Original | A2C | +1,25 | −2,50 | [−9,40; +4,40] | 0,3748 | não |

**Penalidade por carta: dinheiro real e recompensa do treino**

| Política | Dinheiro real por mão | Cartas pedidas por mão | Recompensa do treino por mão |
| --- | --- | --- | --- |
| Ótima | −0,0523 | 0,52 | −0,1046 |
| PPO | −0,0649 | 0,44 | −0,1091 |
| DQN | −0,0475 | 0,69 | −0,1170 |
| A2C | −0,0871 | 0,55 | −0,1423 |

| Recompensa do treino | Diferença (p.p.) | IC 95% | p (Welch) | Significativa |
| --- | --- | --- | --- | --- |
| PPO − DQN | +0,79 | [+0,38; +1,19] | 0,0034 | sim |
| PPO − A2C | +3,32 | [+0,25; +6,39] | 0,0397 | sim |
| DQN − A2C | +2,54 | [−0,52; +5,59] | 0,0832 | não |

**Desafios: retorno com p = 0,5**

| Desafio | PPO | DQN | A2C | Basic strategy | DQN − PPO (p.p.) | IC 95% | p (Welch) | Significativa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dealer trapaceiro | −0,1505 | −0,1421 | −0,1526 | −0,1458 | +0,84 | [+0,29; +1,40] | 0,0091 | sim |
| Baralho viciado | −0,0619 | −0,0557 | −0,0679 | −0,0577 | +0,62 | [+0,22; +1,01] | 0,0070 | sim |
| Empate é derrota | −0,0904 | −0,0996 | −0,1041 | −0,0892 | −0,92 | [−1,64; −0,21] | 0,0221 | sim |

## Mais desvios ao plano

4. **A basic strategy joga os 5 conjuntos de mãos nos desafios.** São 240 avaliações em vez de 192. Assim a referência tem a mesma sorte de mãos dos modelos.
5. **`exact_value` em [analysis.py](../blackjack/analysis.py)** não estava previsto. Calcula o valor exato de uma política e só é usado nas análises exploratórias.

## Limites

- **Parte das seeds já era conhecida.** O treino é reprodutível na mesma máquina: com a mesma seed e os mesmos parâmetros dá exatamente o mesmo modelo. Por isso, no `original` e no `double_down`, as seeds 0 a 2 do PPO (nas duas configurações) e do DQN são iguais às do ajuste de [hiperparametros.md](hiperparametros.md), que já tinha sido lido quando fixámos os critérios. Foram retreinadas e avaliadas noutras mãos, mas não são prova independente. Afeta C1, C2 e a comparação entre PPO e DQN nesses dois ambientes, e sobretudo a do `ent_coef`. Em C2, as duas seeds novas do PPO dão em média +0,53 p.p., tal como as cinco.
- **Muitos testes, sem correção.** Fizemos 92 testes de Welch previstos e 15 exploratórios. Só por acaso, esperam-se cerca de 5 com p < 0,05 em 100; nos 92 previstos houve 36. Os resultados com p entre 0,01 e 0,05 são os mais frágeis: B1, B2, `ent_coef`, as três vantagens do PPO sobre o DQN no retorno final (original, H17 e double down) e duas das quatro sobre o A2C (baralho finito e contagem). Com a correção de Holm aos 33 testes do retorno final com os parâmetros padrão (conta feita depois), só três ficam abaixo de 0,05: a queda do PPO com a penalidade, o DQN acima do PPO na penalidade e o PPO acima do A2C no H17. O ganho do PPO com a ação de dobrar passa de 0,0078 para 0,22.
- **Cinco seeds só detetam efeitos grandes.** "Dentro do ruído" não quer dizer "igual".
- **Só 200 mil passos.** O A2C ainda podia melhorar com mais.
- **Os parâmetros foram ajustados no `original`,** e não em cada ambiente.
