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

