# Guião da apresentação (PL3_WG03)

Slides: [apresentacao.pptx](apresentacao.pptx) (editável) e [apresentacao.pdf](apresentacao.pdf). Um só apresentador, **9 minutos** no total. O limite é 10. O texto de cada slide também está nas notas do PowerPoint.

## Tempos

| Slide | Título | Tempo | Acaba aos |
| --- | --- | --- | --- |
| 1 | Título | 20 s | 0:20 |
| 2 | O agente decide sem ver a carta tapada do dealer | 45 s | 1:05 |
| 3 | Duas ações, e o melhor possível ainda perde | 50 s | 1:55 |
| 4 | Mudámos a recompensa, as regras e o estado | 60 s | 2:55 |
| 5 | Demos novas ações ao agente | 45 s | 3:40 |
| 6 | Três algoritmos, duas famílias | 65 s | 4:45 |
| 7 | No jogo original, o DQN arranca à frente e o PPO acaba mais perto do ótimo | 70 s | 5:55 |
| 8 | A recompensa foi o que mais mudou o agente | 75 s | 7:10 |
| 9 | O PPO é o mais adequado; o A2C é o menos fiável | 55 s | 8:05 |
| 10 | O agente otimiza o que lhe pagamos, não o que queremos | 55 s | 9:00 |

**Se o tempo apertar:** aos 4:45 deve estar a acabar o slide 6. Se for mais tarde, no slide 6 salta a frase sobre redes neurais, e no slide 8 a do baralho finito.

## O que dizer

### Slide 1: Título (20 s)

Bom dia. Somos o grupo PL3_WG03. Treinámos agentes para jogar Blackjack e depois mudámos o jogo: a recompensa, as regras, o que o agente vê e o que pode fazer. A pergunta é simples: o que muda no que ele aprende e no que ganha?

### Slide 2: O agente decide sem ver a carta tapada do dealer (45 s)

Partimos do Blackjack-v1, do Gymnasium. O jogador tenta ficar mais perto de 21 do que o dealer, sem passar. Neste exemplo temos 16 pontos e o dealer mostra um 7. O agente vê três coisas: a soma das suas cartas, a carta aberta do dealer e se tem um ás que pode valer 11. Não vê a carta tapada do dealer, nem as cartas que já saíram. Decide sempre com informação incompleta. O espaço tem 704 estados, mas só em 280 é que o agente pode mesmo ter de decidir. É um jogo pequeno. O que o torna difícil é a sorte.

### Slide 3: Duas ações, e o melhor possível ainda perde (50 s)

Em cada jogada só há duas ações: parar ou pedir carta. A recompensa só chega no fim da mão: mais um se ganha, zero se empata, menos um se perde. Como o jogo é pequeno, calculámos a melhor política possível de forma exata. E mesmo essa perde: em média, 0,043 da aposta por mão, com cerca de 43% de vitórias. Isto é importante para ler os resultados. O tutorial da cadeira fala em 49% de vitórias, mas com estas regras nenhuma política passa dos 43,5%. Por isso, um agente que perde 0,045 por mão não está mal treinado: está quase no máximo.

### Slide 4: Mudámos a recompensa, as regras e o estado (60 s)

Mudámos três coisas no ambiente. Primeiro, a recompensa: o agente paga 0,1 por cada carta que pede. Queríamos ver se segue a recompensa ou o dinheiro, por isso medimos sempre o dinheiro real. Segundo, as regras. No H17, o dealer também pede carta quando tem 17 com um ás a valer 11. É uma mudança pequena, a favor da casa, que não altera a estratégia ótima. E trocámos o baralho infinito por um sapato de dois baralhos, em que as cartas que saem não voltam logo. Terceiro, o estado: nesse mesmo jogo, mostramos ao agente a contagem de cartas, para ver se mais informação ajuda. Mudámos uma coisa de cada vez, para saber a que se deve cada efeito.

### Slide 5: Demos novas ações ao agente (45 s)

Também mudámos as ações. No primeiro ambiente, o agente pode dobrar a aposta: recebe uma só carta e a mão passa a valer o dobro. Só o pode fazer na primeira decisão, e o estado diz-lhe se ainda pode. Há mais a ganhar: a melhor política passa a perder 0,031 por mão, em vez de 0,043. O segundo é um casino. Antes de cada mão, o agente escolhe quanto aposta, e a casa pode expulsá-lo se desconfiar que ele conta cartas. É muito mais pesado de treinar, por isso ficou como caso de estudo, com uma só seed.

### Slide 6: Três algoritmos, duas famílias (65 s)

Usámos três algoritmos do Stable-Baselines3. O PPO e o A2C são da mesma família, a otimização de política: aprendem diretamente que ação escolher. O DQN é de outra, o Q-learning: aprende quanto vale cada ação. Temos dois da mesma família porque, na biblioteca base, só estes três aceitam ações discretas. E a comparação é útil: o PPO limita cada atualização e reaproveita os dados várias vezes; o A2C não. Testámos outros parâmetros, um a um. No jogo original, nenhum foi significativamente melhor do que o padrão, por isso ficámos com os padrões. O desconto é 0,99: com 1, o PPO piorou. Para explorar, o DQN joga ao acaso parte das vezes, e os outros dois sorteiam a ação pela política. Para um jogo destes chegava uma tabela, mas a biblioteca só tem redes neurais.

### Slide 7: No jogo original, o DQN arranca à frente e o PPO acaba mais perto do ótimo (70 s)

Treinámos cada combinação cinco vezes, com seeds diferentes, e no fim cada modelo jogou um milhão de mãos. As curvas vêm de avaliações periódicas, sem exploração, porque durante o treino o DQN joga parte das vezes ao acaso. À esquerda está o jogo original. O DQN arranca à frente, mas o PPO acaba mais perto do ótimo: a 0,20 pontos percentuais, contra 0,87. Um ponto percentual é um cêntimo por cada euro apostado. Esta leitura vale só para o original. À direita, na penalidade, o DQN perde menos dinheiro, e até passa a linha de referência. Não é um erro: essa linha é a melhor política para a recompensa com penalidade, e não para o dinheiro. E atenção: na média de toda a curva, PPO e DQN não se distinguem em cinco dos seis ambientes.

### Slide 8: A recompensa foi o que mais mudou o agente (75 s)

Este é o efeito de cada mudança no PPO, em dinheiro real. A maior foi a da recompensa. Com a penalidade, o agente para em mais 35 estados e perde mais dois pontos percentuais. Foi cauteloso demais: a política ótima só para em mais 18. No H17 perde mais 0,59, mas a regra só explica 0,22. O resto é o PPO a jogar pior nesse ambiente. Com a ação de dobrar, perde menos 0,54. Aprendeu a dobrar com 10 e 11 contra cartas fracas, mas aproveita menos de metade do que era possível. O baralho finito, sozinho, não fez diferença visível. Na contagem, cuidado: o ganho máximo ronda 0,19, e com cinco seeds só veríamos diferenças acima de 0,43. Isto não mostra que contar não serve. Mostra que o nosso teste não tinha força para o ver. No DQN e no A2C, nenhuma destas diferenças em dinheiro foi significativa.

### Slide 9: O PPO é o mais adequado; o A2C é o menos fiável (55 s)

Que algoritmo se adequa melhor? Aqui está a distância de cada um à referência: quanto mais curta a barra, melhor. O PPO ficou acima do DQN, com significância estatística, em três dos seis ambientes: original, H17 e dobrar. A exceção é a penalidade, em que o DQN perde menos dinheiro, porque reage menos a ela. O A2C é o menos fiável: 2 dos seus 30 treinos ficaram presos em parar sempre. Também pusemos os modelos do original a jogar com regras alteradas, sem novo treino. O DQN perde menos em dois desses desafios, e o PPO no do empate. Ou seja, o PPO é a melhor escolha, mas não ganha em tudo.

### Slide 10: O agente otimiza o que lhe pagamos, não o que queremos (55 s)

Para concluir: o agente otimiza o que lhe pagamos, não o que queremos. No PPO, mudar a recompensa teve mais efeito do que mudar as regras. E uma ação nova só ajuda se o algoritmo a souber aproveitar: aqui, só no PPO vimos melhoria. No casino, um caso de estudo com uma só seed, o agente aprendeu a apostar conforme a contagem, mas não deu lucro. Quanto aos limites: cinco seeds só mostram efeitos grandes, as seeds 0 a 2 já vinham do ajuste e fizemos muitos testes sem correção. A seguir, faríamos mais seeds para a contagem, mais passos para o A2C e treino já com as regras dos desafios. Obrigado. Estamos prontos para as perguntas.

## Perguntas prováveis

Respostas curtas, com o slide que as apoia.

**1. Porque escolheram dois algoritmos da mesma família?** (slide 6)

No SB3 base só o PPO, o A2C e o DQN aceitam ações discretas; DDPG, SAC e TD3 pedem ações contínuas. O enunciado diz "de preferência" famílias diferentes, e temos duas. Além disso, o par PPO e A2C é informativo: são parecidos, mas o A2C não limita as atualizações nem repete os dados.

**2. Então o que é que o *clipping* acrescenta?** (slide 12)

Não o provámos. O PPO foi melhor e mais estável do que o A2C, o que é coerente com a ideia. Mas os dois também diferem no tamanho da rodada (2048 contra 5 passos) e na taxa de aprendizagem. Para o isolar, era preciso mudar só o *clipping*.

**3. Se o agente perde sempre dinheiro, aprendeu alguma coisa?** (slide 11)

Sim. Parar sempre perde cerca de 0,18 por mão. O PPO perde 0,045, e o melhor possível é 0,043. A casa tem vantagem: nenhuma política ganha dinheiro neste jogo.

**4. O tutorial fala em 49% de vitórias. Porque têm 43%?** (slide 3)

Calculámos o máximo exato: mesmo uma política que só queira ganhar mãos não passa dos 43,5%. A melhor em dinheiro ganha 43,3% e empata 9,1%. Os 49% não são possíveis com estas regras.

**5. Porquê redes neurais num jogo com 704 estados?** (slide 6)

Porque o trabalho pede o SB3, que só tem métodos com redes. Uma tabela bastava. Usámos a programação dinâmica, que é exata, como referência para avaliar os agentes.

**6. Na penalidade, porque é que o DQN fica acima da referência?** (slides 13 e 14)

A referência é a melhor política para a recompensa com penalidade, e não para o dinheiro. O DQN reage menos à penalidade, por isso perde menos dinheiro. Na recompensa do treino, o PPO é melhor: −0,1091 contra −0,1170 (p = 0,0034). Essa conta foi feita depois de vermos os resultados.

**7. Porque usaram o teste de Welch e 5 seeds?** (slide 11)

Cada seed é um treino independente, por isso comparamos as 5 médias de cada grupo. O Welch não exige que os grupos variem o mesmo, e o A2C varia muito mais. As cinco seeds foram fixadas no plano antes dos treinos. São poucas: só detetam efeitos grandes.

**8. Fizeram quase cem testes. Não há falsos positivos?** (slides 10 e 11)

Pode haver. Fizemos 92 testes previstos, sem correção, e só por acaso esperam-se cerca de 5 significativos em cada 100. Os resultados com p entre 0,01 e 0,05 são os mais frágeis. A queda com a penalidade (p = 0,0014) é mais sólida.

**9. Porque é que o PPO cai 0,59 no H17, se a regra só custa 0,22?** (slides 8 e 16)

O resto vem de o PPO jogar pior nesse ambiente: fica a 0,55 p.p. do ótimo, contra 0,20 no original. Não sabemos porquê. A previsão de 0,22 cabe no intervalo de confiança, por isso parte da diferença pode ser acaso.

**10. Concluem que contar cartas não serve?** (slides 8 e 16)

Não. O ganho máximo possível, só a parar e a pedir, ronda 0,19 p.p., e o nosso teste só detetava diferenças de cerca de 0,43. O PPO até usa a contagem no sentido certo: com muitas cartas altas, para mais cedo.

**11. Porque é que o A2C fica preso em "parar sempre"?** (slides 9 e 13)

Aconteceu em 2 dos 30 treinos. Uma hipótese, que não testámos: atualiza a cada 5 passos, com estimativas muito ruidosas, e se deixar cedo de pedir carta já não vê que pedir pode compensar.

**12. Ficaram com os parâmetros padrão. Isso é ajustar?** (slide 17)

Sim. Testámos 13 alternativas, uma de cada vez, com 3 seeds e um critério fixado antes. No original nenhuma foi significativamente melhor, e duas do PPO foram piores. No ambiente de dobrar, `ent_coef` = 0,01 pareceu ajudar, mas nas duas seeds novas a diferença foi +0,66 e −0,03 p.p.: é frágil.

**13. Porquê desconto 0,99, se uma mão dura 1 a 3 jogadas?** (slide 17)

Por teste, e não por teoria. Com 1,0 o PPO ficou 0,25 p.p. pior (p = 0,001), e no DQN e no A2C não houve diferença significativa. Não encontrámos a causa.

**14. As seeds 0 a 2 são as mesmas do ajuste. Isso não estraga os resultados?** (slides 10 e 11)

Enfraquece alguns. Com a mesma seed, o treino dá o mesmo modelo, por isso no original e no dobrar, para o PPO e o DQN, só duas das cinco seeds são novas. A avaliação usou outras mãos. No ganho de dobrar, as duas novas dão em média +0,53 p.p., quase igual às cinco (+0,54).

**15. E se as regras mudarem depois do treino?** (slide 18)

O agente não se adapta, e em geral perde mais. Com a regra mais dura (p = 0,5), o PPO perde 10,52 p.p. com o dealer trapaceiro, 1,65 com menos cartas 10 e 4,51 quando o empate é derrota. O DQN perde menos nos dois primeiros (8,99 e 0,36, esta dentro do ruído) e mais no último (4,75).

**Se perguntarem pelo casino** (slide 19): é um caso de estudo com 1 só seed. Sem vigilância, o agente aprendeu a apostar só com contagens de +2 a +5, mas perdeu 0,88 por sessão, porque joga mal as mãos. Com as mesmas apostas e a jogada ótima, ganharia 0,51.

**Se pedirem para ver o agente a jogar** (slide 20): [video-agente.mp4](video-agente.mp4), 23 s, sem som. É o PPO (seed 1) no original. A primeira mão é a do slide 20, escolhida como exemplo; as cinco seguintes vêm por ordem, sem escolha. O vídeo não conta para os 9 minutos.
