# Guião da apresentação, versão simples (PL3_WG03)

Slides: [apresentacao-simples.pptx](apresentacao-simples.pptx) (editável) e [apresentacao-simples.pdf](apresentacao-simples.pdf). Um só apresentador, **7 minutos e 35 segundos** no total, ao mesmo ritmo do guião completo (121 palavras por minuto). O limite é 10, por isso sobra tempo para apontar para os gráficos. O texto de cada slide também está nas notas do PowerPoint. Os slides de reserva (11 a 20) são os mesmos da [versão completa](guiao-apresentacao.md).

## Tempos

| Slide | Título | Tempo | Acaba aos |
| --- | --- | --- | --- |
| 1 | Título | 25 s | 0:25 |
| 2 | O que o agente vê: só três números | 50 s | 1:15 |
| 3 | Duas ações, e a recompensa só chega no fim | 45 s | 2:00 |
| 4 | Quatro mudanças no ambiente, uma de cada vez | 55 s | 2:55 |
| 5 | Duas ações novas: dobrar e escolher a aposta | 50 s | 3:45 |
| 6 | Três algoritmos de aprendizagem por reforço | 45 s | 4:30 |
| 7 | No jogo original, os três aprendem; o PPO fica mais perto do perfeito | 40 s | 5:10 |
| 8 | A penalidade foi a mudança que mais alterou o PPO | 50 s | 6:00 |
| 9 | O PPO é o mais indicado; o A2C, o menos fiável | 40 s | 6:40 |
| 10 | Aprende o que lhe pagamos, não o que queremos | 55 s | 7:35 |

## O que dizer

### Slide 1: Título (25 s)

Bom dia. Somos o grupo PL3_WG03. Pegámos no Blackjack do Gymnasium, treinámos agentes por reforço e fizemos uma pergunta simples: se mudarmos as regras do jogo, o que muda no que o agente aprende?

### Slide 2: O que o agente vê: só três números (50 s)

Primeiro, o ambiente. O jogador quer ficar mais perto de 21 do que o dealer, sem passar. O agente decide olhando só para três números: a soma das suas cartas, a carta aberta do dealer e se tem um ás a valer 11. Não vê a carta tapada do dealer. Todas as combinações destes três números são o espaço de estados: 704 estados, mas só em 280 o agente tem mesmo de escolher. É um jogo pequeno; o difícil é a sorte.

### Slide 3: Duas ações, e a recompensa só chega no fim (45 s)

Em cada jogada o agente só tem duas ações: parar ou pedir carta. A recompensa só chega no fim da mão: mais um se ganha, zero se empata, menos um se perde; durante a mão é sempre zero. E há um detalhe importante: calculámos a melhor estratégia possível e, mesmo assim, perde-se 4,3 cêntimos por cada euro apostado. A casa tem sempre vantagem. Por isso não comparamos o agente com zero, mas com este máximo.

### Slide 4: Quatro mudanças no ambiente, uma de cada vez (55 s)

Depois mudámos o ambiente, uma coisa de cada vez. Na recompensa, cada carta pedida passa a custar 0,1 pontos; fizemos isto com um filtro por cima do ambiente que só mexe na recompensa. Nas regras, o dealer passa a pedir mais uma carta com 17 e um ás, e trocámos o baralho infinito por dois baralhos, em que as cartas se gastam. No estado, o agente passa a ver a contagem de cartas. Em todos os casos medimos o dinheiro ganho, sem a penalidade, para ver se o agente segue os pontos ou o dinheiro.

### Slide 5: Duas ações novas: dobrar e escolher a aposta (50 s)

Também demos novas ações ao agente. A primeira é dobrar a aposta: recebe só mais uma carta e ganha ou perde o dobro. Passa a ter três ações em vez de duas, e o melhor possível melhora de menos 4,3 para menos 3,1 cêntimos por euro. A segunda é um casino: antes de cada mão o agente escolhe quanto aposta, e a casa expulsa quem parece contar cartas. É muito mais caro de treinar, por isso ficou como caso de estudo.

### Slide 6: Três algoritmos de aprendizagem por reforço (45 s)

Usámos três algoritmos da biblioteca Stable-Baselines3. O PPO e o A2C aprendem diretamente que ação escolher; o PPO tem um travão em cada passo de aprendizagem, o A2C não. O DQN aprende quanto vale cada ação e volta a aprender com jogadas antigas. Testámos outros parâmetros e nenhum foi melhor do que o padrão. Cada treino tem 200 mil jogadas e foi repetido 5 vezes, para separar o efeito da sorte.

### Slide 7: No jogo original, os três aprendem; o PPO fica mais perto do perfeito (40 s)

Agora os resultados. No jogo original, os três algoritmos aprendem. Cada linha do gráfico é o dinheiro médio por mão ao longo do treino, e o tracejado é o máximo possível. O DQN aprende mais depressa no início, mas no fim é o PPO que fica mais perto: falta-lhe só 0,2 cêntimos por euro, contra 0,87 do DQN e 1,57 do A2C.

### Slide 8: A penalidade foi a mudança que mais alterou o PPO (50 s)

Que mudança alterou mais o agente? No PPO, de longe, a penalidade: perdeu 2 cêntimos por euro, porque passou a parar cedo demais para fugir ao custo das cartas. O dealer mais forte custou 0,6, mais do que a regra explica sozinha. Dobrar a aposta ajudou: o PPO aprendeu a dobrar com 10 e 11. O baralho finito não mudou nada, e na contagem de cartas 5 treinos não chegam para ver a diferença. No DQN e no A2C, nenhuma destas mudanças teve efeito claro.

### Slide 9: O PPO é o mais indicado; o A2C, o menos fiável (40 s)

Qual é o algoritmo mais indicado? O PPO: ficou mais perto do perfeito em 5 dos 6 ambientes. A exceção é a penalidade, onde para cedo demais. O DQN é o mais rápido no início e reage menos à penalidade, por isso aí perde menos dinheiro. O A2C é o menos fiável: é o mais lento em todos os ambientes, e 2 dos 30 treinos ficaram presos a parar sempre.

### Slide 10: Aprende o que lhe pagamos, não o que queremos (55 s)

Para concluir: o agente aprende o que lhe pagamos, não o que queremos. Uma penalidade escolhida por nós mudou mais o agente do que qualquer regra do jogo. Dobrar a aposta ajudou, mas só o PPO, que ficou a 0,2 cêntimos do perfeito. Como análise crítica: com 5 treinos por caso só se veem efeitos grandes, fizemos muitos testes e algum resultado pode ser acaso, e o casino teve um só treino. A seguir, faríamos mais treinos, treinaríamos o A2C durante mais tempo e treinaríamos já com regras que mudam. Obrigado.

## Perguntas prováveis

As respostas estão no [guião completo](guiao-apresentacao.md#perguntas-prováveis).
