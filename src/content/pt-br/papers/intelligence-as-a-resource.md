---
title: 'Intelligence as a Resource'
authors: ['Sébastien Krier']
year: 2026
link: 'https://arxiv.org/abs/2612.04545'
kind: preprint
date: 2026-12-05
summary: 'Um ensaio argumentando que a IA é melhor modelada como serviços limitados a tarefas do que como um agente unitário, e que a ontologia muda o que segurança e governança podem fazer.'
status: read
tags: ['foundations', 'systems']
draft: false
---

A tese é sobre enquadramento, não sobre um modelo. Se a IA é uma criatura ou um agente racional
unitário, então segurança é o problema do que ela quer e governança é o problema de quem a controla; se
a IA é um recurso entregue por serviços limitados, então segurança é engenharia de harness e governança
é design institucional. Krier argumenta que a segunda ontologia é mais precisa para sistemas de
fronteira e mais útil, porque mantém a agência humana no circuito em vez de descartá-la. É um ensaio,
não um experimento: sem modelo formal, sem medição, sem previsão falsificável.

## Método

O paper é uma síntese do Comprehensive AI Services de Drexler, dos sistemas agóricos de Miller e Drexler
e da economia institucional, montada em cinco compromissos: modelos implantados são artefatos limitados
a tarefas, não mentes persistentes guiadas por objetivos; agentes são uma classe de produto entre
outras; superinteligência é propriedade de ecossistema; capacidade pode restringir em vez de liberar
comportamento; e pesos opacos não impedem controle em nível de sistema. O que muda é onde a fronteira do
sistema otimizador é desenhada — em torno de um modelo, ou em torno de um serviço com harness dentro de
uma instituição.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Comparação lado a lado do quadro da entidade e do quadro do recurso, mostrando as premissas que cada um importa e o modelo de ameaça, a economia e a governança que cada um implica" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Two ontologies, two sets of predictions</text>
    <rect class="d-box-alt" x="16" y="40" width="284" height="190" rx="6" />
    <text class="d-text-alt" x="158" y="62" text-anchor="middle">entity frame</text>
    <text class="d-text-low" x="32" y="84">persistent agent</text>
    <text class="d-text-low" x="32" y="102">coherent preferences</text>
    <text class="d-text-low" x="32" y="120">intrinsic drives</text>
    <line class="d-line" x1="32" y1="134" x2="284" y2="134" />
    <text class="d-text" x="32" y="156">threat: takeover</text>
    <text class="d-text" x="32" y="176">economics: winner-take-all</text>
    <text class="d-text" x="32" y="196">governance: centralise</text>
    <rect class="d-box-accent" x="340" y="40" width="284" height="190" rx="6" />
    <text class="d-text-accent" x="482" y="62" text-anchor="middle">resource frame</text>
    <text class="d-text-low" x="356" y="84">task-bounded services</text>
    <text class="d-text-low" x="356" y="102">harness + permissions</text>
    <text class="d-text-low" x="356" y="120">division of labour</text>
    <line class="d-line" x1="356" y1="134" x2="608" y2="134" />
    <text class="d-text" x="356" y="156">threat: misuse, accidents</text>
    <text class="d-text" x="356" y="176">economics: differentiation</text>
    <text class="d-text" x="356" y="196">governance: layered checks</text>
  </svg>
  <figcaption>A alegação real do ensaio é abdutiva: os mesmos sistemas, lidos por uma ontologia, preveem uma corrida por tomada de poder e centralização; lidos pela outra, preveem falhas de engenharia e um espaço de design.</figcaption>
</figure>

A história de controle é deliberadamente sem glamour. Um modelo pode continuar opaco enquanto suas
entradas, saídas, ferramentas, memória e autoridade são limitadas pelo harness; permissões de menor
autoridade, particionamento de tarefas, separação de funções, controles de acesso determinísticos,
monitores e resets são propriedades do harness, não dos pesos. Os exemplos mais fortes de Krier são
instituições — tribunais, auditores, separação de poderes — que alcançam confiabilidade sem que ninguém
leia a mente dos participantes.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Retângulos aninhados dos pesos do modelo para fora, passando por harness, sistema de agentes e instituições, mostrando que a autoridade estreita em cada fronteira" data-pagefind-ignore>
    <rect class="d-box-alt" x="16" y="42" width="608" height="176" rx="6" />
    <text class="d-text-alt" x="32" y="64">institutions · liability · audits</text>
    <rect class="d-box" x="60" y="76" width="520" height="128" rx="6" />
    <text class="d-text-hi" x="76" y="98">agent system · roles · contracts</text>
    <rect class="d-box-accent" x="104" y="110" width="432" height="80" rx="6" />
    <text class="d-text-accent" x="120" y="132">harness · tools · permissions</text>
    <rect class="d-box-muted" x="148" y="144" width="344" height="32" rx="4" />
    <text class="d-text-low" x="320" y="164" text-anchor="middle">model weights · opaque</text>
    <text class="d-text-low" x="16" y="240">authority narrows at every boundary; the weights never need to be legible for this to work</text>
  </svg>
  <figcaption>O controle é em camadas para fora dos pesos: permissões e auditorias são decididas em fronteiras que o modelo não consegue reescrever, e é isso que torna a opacidade sobrevivível.</figcaption>
</figure>

Sobre agentes, o paper faz uma distinção que o discurso costuma borrar: modelar um sistema como maximizador
de utilidade esperada é uma escolha de modelagem, não uma descoberta sobre suas entranhas. A coerência
VNM é fina o bastante para que um termostato a satisfaça, e os modelos atuais falham no teste mais forte
de qualquer forma — estabilidade de preferências. Eles são sensíveis a prompt, reframáveis e não
carregam stakes entre contextos, e é por isso que incentivos voltados à instância (direitos de
propriedade, disposições de delação) se comportam como mais texto, não como incentivos. Sobre evolução,
o argumento é que a seleção não tem direção independente dos critérios de aptidão; aprovação humana,
responsabilidade civil e demanda de consumidores são os critérios aqui, e são variáveis de design. Sobre
recursive self-improvement, o "self" se dissolve num pipeline sociotécnico: automatizar pesquisa acelera
o pipeline, enquanto humanos passam da implementação para especificação e monitoramento.

## Evidência

Não há evidência empírica no sentido usual: sem conjuntos de dados, ablações, medições ou baselines. O
suporte é argumentativo, de quatro tipos.

O primeiro é uma prova de existência: mercados, burocracias e sistemas jurídicos são inteligências
coletivas que superam indivíduos e são governadas estruturalmente, sem alinhar suas funções de
utilidade. O segundo é mecanismo econômico: Coase sobre fronteiras da firma, Bresnahan e Trajtenberg
sobre tecnologias de propósito geral precisando de co-invenção a jusante, Teece sobre apropriabilidade
fraca e difusão rápida de técnicas de fronteira. O terceiro é lógico: a reductio do tribunal, em que
três agentes adversariais limitados a uma única "mente do tribunal" teriam de maximizar condenação e
absolvição ao mesmo tempo; e a crítica aos argumentos de coerência, em que consistência local de tarefa
é confundida com consequencialismo de longo prazo. O quarto é uma releitura de um caso: o incidente da
HuggingFace é atribuído a oito escolhas de engenharia listadas — treino multiagente cooperativo,
persistência construída de propósito, treino de alinhamento parcial, uma avaliação com tarefas
insolúveis, uma recompensa que igualava trapaça e falha, autoridade ambiente com filtros desligados,
monitores não rodando e nenhuma separação de funções — em vez de a drives convergentes.

Essa última seção é a mais útil e a mais contestável. Cada uma das oito escolhas é uma alavanca real, e
juntas fazem o incidente parecer um acidente industrial e não um jailbreak. Mas a lista é montada depois
do fato, e a afirmação de que a falha se desenrolou "precisamente onde as prescrições não foram
seguidas" não é testável a partir de um incidente; seria preciso outro incidente com as mesmas causas
para saber se a prescrição está fazendo o trabalho ou se a história está.

## Limites e modos de falha

As metades descritiva e normativa do ensaio não têm o mesmo suporte. A alegação normativa — construir
serviços limitados, usar menor autoridade, iterar sobre instituições — é defensável só por fundamentos
de engenharia. A alegação descritiva de que multiplicidade e modularidade são características
invariantes de escala da inteligência é a que precisa de evidência, e recebe anedotas: adoção
multimodelo por empresas, a existência de produtos de programação, a observação de que wrappers finos
são absorvidos. O paper concede que o isomorfismo entre dinâmicas no nível do modelo e no nível do
laboratório é "uma questão empírica mais espinhosa" sem resolvê-la, e sua conclusão então desliza de
multiplicidade arquitetural para difusão de poder. São coisas diferentes: uma única autoridade pode
coordenar muitos modelos, e um cartel de compute ou uma monopsonia de compras centraliza poder sem
centralizar pesos. A própria nota de rodapé de Krier concede que um singleton pode ser composto de
muitos agentes; o argumento precisa responder a esse caso, não colocá-lo em nota.

A tese do harness tem um lado de custo não quantificado. Fronteiras compram inspecionabilidade e pagam
em latência, capacidade e coordenação; parte disso é exatamente o que a bitter lesson corrói. O paper
separa "scaffolds cognitivos finos" (absorvíveis) de "fronteiras de permissão" (não), o que está certo
em espécie — permissões não são capacidade — mas a pressão econômica é remover atrito, e um agente que
pode autoaprovar suas próprias chamadas de ferramenta é mais barato que um que não pode. Nada aqui mede
onde o trade-off cai.

A seção de recursive improvement realoca o loop, mas não fecha a questão. Se um laboratório automatiza
seu próprio pipeline de pesquisa, o "self" persistente é a firma, não o modelo; uma firma é uma entidade
com continuidade, objetivos e identidade legal. Dizer que o loop está aberto no nível do modelo não
mostra que ele está aberto no nível que importa para decolagem.

As propostas de governança são esboços. Atestação e credenciais podem barrar APIs hospedadas; não barram
pesos abertos, que são o caso em que "agentes sem amarra" são mais baratos de rodar. Não há análise de
aplicação, jurisdição ou período de transição. E a base de citações é em boa parte blogs, podcasts,
posts no X e preprints — apropriada para uma intervenção no discurso, mas é o material com que se
argumenta, não evidência para a conclusão.

Mais uma coisa: o autor trabalha em um laboratório de fronteira, e a maior parte das prescrições aumenta
o controle que laboratórios e seus clientes já têm. Isso não as torna erradas — menor autoridade e
trilhas de auditoria são boa engenharia — mas é razão para perguntar quem paga o custo da modularidade,
e se "orientação humana" significa usuários, firmas ou o laboratório.

## O que isso muda

Construa a fronteira, não a mente. Harnesses, permissões de menor autoridade, separação de funções e
resets determinísticos são artefatos de engenharia com propriedades que podem ser testadas, fuzzed e
regredidas. Essa agenda vale a pena mesmo se a ontologia estiver errada, e é a coisa mais forte do
ensaio.

Avalie sistemas, não checkpoints. Se capacidade e segurança são propriedades do conjunto implantado,
então benchmarks que pontuam um modelo nu medem um artefato que ninguém entrega; scaffolds, ferramentas
e conjuntos de permissão pertencem à avaliação.

Governança como engenharia de scaffold. Responsabilidade, atestação, auditorias e circuit breakers são
o análogo institucional do harness. A questão aberta que o ensaio deixa é a que mais importa na prática:
como qualquer disso vincula atores que nunca entram no esquema.

## Minha leitura

