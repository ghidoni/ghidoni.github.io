---
title: 'Interpretable Context Methodology: Folder Structure as Agentic Architecture'
authors: ['Jake Van Clief', 'David McDermott']
year: 2026
link: 'https://arxiv.org/abs/2603.16021'
kind: preprint
date: 2026-12-05
summary: 'Um paper de design argumentando que pastas numeradas e contratos em markdown podem substituir frameworks de agentes em fluxos sequenciais com revisão humana — com relatos de campo, mas sem comparação controlada.'
status: read
tags: ['systems', 'architecture']
draft: false
---

A proposta é quase agressivamente simples: para fluxos que rodam em sequência e param para revisão
humana a cada passo, você não precisa de um framework de agentes. Pastas numeradas são os estágios,
arquivos markdown são os prompts e os contratos, e um agente lê o que estiver na pasta atual. A
contribuição é levar a ideia a sério o suficiente para especificar a convenção e rodá-la em produção —
não mostrar que ela produz output melhor, o que o paper explicitamente não tenta.

## Método

Um workspace é uma pasta. Dentro dela, o contexto é organizado em cinco camadas com um orçamento
atrelado a cada uma: um arquivo de identidade na raiz (~800 tokens), um arquivo de roteamento que mapeia
intenção do usuário para estágio (~300), um contrato por estágio (200–500), material de referência como
guias de voz e design systems (500–2.000), e os artefatos de trabalho desta execução (variável). As
três primeiras são estruturais — onde estou, para onde vou, o que faço — e as duas últimas são
conteúdo, divididas entre as regras que persistem entre execuções e os insumos que mudam toda vez.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Cinco camadas de contexto empilhadas da identidade e roteamento até o contrato de estágio, o material de referência e os artefatos de trabalho, com orçamentos de tokens e uma divisão entre estrutural e conteúdo" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Five layers, two kinds of context</text>
    <text class="d-text-low" x="16" y="56">L0 identity</text>
    <rect class="d-box" x="130" y="42" width="470" height="26" rx="4" />
    <text class="d-text-low" x="590" y="59" text-anchor="end">~800 tok</text>
    <text class="d-text-low" x="16" y="90">L1 routing</text>
    <rect class="d-box" x="130" y="76" width="470" height="26" rx="4" />
    <text class="d-text-low" x="590" y="93" text-anchor="end">~300 tok</text>
    <text class="d-text-low" x="16" y="124">L2 stage</text>
    <rect class="d-box" x="130" y="110" width="470" height="26" rx="4" />
    <text class="d-text-low" x="590" y="127" text-anchor="end">200–500 tok</text>
    <text class="d-text-low" x="16" y="158">L3 reference</text>
    <rect class="d-box-alt" x="130" y="144" width="470" height="26" rx="4" />
    <text class="d-text-low" x="590" y="161" text-anchor="end">500–2,000 tok</text>
    <text class="d-text-low" x="16" y="192">L4 working</text>
    <rect class="d-box-accent" x="130" y="178" width="470" height="26" rx="4" />
    <text class="d-text-low" x="590" y="195" text-anchor="end">varies</text>
    <text class="d-text-low" x="16" y="222">structural: ~1,300–1,600 tok</text>
    <text class="d-text-accent" x="320" y="222" text-anchor="middle">content: rules vs inputs</text>
    <text class="d-text-low" x="624" y="222" text-anchor="end">2,000–8,000 per stage</text>
  </svg>
  <figcaption>A divisão que importa não é de tamanho, mas de tipo: as três primeiras camadas dizem ao agente o que fazer, a camada 3 dá as regras e a camada 4 é o insumo a transformar.</figcaption>
</figure>

O contrato de cada estágio é um arquivo markdown com uma tabela de Inputs, uma seção de Process e uma
de Outputs. A tabela de Inputs nomeia os arquivos — e as seções dentro deles — que o estágio carrega, o
que torna a seleção de contexto explícita e editável, em vez de deixada ao julgamento do modelo. A
numeração das pastas codifica a ordem de execução; o diretório de saída de um estágio é o de entrada do
próximo; o intervalo entre eles é o portão de revisão. Trabalho determinístico (buscar, formatar,
renderizar, enviar) fica em scripts locais, não no modelo.

A aritmética é o argumento. As camadas 0–2 custam cerca de 1.300–1.600 tokens, a camada 3 soma
500–2.000, e a camada 4 raramente passa de alguns milhares quando o estágio anterior condensou seu
output, para 2.000–8.000 tokens por estágio. O paper contrasta isso com um prompt monolítico que
carrega as instruções de todos os estágios, todo o material de referência e todos os outputs
anteriores: 30.000–50.000 tokens, a maior parte irrelevante no passo atual. Os totais por estágio
reportados no workspace de exemplo são 5,6k, 5,5k e 4,9k contra 42k da versão monolítica.

O escopo é declarado com a mesma franqueza do design: fluxos sequenciais, revisáveis e repetíveis.
Colaboração multiagente em tempo real, alta concorrência e branching automatizado entre estágios ficam
fora, e o paper diz isso na discussão em vez de esconder nas limitações. Os testes usaram uma única
família de modelos — Claude Code com Opus 4.6 como orquestrador e subagentes Sonnet 4.6 — embora o
protocolo seja agnóstico de modelo no sentido de que especifica arquivos, não chamadas de API.

## Evidência

Três workspaces são descritos: um pipeline de roteiro para animação em três estágios (pesquisa,
roteiro, produção com código Remotion), um pipeline de cinco estágios para decks de curso terminando em
PowerPoint, e um construtor de workspaces cujo output é outro workspace. O protocolo e os workspaces
estão no GitHub sob licença MIT.

Os dados humanos são relatos de campo, não um estudo. Uma comunidade de 52 praticantes, por convite,
cerca o projeto; 33 deles usaram workspaces multiestágio; 30 desses 33 relatam o mesmo padrão de
edição. Praticantes editam muito no estágio 1, pouco no meio e muito de novo no estágio final — 92%,
30% e 78% de frequência aproximada na figura do paper — com as edições iniciais descritas como
definição de direção e as finais como checagem de alinhamento com decisões anteriores.

<figure class="diagram">
  <svg viewBox="0 0 640 240" role="img" aria-label="Gráfico de barras da frequência relatada de edições humanas em três fronteiras de estágio, aproximadamente 92 por cento no estágio um, 30 por cento no estágio dois e 78 por cento no estágio três" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="22" text-anchor="middle">Where humans intervene, by stage</text>
    <line class="d-axis" x1="100" y1="190" x2="600" y2="190" />
    <line class="d-grid" x1="100" y1="152" x2="600" y2="152" stroke-dasharray="3 5" />
    <line class="d-grid" x1="100" y1="115" x2="600" y2="115" stroke-dasharray="3 5" />
    <line class="d-grid" x1="100" y1="77" x2="600" y2="77" stroke-dasharray="3 5" />
    <line class="d-grid" x1="100" y1="40" x2="600" y2="40" stroke-dasharray="3 5" />
    <text class="d-text-low" x="92" y="194" text-anchor="end">0</text>
    <text class="d-text-low" x="92" y="156" text-anchor="end">25</text>
    <text class="d-text-low" x="92" y="119" text-anchor="end">50</text>
    <text class="d-text-low" x="92" y="81" text-anchor="end">75</text>
    <text class="d-text-low" x="92" y="44" text-anchor="end">100</text>
    <rect class="d-box-accent" x="170" y="52" width="80" height="138" rx="3" />
    <text class="d-text-accent" x="210" y="44" text-anchor="middle">92%</text>
    <rect class="d-box" x="300" y="145" width="80" height="45" rx="3" />
    <text class="d-text" x="340" y="137" text-anchor="middle">30%</text>
    <rect class="d-box-accent" x="430" y="73" width="80" height="117" rx="3" />
    <text class="d-text-accent" x="470" y="65" text-anchor="middle">78%</text>
    <text class="d-text" x="210" y="210" text-anchor="middle">stage 1</text>
    <text class="d-text-low" x="210" y="224" text-anchor="middle">direction</text>
    <text class="d-text" x="340" y="210" text-anchor="middle">stage 2</text>
    <text class="d-text-low" x="340" y="224" text-anchor="middle">execution</text>
    <text class="d-text" x="470" y="210" text-anchor="middle">stage 3</text>
    <text class="d-text-low" x="470" y="224" text-anchor="middle">alignment</text>
  </svg>
  <figcaption>Autorrelatado por 30 de 33 praticantes, aproximado e não instrumentado: o U diz que os estágios do meio são restritos o bastante para confiar, e que o estágio final é depuração contra decisões anteriores.</figcaption>
</figure>

Outros dois relatos merecem nota. Usuários não técnicos editaram o comportamento dos estágios editando
markdown — tom, restrições, ênfase — o que num framework significaria mudar código. E três membros da
comunidade sem experiência em programação usaram o construtor para produzir vídeos animados de dez
minutos. A adoção externa é afirmada, não mostrada: o Neuropolitics Lab da Universidade de Edimburgo, o
ICR Research e a Academy of International Affairs em Bonn são citados, com detalhes retidos sob NDAs.

O que falta é qualquer medição daquilo que o paper promete. Não há comparação controlada entre contexto
estagiado e monolítico, nem avaliação da qualidade do output, nem custo por execução em tempo ou
dinheiro, nem teste em uma segunda família de modelos. Os autores dizem isso abertamente na seção de
ameaças à validade.

## Limites e modos de falha

A evidência é uma comunidade por convite, autosselecionada, de 33 usuários que relatam o próprio
comportamento em conversas. Isso admite viés de seleção e de entusiasmo, e o paper nomeia os dois. As
porcentagens 92/30/78 são aproximações dessas conversas, não eventos registrados; o formato em U pode
refletir onde os portões de revisão foram colocados tanto quanto qualquer propriedade do método.

A baseline monolítica é construída, não executada: é o que se obtém ao concatenar toda instrução,
referência e output anterior. Um framework não faria necessariamente isso — escopar contexto por agente
é exatamente o que uma camada de orquestração bem feita faz — então a comparação de 42k contra 2–8k é
prompt estagiado contra prompt não estagiado, não ICM contra LangChain.

O enquadramento exagera a arquitetura em dois pontos. O "um agente" que lê a pasta delega a subagentes
Sonnet, então o método não está livre de orquestração multiagente; ele a realoca na própria delegação
do modelo. E "agnóstico de modelo" é uma propriedade do formato de arquivo, não testada em nenhuma
família além de uma.

A alegação de eficiência está em tokens, que não são o custo que alguém orça. Não há preço por execução,
latência ou tempo humano; e o workspace em si é um artefato que precisa de manutenção — referências
velhas, contratos que derivam, pastas duplicadas. O Git ajuda, mas nada aqui mede se a carga de
manutenção é menor que a do framework substituído.

Por fim, as lacunas de capacidade são reais: retentativas manuais, nenhum usuário concorrente, nenhum
branching automatizado. O paper aceita isso, mas o tamanho da "classe grande e comum" de fluxos que ele
reivindica nunca é estimado, então o trade-off é afirmado, não delimitado.

## O que isso muda

Para trabalho sequencial com revisão humana, contexto é layout, não API. O trabalho do orquestrador —
sequenciar, escopar, manter estado — pode ser feito com numeração, pastas e contratos, e fazer assim
deixa um artefato que um não desenvolvedor consegue editar. Essa é a ideia transferível, e ela sobrevive
à evidência fraca do paper porque é um argumento de design, não empírico.

Observabilidade deveria ser consequência da arquitetura. Se toda passagem de bastão é um arquivo,
trilhas de auditoria e superfícies de edição vêm de graça; se é uma mensagem entre agentes, precisam ser
adicionadas. Sistemas que coordenam por artefatos são mais fáceis de inspecionar do que sistemas que
coordenam por chamadas.

A atenção de revisão segue o U: gaste julgamento humano na direção e no alinhamento com decisões
anteriores, e deixe o meio restrito rodar. O corolário é a melhor direção futura do paper — edições
recorrentes no output são relatos de bug sobre a fonte, e deveriam voltar para o contrato ou para os
arquivos de referência em vez de serem reaplicadas a cada execução.

## Minha leitura
