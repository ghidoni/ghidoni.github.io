---
title: 'LFM3 Technical Report'
authors:
  [
    'Mayank Agarwal',
    'Rouzbeh Amin Tafreshi',
    'Alexander Amini',
    'Ishwarya Ananthabhotla',
    'Farris Atif',
    'Mihir Bafna',
    'David Berrios',
    'Samuel J. Broughton',
    'Jonathan Buchanan',
    'Aldo Gael Carranza',
    'Tanush Chopra',
    'Tarek Dakhran',
    'Song Duong',
    'Alfred Eng',
    'Fernando Fernandes Neto',
    'Sinoué Gad',
    'Akhilesh Deepak Gotmare',
    'Marc Härkönen',
    'Ramin Hasani',
    'Brandon Huang',
    'Saniya Karwa',
    'Calder Katyal',
    'Yuri Khrustalev',
    'Yongmin Kim',
    'Maxime Labonne',
    'Aurélien Lac',
    'Mathias Lechner',
    'Simon Sanghyuk Lee',
    'Zetian Li',
    'Jens Lücke',
    'Karthik Macherla',
    'Anthony Maltsev',
    'Piotr Mazurek',
    'Leonie Monigatti',
    'Edoardo Mosca',
    'Tyler Murray',
    'Khoi Nguyen',
    'Paul Pak',
    'Rom N. Parnichkun',
    'Anna Piunova',
    'Nathan Ranchin',
    'Bettina Schlager',
    'Sina J. Semnani',
    'Tim Seyde',
    'Alay Shah',
    'Ryan Shubert',
    'Satyen Singh',
    'Jimmy T.H. Smith',
    'Samuel Stevens',
    'Aditya Tadimeti',
    'Masao Taketani',
    'Sergei Tilga',
    'Liren Tu',
    'Raahul Vignesh',
    'Jiahui Wang',
    'Kyle Bruce Wheeler',
    'Paul Willot',
    'Changyi Yang',
    'Tianshu Yu',
    'Alex Yuan',
    'Hongkuan Zhang',
  ]
year: 2026
link: 'https://arxiv.org/abs/2612.00514'
kind: preprint
date: 2026-12-10
summary: 'Seis modelos de 2B para edge em um único backbone: 13 das 24 camadas são convoluções com gate, só seis mantêm KV cache crescente, e o modelo de texto média 49,4 em 29 benchmarks contra 47,2 do Qwen3.5-9B.'
status: read
tags: ['architecture', 'inference', 'systems']
draft: false
---

O número interessante no LFM3 não é a média dos benchmarks, e sim o cache. Das 24 camadas do backbone,
13 são convoluções curtas com gate, cinco são atenção em janela deslizante de 256 tokens e apenas seis são
atenção global, então um contexto de 128K tokens custa 1,6 GB de KV cache — contra 4,3 GB do Qwen3.5-4B e
5,6 GB do MiniCPM5-2B, pela aritmética baseada em configurações públicas do paper. Todo o resto decorre
desse orçamento: um backbone de 1,7B e seis modelos de 2B para texto, visão, áudio, omni e decisões em
pipeline, todos publicados como pesos.

## Método

Cada camada é um operador de sequência seguido de uma FFN SwiGLU, ambos envoltos em RMSNorm antes e depois
com conexão residual. O bloco convolucional projeta para $3d$, aplica um gate sobre uma convolução causal
depthwise de $k=7$ posições e projeta de volta; a decodificação guarda seis entradas. Os dois tipos de
atenção são GQA com 16 cabeças de query, quatro de KV e dimensão de cabeça 128, com QK-Norm e um gate
sigmoide por cabeça na saída. Camadas globais aplicam RoPE a metade de cada cabeça com base $10^6$ e
deixam a outra metade sem rotação; camadas de janela deslizante usam RoPE completo com base $10^4$.
Convoluções ocupam as duas primeiras posições e a cada segunda posição depois, então não há duas camadas
de atenção adjacentes, e as atenções alternam entre global e janela deslizante.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Barra mostrando a composição de 24 camadas: treze convoluções com gate, cinco camadas de atenção em janela deslizante e seis globais, e barras comparando o KV cache em 128K tokens do LFM3 com dois baselines" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">Where the cache comes from</text>
    <text class="d-text-low" x="16" y="52">LFM3-1.7B</text>
    <text class="d-text-low" x="16" y="68">24 layers</text>
    <rect class="d-box" x="150" y="42" width="260" height="26" rx="3" />
    <text class="d-text" x="280" y="59" text-anchor="middle">13 gated conv (k=7)</text>
    <rect class="d-box-alt" x="410" y="42" width="100" height="26" rx="3" />
    <text class="d-text-alt" x="460" y="59" text-anchor="middle">5 SWA</text>
    <rect class="d-box-accent" x="510" y="42" width="120" height="26" rx="3" />
    <text class="d-text-accent" x="570" y="59" text-anchor="middle">6 global</text>
    <text class="d-text-low" x="16" y="100">KV cache at 128K tokens (GB)</text>
    <text class="d-text-low" x="16" y="132">LFM3-1.7B</text>
    <rect class="d-box-accent" x="150" y="120" width="128" height="16" rx="3" />
    <text class="d-text-accent" x="286" y="133">1.6</text>
    <text class="d-text-low" x="16" y="162">Qwen3.5-4B</text>
    <rect class="d-box" x="150" y="150" width="344" height="16" rx="3" />
    <text class="d-text" x="502" y="163">4.3</text>
    <text class="d-text-low" x="16" y="192">MiniCPM5-2B</text>
    <rect class="d-box" x="150" y="180" width="448" height="16" rx="3" />
    <text class="d-text" x="606" y="193" text-anchor="end">5.6</text>
    <text class="d-text-low" x="16" y="226">only the six global layers grow with context · 12 KiB per token at 16-bit</text>
  </svg>
  <figcaption>O argumento arquitetural em uma imagem: convolução e janela deslizante mantêm estado limitado, então o cache dependente de contexto é um quarto da pilha, e é isso que faz 128K caber em um celular.</figcaption>
</figure>

O pré-treinamento soma cerca de 22T tokens: 15T de web e dados sintéticos em 4K, 3T de código, matemática
e ciência em 4K, depois 3T de dados agênticos curados em 32K, 500B em 128K e 50B em 256K. O vocabulário é
de 128K e cobre 16 idiomas; a base do RoPE não muda na extensão de contexto porque as camadas globais giram
apenas metade de cada cabeça.

Os componentes multimodais compartilham a mesma busca de hardware. O encoder de visão tem 164M de
parâmetros, 14 camadas alternando convoluções 2D com gate e GQA bidirecional com RoPE axial 2D e embedding
de pares de frames, e seu projetor transforma cada bloco $2\times2$ de patches em um token por
$32\times32$ pixels. O encoder de áudio causal passa log-mel por três convoluções stride-2 e 17 camadas,
emite um token a cada 80 ms e faz prefill enquanto o usuário ainda fala, com tempo até o primeiro token de
até 50 ms. A saída de fala usa o LiquidCodec, 74M de parâmetros, 12 codebooks GFSQ a 12,5 Hz, cujo decoder
roda a 87× o tempo real em uma thread de CPU; um depth decoder de três camadas preenche os 12 códigos de um
frame em três passes paralelos.

O pós-treinamento difere por modelo. Texto passa por SFT, RL misto multi-domínio, destilação on-policy de
seis professores especialistas e RL agêntico em harnesses reais. Visão e áudio fazem mid-training a partir
da base, depois SFT e RL; o omni continua do checkpoint de áudio e adiciona visão. Os modelos d1 respondem
perguntas tipadas em um único prefill, lendo probabilidades em posições fixas sem gerar tokens.

## Evidência

Todas as avaliações foram rodadas pela Liquid AI, com todos os modelos servidos da mesma forma. Em 29
pontuações de texto, o LFM3-1.7B média 49,37 contra 47,24 do Qwen3.5-9B, 39,27 do Qwen3.5-4B e 31,55 do
seu antecessor LFM2.5-2.6B. A vantagem é concentrada: 44,4 contra 37,9 em sete benchmarks de agentes,
melhor nas quatro pontuações de instruction following e em dois dos quatro benchmarks de uso de
ferramentas. Perde onde conhecimento e contexto longo dominam: GPQA Diamond 63,37 contra 80,40, MCP-Atlas
32,57 contra 42,67, codificação agêntica 26,4 contra 34,7 na média, RULER em 128K 65,56 contra 84,63 e
87,11. No AA-Omniscience tem a menor acurácia (7,07) mas o único índice positivo (+0,50): sua taxa de
não-alucinação é 92,93, porque ele declina em vez de chutar.

O modelo de visão e linguagem média 71,4 em 62 benchmarks — acima do Qwen3.5-2B (64,0) e do Gemini 3.5
Flash Lite (70,0), a 0,3 ponto do Gemma 4 12B — e é melhor em grounding visual, raciocínio incorporado e
entendimento de GUI. Desligar o thinking custa 9,3 pontos na média: a maior parte do ganho de pós-treino
chega pelo traço de raciocínio, com o modelo sem thinking em 62,1.

<figure class="diagram">
  <svg viewBox="0 0 640 250" role="img" aria-label="Gráfico de barras divergentes das pontuações por categoria do LFM3-VL-2B menos o GPT-5.6 Luna, mostrando ganhos em grounding, raciocínio incorporado, GUI e multilíngue, e perdas em vídeo e uso agêntico de ferramentas" data-pagefind-ignore>
    <text class="d-text-hi" x="320" y="20" text-anchor="middle">LFM3-VL-2B minus GPT-5.6 Luna, by category</text>
    <line class="d-axis" x1="400" y1="40" x2="400" y2="232" />
    <text class="d-text-low" x="400" y="244" text-anchor="middle">0</text>
    <text class="d-text-low" x="16" y="58">general</text>
    <rect class="d-box-alt" x="283.8" y="50" width="116.2" height="10" rx="2" />
    <text class="d-text-alt" x="277" y="59" text-anchor="end">−6.2</text>
    <text class="d-text-low" x="16" y="76">perception</text>
    <rect class="d-box-accent" x="400" y="68" width="86.3" height="10" rx="2" />
    <text class="d-text-accent" x="492" y="77">+4.6</text>
    <text class="d-text-low" x="16" y="94">document / OCR</text>
    <rect class="d-box-alt" x="390.6" y="86" width="9.4" height="10" rx="2" />
    <text class="d-text-alt" x="384" y="95" text-anchor="end">−0.5</text>
    <text class="d-text-low" x="16" y="112">math / logic</text>
    <rect class="d-box-alt" x="240.6" y="104" width="159.4" height="10" rx="2" />
    <text class="d-text-alt" x="234" y="113" text-anchor="end">−8.5</text>
    <text class="d-text-low" x="16" y="130">grounding</text>
    <rect class="d-box-accent" x="400" y="122" width="86.3" height="10" rx="2" />
    <text class="d-text-accent" x="492" y="131">+4.6</text>
    <text class="d-text-low" x="16" y="148">embodied</text>
    <rect class="d-box-accent" x="400" y="140" width="54.4" height="10" rx="2" />
    <text class="d-text-accent" x="460" y="149">+2.9</text>
    <text class="d-text-low" x="16" y="166">GUI</text>
    <rect class="d-box-accent" x="400" y="158" width="11.3" height="10" rx="2" />
    <text class="d-text-accent" x="417" y="167">+0.6</text>
    <text class="d-text-low" x="16" y="184">video</text>
    <rect class="d-box-alt" x="182.5" y="176" width="217.5" height="10" rx="2" />
    <text class="d-text-alt" x="176" y="185" text-anchor="end">−11.6</text>
    <text class="d-text-low" x="16" y="202">multilingual</text>
    <rect class="d-box-accent" x="400" y="194" width="43.1" height="10" rx="2" />
    <text class="d-text-accent" x="449" y="203">+2.3</text>
    <text class="d-text-low" x="16" y="220">agentic</text>
    <rect class="d-box-alt" x="145" y="212" width="255" height="10" rx="2" />
    <text class="d-text-alt" x="139" y="221" text-anchor="end">−13.6</text>
  </svg>
  <figcaption>Tabela 14: um modelo de 2B vence um modelo proprietário em grounding, raciocínio incorporado, GUI e multilíngue, e perde vídeo e uso agêntico de ferramentas por dois dígitos — as duas categorias que exigem mais frames e mais turnos.</figcaption>
</figure>

Áudio reporta 6,23 de WER médio em oito conjuntos de ASR em inglês e 6,03 no FLEURS em nove idiomas — o
menor entre os modelos avaliados nos nove — e o melhor UTMOSv2 (3,83) entre os modelos avaliados em síntese
de fala. O modelo omni marca 70,09 no Daily-Omni contra 61,32 do Qwen2.5-Omni-7B e lidera 6 de 10
pontuações cross-modais, mas perde no OmniBench geral e no visual QA falado geral. Os modelos de decisão
chegam a 70,2 em 25 benchmarks públicos de decisão contra 65,4 do d1-3B, a 5,7 ms por pergunta em uma H100.

Números de edge e serving são a evidência operacional mais forte: 43,7 tokens/s de decodificação em um
iPhone 17 Pro contra 15,8 do melhor baseline, 230,5 em um M5 Max, 41.710 tokens de saída por segundo com
1.024 requisições concorrentes em uma B300. Em 128K, o app do iPhone sobrevive até 262K tokens com 5,24 GB
enquanto os quatro baselines são mortos.

## Limites e modos de falha

As avaliações são feitas pelo próprio laboratório, e as médias são médias não ponderadas sobre conjuntos de
benchmarks escolhidos pelos autores: 29 pontuações de texto, 62 de visão, 25 de decisão. Isso faz de 49,37
contra 47,24 uma afirmação sobre este portfólio, não uma ordenação geral de capacidade. Vários benchmarks
são recentes ou internos (LiveClaw, Claw-Eval, EnterpriseOps-Gym, um board interno de decisão), e não há
análise de contaminação para nenhum deles.

As configurações dos baselines são escolhidas pelos autores: Gemini em esforço mínimo de raciocínio,
GPT-5.6 Luna em médio, InternVL3.5-4B pontuado como o melhor entre suas execuções com e sem raciocínio por
benchmark, e modelos sem vídeo nativo recebendo frames amostrados. Esses ajustes podem mover uma média de
categoria mais do que os 0,3 ponto de distância para o Gemma 4 12B.

Não há seeds ou intervalos de confiança para as tabelas de benchmark; as medições do codec trazem desvios
padrão, as pontuações dos modelos de linguagem não. Execuções únicas a temperatura 0,6 não resolvem as
diferenças de um ou dois pontos das quais várias comparações de categoria dependem.

O compute de treino não é reportado — sem horas de GPU, tamanho de cluster ou proporções da mistura além
das contagens de tokens por estágio. A busca de hardware é descrita pelo resultado, não pelo orçamento, e
nenhuma mudança individual do backbone (RoPE parcial, gates de cabeça, sandwich norm, tamanho de kernel) é
ablacionada, então a seleção da busca é a única evidência de que ajudam.

A alegação de 2,2× do encoder de visão pareia cada encoder com o mesmo modelo de linguagem de 230M e média
13 benchmarks; os dois encoders chegam a 55,9 e diferenças por benchmark não são testadas. Comparações de KV
cache são calculadas de configurações públicas, não medidas, e a alegação multilíngue é condicional à
interseção de nove idiomas entre os modelos comparados. "Pesos abertos" aqui significa a LFM Open License
v1.0, não uma licença aprovada pela OSI. O omni não raciocina e tem contexto de 32K, o áudio faz transcrição
ao vivo só em inglês, e o d1 degrada acima de cerca de 64K tokens de estado.

## O que isso muda

O KV cache é um orçamento de arquitetura, não um detalhe de inferência. Restringir o estado dependente de
contexto a 6 de 24 camadas é o que permite a um modelo de 1,7B guardar 128K tokens em 1,6 GB e sobreviver
em um celular, e é um alvo de design mais útil que a contagem de parâmetros para edge.

Co-desenhe os encoders com o dispositivo. A vantagem de 2,2× de compute do encoder de visão com a mesma
qualidade medida e os 50 ms até o primeiro token do encoder de áudio vêm de buscar cada componente contra o
mesmo orçamento de hardware do backbone.

Decisões não precisam de geração. As respostas tipadas do d1 — probabilidades lidas em posições fixas de um
prefill — dão 5,7 ms de latência e 70,2 de média em benchmarks de decisão, um padrão de serving que serve
etapas de pipeline melhor do que pedir JSON a um modelo de chat.
