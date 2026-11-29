---
title: 'Avaliação e sistemas aplicados'
summary: 'Avaliando capacidades de transformers, diagnosticando modos de falha e ancorando modelos com recuperação e ferramentas.'
tags: ['evaluation', 'systems']
created: 2026-11-28
updated: 2026-11-28
order: 130
draft: false
---

A perda de treino e a perplexidade acompanham a qualidade de modelagem de forma suave, mas a utilidade a jusante depende de raciocínio no mundo real, ancoragem factual, recall de contexto longo e interação limpa com ferramentas externas.

## Benchmarks e contaminação de dados

Suítes de avaliação padronizadas que medem capacidades em vários domínios — conhecimento (MMLU-Pro), ciência em nível de pós-graduação (GPQA), engenharia de software do mundo real (SWE-bench) e matemática de competição (AIME).

Duas armadilhas tornam os rankings de benchmark fáceis de interpretar errado:

- **Contaminação de dados** ocorre quando perguntas de avaliação (ou paráfrases próximas) vazam para corpora de pré-treinamento da web ou de pós-treinamento sintético, permitindo que os modelos pontuem alto por memorização em vez de generalização.
- **Saturação de benchmark** acontece quando os modelos de fronteira passam dos 90%, deixando pouco espaço para separar ganhos genuínos de capacidade de ruído de formatação — o que impulsiona a migração para avaliações ao vivo, atualizadas regularmente ou privadas e mantidas fora do alcance.

## Alucinação

A tendência de modelos de linguagem a gerar afirmações fluentes e confiantes que são factualmente falsas ou não sustentadas pelo contexto fornecido. Como o pré-treinamento de próximo token recompensa continuações plausíveis e benchmarks padrão de múltipla escolha/QA penalizam a abstenção ("não sei") menos do que o chute, modelos descalibrados acabam fabricando citações, APIs ou números quando estão incertos.

## Needle-in-a-Haystack (NIAH)

Um teste de estresse diagnóstico para modelos de contexto longo: um fato específico ("agulha") é inserido em **profundidades** variadas (0%–100% do início ao fim) dentro de um longo documento distrator ("palheiro") ao longo de **comprimentos de contexto** crescentes (por exemplo, de 8K a 1M de tokens), e pede-se ao modelo que o recupere.

Modos de falha clássicos de transformers aparecem vividamente nos mapas de calor do NIAH — especialmente a degradação **"lost in the middle"**, em que os modelos recordam fatos perto do início e do fim de um prompt longo com muito mais confiabilidade do que fatos enterrados no meio. Variantes mais difíceis, com múltiplas agulhas e raciocínio (como o RULER), vão além da busca literal para testar agregação e síntese multi-hop em contextos longos.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Mapa de calor de avaliação Needle-in-a-Haystack ilustrando a degradação de recall lost-in-the-middle em comprimentos de contexto muito longos" data-pagefind-ignore>
    <!-- Y-axis label -->
    <text class="d-text-low" x="22" y="106" text-anchor="middle" transform="rotate(-90 22 106)">Needle Depth (%)</text>
    <g class="d-text-low" text-anchor="end">
      <text x="64" y="48">0%</text>
      <text x="64" y="80">25%</text>
      <text x="64" y="112">50%</text>
      <text x="64" y="144">75%</text>
      <text x="64" y="176">100%</text>
    </g>
    <!-- 6 columns (4K, 16K, 32K, 64K, 128K, 256K) x 5 rows, cell 56x28 + gap 4, start x=74, y=30 -->
    <g transform="translate(74,30)">
      <!-- Row 0 (0% - start of context: strong recall) -->
      <rect class="d-cell-hi" x="0" y="0" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="60" y="0" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="120" y="0" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="180" y="0" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="240" y="0" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="300" y="0" width="54" height="26" rx="3" />
      <!-- Row 1 (25%) -->
      <rect class="d-cell-hi" x="0" y="30" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="60" y="30" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="120" y="30" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="180" y="30" width="54" height="26" rx="3" /><rect class="d-cell-alt" x="240" y="30" width="54" height="26" rx="3" /><rect class="d-box-muted" x="300" y="30" width="54" height="26" rx="3" />
      <!-- Row 2 (50% - middle degrades earliest) -->
      <rect class="d-cell-hi" x="0" y="60" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="60" y="60" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="120" y="60" width="54" height="26" rx="3" /><rect class="d-cell-alt" x="180" y="60" width="54" height="26" rx="3" /><rect class="d-box-muted" x="240" y="60" width="54" height="26" rx="3" /><rect class="d-box-muted" x="300" y="60" width="54" height="26" rx="3" />
      <!-- Row 3 (75%) -->
      <rect class="d-cell-hi" x="0" y="90" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="60" y="90" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="120" y="90" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="180" y="90" width="54" height="26" rx="3" /><rect class="d-cell-alt" x="240" y="90" width="54" height="26" rx="3" /><rect class="d-box-muted" x="300" y="90" width="54" height="26" rx="3" />
      <!-- Row 4 (100% - recency keeps strong recall) -->
      <rect class="d-cell-hi" x="0" y="120" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="60" y="120" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="120" y="120" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="180" y="120" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="240" y="120" width="54" height="26" rx="3" /><rect class="d-cell-hi" x="300" y="120" width="54" height="26" rx="3" />
      <!-- Callout text inside missed middle -->
      <text class="d-text-low" x="297" y="77" text-anchor="middle">lost in middle</text>
    </g>
    <!-- X-axis labels -->
    <g class="d-text-low" text-anchor="middle">
      <text x="101" y="194">4K</text>
      <text x="161" y="194">16K</text>
      <text x="221" y="194">32K</text>
      <text x="281" y="194">64K</text>
      <text x="341" y="194">128K</text>
      <text x="401" y="194">256K</text>
      <text x="251" y="212">Context Length (tokens) →</text>
    </g>
    <!-- Right Legend -->
    <rect class="d-box" x="452" y="34" width="172" height="142" rx="6" />
    <text class="d-text-hi" x="468" y="58">Recall Score</text>
    <rect class="d-cell-hi" x="468" y="72" width="18" height="14" rx="2" /><text class="d-text-accent" x="494" y="83">100% (exact)</text>
    <rect class="d-cell-alt" x="468" y="98" width="18" height="14" rx="2" /><text class="d-text-alt" x="494" y="109">partial recall</text>
    <rect class="d-box-muted" x="468" y="124" width="18" height="14" rx="2" /><text class="d-text-low" x="494" y="135">missed</text>
    <text class="d-text-low" x="468" y="162">effective &lt; nominal L</text>
  </svg>
  <figcaption>Um mapa de calor NIAH típico mostrando como o recall de contexto longo costuma permanecer nítido perto do início (0%) e do fim (100%) de um prompt, enquanto se degrada primeiro no meio, além do comprimento efetivo de contexto do modelo.</figcaption>
</figure>

## RAG (Retrieval-Augmented Generation)

Desacoplar o motor de raciocínio de um modelo da memória paramétrica estática, recuperando documentos externos relevantes no momento da inferência — normalmente combinando busca densa por similaridade vetorial, busca lexical (BM25) e um reranker cross-encoder — e injetando os melhores trechos no contexto do prompt. O RAG mantém as respostas ancoradas em fontes frescas, privadas ou auditáveis sem retreinar os pesos.

## Uso de ferramentas / function calling

Treinar modelos (via SFT e RL) para emitir chamadas estruturadas a ferramentas externas — busca na web, bancos SQL, sandboxes Python, sistemas de arquivos ou APIs —, pausar a geração enquanto o host executa a chamada, anexar a saída da ferramenta de volta à janela de contexto e continuar o raciocínio em um loop de múltiplos passos. O uso de ferramentas transforma um gerador de texto estático em um **agente** capaz de verificar fatos, executar código e tomar ações no mundo real.

<figure class="diagram">
  <svg viewBox="0 0 640 206" role="img" aria-label="Comparação lado a lado entre o pipeline de recuperação RAG de passada única e o loop agêntico de uso de ferramentas em múltiplos passos" data-pagefind-ignore>
    <defs>
      <marker id="rag-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--text-mid)" />
      </marker>
      <marker id="rag-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
      <marker id="rag-arr-alt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent-2)" />
      </marker>
    </defs>
    <!-- Top: Classic RAG (single-shot) -->
    <text class="d-text-hi" x="18" y="24">RAG (Fixed Single-Pass Retrieval)</text>
    <rect class="d-box" x="18" y="38" width="76" height="36" rx="5" /><text class="d-text" x="56" y="60" text-anchor="middle">Query</text>
    <line class="d-line" x1="94" y1="56" x2="124" y2="56" marker-end="url(#rag-arr)" />
    <rect class="d-box-alt" x="130" y="38" width="138" height="36" rx="5" /><text class="d-text-alt" x="199" y="60" text-anchor="middle">Retrieve + Rerank</text>
    <line class="d-line" x1="268" y1="56" x2="298" y2="56" marker-end="url(#rag-arr)" />
    <rect class="d-box" x="304" y="38" width="124" height="36" rx="5" /><text class="d-text" x="366" y="60" text-anchor="middle">Prompt + Docs</text>
    <line class="d-line" x1="428" y1="56" x2="458" y2="56" marker-end="url(#rag-arr)" />
    <rect class="d-box-accent" x="464" y="38" width="66" height="36" rx="5" /><text class="d-text-accent" x="497" y="60" text-anchor="middle">LLM</text>
    <line class="d-line" x1="530" y1="56" x2="554" y2="56" marker-end="url(#rag-arr)" />
    <rect class="d-box" x="560" y="38" width="66" height="36" rx="5" /><text class="d-text-hi" x="593" y="60" text-anchor="middle">Answer</text>
    <!-- Divider -->
    <line class="d-grid" x1="16" y1="92" x2="624" y2="92" />
    <!-- Bottom: Tool Use / Agentic Loop -->
    <text class="d-text-accent" x="18" y="114">Tool Use / Agent Loop (Iterative, Model-Driven)</text>
    <rect class="d-box" x="18" y="132" width="76" height="38" rx="5" /><text class="d-text" x="56" y="155" text-anchor="middle">Task</text>
    <line class="d-line" x1="94" y1="151" x2="132" y2="151" marker-end="url(#rag-arr)" />
    <!-- LLM Core -->
    <rect class="d-box-accent" x="138" y="126" width="136" height="50" rx="6" />
    <text class="d-text-accent" x="206" y="148" text-anchor="middle">LLM Policy</text>
    <text class="d-text-low" x="206" y="165" text-anchor="middle">plan &amp; emit call</text>
    <!-- Loop to Tools -->
    <path class="d-line-accent" d="M 274,140 L 348,140" marker-end="url(#rag-arr-acc)" />
    <text class="d-text-accent" x="311" y="132" text-anchor="middle">tool call</text>
    <rect class="d-box-alt" x="354" y="126" width="144" height="50" rx="6" />
    <text class="d-text-alt" x="426" y="148" text-anchor="middle">External Tools</text>
    <text class="d-text-low" x="426" y="165" text-anchor="middle">code · search · APIs</text>
    <path class="d-line-alt" d="M 354,164 L 280,164" marker-end="url(#rag-arr-alt)" />
    <text class="d-text-alt" x="315" y="182" text-anchor="middle">observation</text>
    <!-- Exit to final answer -->
    <line class="d-line" x1="498" y1="151" x2="546" y2="151" marker-end="url(#rag-arr)" />
    <rect class="d-box" x="552" y="132" width="74" height="38" rx="5" /><text class="d-text-hi" x="589" y="155" text-anchor="middle">Answer</text>
    <text class="d-text-low" x="316" y="198" text-anchor="middle">repeats until verified or complete</text>
  </svg>
  <figcaption>O RAG clássico recupera contexto uma vez, antes da geração. O uso de ferramentas coloca o LLM no controle de um loop iterativo — emitindo chamadas, inspecionando observações e se autocorrigindo antes de responder.</figcaption>
</figure>
