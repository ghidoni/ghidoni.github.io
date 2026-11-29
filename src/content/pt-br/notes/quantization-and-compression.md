---
title: 'Quantização e compressão de modelos'
summary: 'Reduzindo ocupação de memória, pressão de banda e custo computacional por meio de formatos de baixa precisão e poda.'
tags: ['inference', 'efficiency']
created: 2026-11-28
updated: 2026-11-28
order: 110
draft: false
---

Um modelo de 70B em BF16 ocupa $\sim 140\text{ GB}$ de VRAM só para os pesos — exigindo várias GPUs de ponta antes mesmo de um único token de KV ser alocado. As técnicas de compressão reduzem as representações de pesos e de cache para caber modelos maiores em menos GPUs e dobrar ou quadruplicar a velocidade de decodificação limitada por memória.

## Quantização

Mapear tensores contínuos de alta precisão (FP32 / BF16) para inteiros discretos de baixa resolução de bits ou mini-floats (FP8, INT8, INT4, FP4). Na quantização afim uniforme, um valor de ponto flutuante $x$ é mapeado para um inteiro $q$ por meio de um **fator de escala** $s$ e de um **zero-point** $z$ opcional:

$$
q = \text{clamp}\!\left(\text{round}\!\left(\frac{x}{s}\right) + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s\,(q - z)
$$

Como um único valor outlier pode esticar $s$ e esmagar a resolução de todos os outros números do tensor, a quantização moderna de LLMs calcula escalas em granularidade fina — **por canal** ou **por grupo** (por exemplo, 1 escala a cada 32, 64 ou 128 pesos, como em MXFP4 / NVFP4 / GPTQ / AWQ).

<figure class="diagram">
  <svg viewBox="0 0 640 206" role="img" aria-label="Quantização uniforme mapeando pesos BF16 contínuos para bins inteiros discretos de 4 bits com escala s e erro de arredondamento" data-pagefind-ignore>
    <defs>
      <marker id="qnt-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <!-- Continuous BF16 line -->
    <text class="d-text-hi" x="20" y="34">Continuous (BF16)</text>
    <line class="d-axis" x1="48" y1="62" x2="592" y2="62" />
    <!-- Sample continuous weight dots -->
    <circle cx="96" cy="62" r="4.5" fill="var(--accent-2)" />
    <text class="d-text-alt" x="96" y="48" text-anchor="middle">-0.83</text>
    <circle cx="218" cy="62" r="4.5" fill="var(--accent-2)" />
    <text class="d-text-alt" x="218" y="48" text-anchor="middle">-0.27</text>
    <circle cx="348" cy="62" r="4.5" fill="var(--accent-2)" />
    <text class="d-text-alt" x="348" y="48" text-anchor="middle">+0.14</text>
    <circle cx="514" cy="62" r="4.5" fill="var(--accent-2)" />
    <text class="d-text-alt" x="514" y="48" text-anchor="middle">+0.79</text>
    <!-- Discrete INT grid line -->
    <text class="d-text-accent" x="20" y="136">Discrete Grid (e.g. INT4)</text>
    <line class="d-axis" x1="48" y1="158" x2="592" y2="158" />
    <!-- 9 tick marks spaced by 64px from 64 to 576 -->
    <g class="d-line-accent">
      <line x1="64" y1="150" x2="64" y2="166" />
      <line x1="128" y1="150" x2="128" y2="166" />
      <line x1="192" y1="150" x2="192" y2="166" />
      <line x1="256" y1="150" x2="256" y2="166" />
      <line x1="320" y1="150" x2="320" y2="166" />
      <line x1="384" y1="150" x2="384" y2="166" />
      <line x1="448" y1="150" x2="448" y2="166" />
      <line x1="512" y1="150" x2="512" y2="166" />
      <line x1="576" y1="150" x2="576" y2="166" />
    </g>
    <g class="d-text-low" text-anchor="middle">
      <text x="64" y="182">-4</text>
      <text x="128" y="182">-3</text>
      <text x="192" y="182">-2</text>
      <text x="256" y="182">-1</text>
      <text x="320" y="182">0</text>
      <text x="384" y="182">+1</text>
      <text x="448" y="182">+2</text>
      <text x="512" y="182">+3</text>
      <text x="576" y="182">+4</text>
    </g>
    <!-- Snap arrows from continuous dots to nearest grid bin -->
    <line class="d-line-accent" stroke-dasharray="4 3" x1="96" y1="68" x2="125" y2="144" marker-end="url(#qnt-arr)" />
    <line class="d-line-accent" stroke-dasharray="4 3" x1="218" y1="68" x2="194" y2="144" marker-end="url(#qnt-arr)" />
    <line class="d-line-accent" stroke-dasharray="4 3" x1="348" y1="68" x2="322" y2="144" marker-end="url(#qnt-arr)" />
    <line class="d-line-accent" stroke-dasharray="4 3" x1="514" y1="68" x2="512" y2="144" marker-end="url(#qnt-arr)" />
    <!-- Step size bracket -->
    <line class="d-line" x1="384" y1="194" x2="448" y2="194" />
    <text class="d-text-accent" x="416" y="203" text-anchor="middle">step = scale s</text>
    <text class="d-text-low" x="200" y="202" text-anchor="middle">rounding residual = |x − s·q|</text>
  </svg>
  <figcaption>A quantização encaixa valores contínuos no ponto de grade discreto mais próximo, espaçado pela escala s. Tamanhos de grupo menores mantêm s apertada, para que o erro de quantização permaneça baixo.</figcaption>
</figure>

## PTQ (quantização pós-treinamento)

Quantizar um checkpoint já treinado em minutos a horas, sem retreinamento completo — tipicamente passando algumas centenas de amostras de calibração pelo modelo para medir estatísticas de ativação e escolher escalas ótimas ou ajustes de arredondamento. As principais famílias de PTQ incluem **GPTQ** (arredondamento guiado por Hessiana de segunda ordem), **AWQ** (Activation-Aware Weight Quantization, protegendo os ~1% canais de peso mais salientes) e **SmoothQuant**.

## QAT (treinamento ciente de quantização)

Inserir quantização simulada (operações de "fake quantize" de arredondar e desquantizar usando um estimador de gradiente straight-through) no passe forward durante o treino ou o fine-tuning. Os pesos se adaptam ativamente ao redor do ruído de arredondamento de baixa precisão, recuperando quase toda a qualidade perdida em precisões agressivas como INT4 / FP4 ou pesos ternários/1,58 bit.

## Quantização somente de pesos vs. pesos-ativações (W4A16 vs. W8A8 / FP8)

Os dois principais regimes de quantização para serving atacam gargalos de hardware diferentes:

- **Quantização somente de pesos (`W4A16` / `W8A16`)** armazena os pesos em formato de 4 ou 8 bits na VRAM e os desquantiza em tempo real para BF16/FP16 dentro dos registradores imediatamente antes da multiplicação de matrizes. Como a decodificação com batch pequeno é estritamente limitada pela banda de memória, cortar os bytes dos pesos em $4\times$ gera quase um ganho de velocidade de decodificação de $3\times$–$4\times$ com perda mínima de acurácia.
- **Quantização de pesos-ativações (`W8A8` INT8, `FP8` ou `NVFP4`)** quantiza *tanto* os pesos quanto as ativações vivas, para que as multiplicações de matrizes executem diretamente em Tensor Cores de baixa precisão — acelerando o prefill **limitado por compute** e batches de serving de alta concorrência em até $2\times$–$4\times$.

## Outliers de ativação

Transformers acima de ~6B parâmetros desenvolvem espontaneamente picos de magnitude extrema ($10\times$–$100\times$ maiores que os valores típicos) concentrados sistematicamente em um punhado minúsculo de canais do estado oculto. Embora os pesos sejam suaves e fáceis de quantizar, esses outliers de ativação esticam a escala de quantização $s$ e arruínam a quantização `W8A8` ingênua.

Os remédios modernos atacam os outliers estruturalmente:

- **SmoothQuant / AWQ** aplicam um reescalonamento por canal algebricamente equivalente $X W = (X\,\text{diag}(s)^{-1})(\text{diag}(s)\,W)$, migrando a dificuldade de escala das ativações com picos para os pesos muito mais suaves.
- **Quantização baseada em rotação (QuaRot, SpinQuant)** multiplica ativações e pesos por matrizes de rotação ortogonais de Hadamard ($Q Q^\top = I$), espalhando os picos outliers uniformemente por todos os canais antes da quantização em 4 bits.

<figure class="diagram">
  <svg viewBox="0 0 640 218" role="img" aria-label="Picos outliers de ativação ao longo dos canais ocultos antes e depois do reescalonamento do SmoothQuant" data-pagefind-ignore>
    <defs>
      <marker id="out-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="var(--accent)" />
      </marker>
    </defs>
    <!-- Left panel: Raw activations with massive outlier spike -->
    <text class="d-text-hi" x="138" y="24" text-anchor="middle">Before: Activation Outliers</text>
    <line class="d-axis" x1="30" y1="160" x2="246" y2="160" />
    <line class="d-axis" x1="30" y1="38" x2="30" y2="160" />
    <!-- Bars: 9 channels, channel 4 is massive spike -->
    <rect class="d-box" x="40" y="140" width="16" height="20" rx="2" />
    <rect class="d-box" x="62" y="136" width="16" height="24" rx="2" />
    <rect class="d-box" x="84" y="144" width="16" height="16" rx="2" />
    <rect class="d-box-alt" x="106" y="46" width="16" height="114" rx="2" />
    <rect class="d-box" x="128" y="138" width="16" height="22" rx="2" />
    <rect class="d-box" x="150" y="142" width="16" height="18" rx="2" />
    <rect class="d-box-alt" x="172" y="70" width="16" height="90" rx="2" />
    <rect class="d-box" x="194" y="139" width="16" height="21" rx="2" />
    <rect class="d-box" x="216" y="143" width="16" height="17" rx="2" />
    <text class="d-text-alt" x="114" y="40" text-anchor="middle">100× spike</text>
    <text class="d-text-low" x="138" y="178" text-anchor="middle">hidden channels →</text>
    <text class="d-text-low" x="138" y="196" text-anchor="middle">huge scale s crushes normal channels</text>
    <!-- Center transform arrow -->
    <line class="d-line-accent" x1="264" y1="106" x2="368" y2="106" marker-end="url(#out-arr)" />
    <text class="d-text-accent" x="316" y="92" text-anchor="middle">Smooth / Rotate</text>
    <text class="d-text-low" x="316" y="124" text-anchor="middle">(X·S⁻¹)(S·W)</text>
    <text class="d-text-low" x="316" y="138" text-anchor="middle">exact same output</text>
    <!-- Right panel: Smoothed activations -->
    <text class="d-text-accent" x="500" y="24" text-anchor="middle">After: Smooth &amp; Quantizable</text>
    <line class="d-axis" x1="392" y1="160" x2="608" y2="160" />
    <line class="d-axis" x1="392" y1="38" x2="392" y2="160" />
    <rect class="d-cell-hi" x="402" y="124" width="16" height="36" rx="2" />
    <rect class="d-cell-hi" x="424" y="120" width="16" height="40" rx="2" />
    <rect class="d-cell-hi" x="446" y="128" width="16" height="32" rx="2" />
    <rect class="d-cell-hi" x="468" y="114" width="16" height="46" rx="2" />
    <rect class="d-cell-hi" x="490" y="122" width="16" height="38" rx="2" />
    <rect class="d-cell-hi" x="512" y="126" width="16" height="34" rx="2" />
    <rect class="d-cell-hi" x="534" y="118" width="16" height="42" rx="2" />
    <rect class="d-cell-hi" x="556" y="123" width="16" height="37" rx="2" />
    <rect class="d-cell-hi" x="578" y="127" width="16" height="33" rx="2" />
    <line class="d-line-dashed" x1="392" y1="110" x2="608" y2="110" />
    <text class="d-text-accent" x="500" y="102" text-anchor="middle">tight dynamic range</text>
    <text class="d-text-low" x="500" y="178" text-anchor="middle">hidden channels →</text>
    <text class="d-text-low" x="500" y="196" text-anchor="middle">full INT8 / FP8 / FP4 precision preserved</text>
  </svg>
  <figcaption>Alguns poucos canais de ativação extremos forçam a quantização ingênua a esticar a escala da grade. Migrar a escala para os pesos (SmoothQuant) ou aplicar rotações ortogonais (QuaRot) achata os picos sem alterar o resultado matemático.</figcaption>
</figure>

## Quantização do KV cache

Comprimir os tensores Key e Value armazenados em cache de BF16 para **FP8** (virtualmente sem perdas em GPUs modernas) ou **INT4/INT8**. Como o KV cache domina a memória em contextos longos e batches de serving grandes, reduzir a precisão do KV pela metade ou a um quarto multiplica diretamente o número máximo de requisições concorrentes que um servidor consegue manter.

## Poda

Remover parâmetros redundantes para reduzir o tamanho do modelo e o compute:

- **Poda não estruturada** zera pesos individuais (produzindo matrizes esparsas difíceis de acelerar sem hardware especializado de esparsidade estruturada 2:4).
- **Poda estruturada** remove cabeças de atenção inteiras, neurônios de FFN, canais ocultos ou camadas transformer (muitas vezes seguida de uma breve recuperação por destilação), produzindo ganhos imediatos de velocidade em tempo de parede (wall-clock) em hardware padrão.
