---
title: 'Começando um diário para o modelo de fundação de transações'
date: 2026-11-16
summary: 'Por que este site existe e por que o trabalho é dividido entre um diário datado e uma biblioteca permanente.'
tags: ['meta', 'tfm']
draft: false
---

Estou construindo um modelo de fundação para dados de transações. Esta é a primeira entrada do que
será um diário contínuo desse trabalho — decisões, becos sem saída, benchmarks e, de vez em quando,
algum resultado que vale a pena guardar.

A motivação é direta. Transações são uma modalidade sequencial com gramática própria: tipos de
evento, valores, timestamps, contrapartes e uma ordem que carrega a maior parte do sinal. Modelos de
linguagem de propósito geral nunca viram essa distribuição. Em princípio, um modelo pré-treinado em
sequências de eventos financeiros deveria aprender representações que transferem entre instituições,
produtos e tarefas, do mesmo jeito que um modelo de texto transfere entre domínios.

Este site tem duas metades, e a divisão é deliberada:

- **Escrita** (esta página) é cronológica. Registra o que eu fiz e o que aprendi em um determinado
  momento. As entradas são datadas e nunca reescritas.
- **[Notas](/pt-br/notes/)** é uma biblioteca permanente. Uma página por conceito —
  [pré-treinamento](/pt-br/notes/pretraining/), [fine-tuning](/pt-br/notes/fine-tuning/),
  [prefill](/pt-br/notes/prefill/),
  [empacotamento de sequências](/pt-br/notes/sequence-packing/) — revisada conforme meu entendimento
  melhora. Cada página traz uma data de "revisado em" para deixar claro se ela continua atualizada.

O raciocínio é que um diário de projeto e uma página de referência falham de maneiras opostas. Um
diário editado em silêncio deixa de ser confiável sobre o que de fato aconteceu. Uma página de
referência que nunca é revisada vira um fóssil. Mantê-los em coleções separadas, com schemas
separados, faz cada um ser honesto.

## O que vem a seguir

O trabalho imediato é dados: definir o schema de eventos, decidir o que é um token e construir um
pipeline capaz de produzir blocos de treino empacotados e mascarados a uma taxa útil. Notas sobre
essas peças vão para a biblioteca conforme se estabilizarem; progresso e erros vão para cá.

Se quiser acompanhar, o [feed RSS](/pt-br/rss.xml) carrega o diário.
