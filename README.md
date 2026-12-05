# TrustLoop

A two-stage evaluation framework for detecting hallucinations
in Retrieval-Augmented Generation (RAG) systems while balancing
detection reliability, computational efficiency, and LLM usage.

## Overview

Large Language Models (LLMs) can generate responses that are
factually unsupported by the retrieved context, even when
relevant information is available.

TrustLoop investigates a hybrid evaluation approach that combines
lightweight pretrained evaluators with an LLM-based verifier.
The objective is to determine whether reliable hallucination
detection can be achieved without relying on an LLM to evaluate
every response.

## Architecture

### Stage 1 — Lightweight Evaluation

Stage 1 uses two pretrained hallucination detection models:

- **HHEM:** Evaluates the groundedness of a generated response
  against the retrieved context.
- **LettuceDetect:** Detects unsupported information within
  generated responses.

Stage 1 produces one of three routing decisions:

- `FINAL_GROUNDED`
- `FINAL_HALLUCINATED`
- `SEND_TO_STAGE2`

Two Stage 1 architectures are investigated:

**Sequential Architecture**

HHEM evaluates every response. LettuceDetect is selectively
invoked for responses that fall within HHEM's uncertainty region.

**Parallel Architecture**

Both evaluators assess every response, and their predictions
are combined to determine the final routing decision.

### Stage 2 — LLM-Based Verification

Responses that are not confidently resolved in Stage 1 are
escalated to an LLM verifier for further groundedness evaluation.

This selective verification approach aims to reduce LLM usage
while maintaining reliable hallucination detection.

## Dataset

The project uses the Question Answering (QA) subset of RAGTruth,
a manually annotated hallucination detection benchmark for
Retrieval-Augmented Generation systems.

Evaluation is performed on 900 responses from the official
RAGTruth QA test subset.

Hallucination is treated as the positive class throughout
the classification evaluation.

## Experimental Evaluation

The framework evaluates the following dimensions:

### Classification Performance

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

### Routing Effectiveness

- Stage 1 coverage
- Stage 2 deferral rate
- Estimated LLM call reduction

### Computational Efficiency

- Individual evaluator latency
- Combined inference time
- Evaluator utilization
- Average inference time per response

### Architecture Comparison

The sequential and parallel architectures are compared to
understand the trade-offs between hallucination detection
performance, coverage, computational efficiency, and LLM usage.

Stage 1 classification metrics are interpreted alongside
coverage because the architectures may finalize different
subsets of the test dataset.

## Key Findings

The sequential Stage 1 architecture:

- Finalized 87% of the test responses without LLM verification.
- Reduced LettuceDetect calls by 70.67%.
- Achieved 90.17% accuracy and 62.07% F1-score on finalized
  responses.
- Deferred 13% of responses to Stage 2 for further evaluation.

These results demonstrate the trade-off between selective
classification, hallucination detection reliability, and
computational efficiency.

## Project Structure

    TrustLoop/
    ├── data/        Dataset files
    ├── docs/        Project documentation
    ├── models/      Local model files and artifacts
    ├── notebooks/   Implementation and evaluation notebooks
    ├── results/     Experimental results and visualizations
    ├── src/         Project source code
    └── README.md

## Project Scope

TrustLoop evaluates whether generated responses are supported
by their retrieved context rather than independently verifying
the real-world factual accuracy of the source information.

The framework explores selective evaluation as an approach
to improving the reliability and computational efficiency
of RAG systems.
