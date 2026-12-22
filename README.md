# Assignment 4: Context-Aware Customer Service Chatbot

> **Start here:** [Open the notebook](https://molab.marimo.io/github/ContextLab/llm-course/blob/main/book/content/assignments/customer_service.py)
>
> **Due:** February 15, 2027 at 11:59 PM EST

---

**Timeline: 1 Week**

## Overview

In this assignment, you will build a customer service chatbot that uses **retrieval-augmented generation (RAG)** to answer questions about a fictional company called TechCo. Your system will:

1. **Retrieve** relevant FAQ entries using semantic search (sentence embeddings + cosine similarity)
2. **Compare** semantic search against a TF-IDF keyword baseline
3. **Generate** helpful responses based on the retrieved context

This assignment directly applies concepts from **Lecture 17 (RAG)** and builds on your knowledge of embeddings from **Lectures 11-12**.

## Learning Objectives

- Apply sentence embeddings for semantic search
- Implement cosine similarity retrieval (the same approach from Lecture 17)
- Compare semantic search vs. keyword matching baselines
- Build a working RAG-style chatbot with template-based response generation
- Evaluate retrieval quality using Accuracy at k and MRR

## Dataset

We provide a **50-entry FAQ knowledge base** for TechCo covering: account access, billing, product features, shipping and returns, technical support, and general information.

We also provide **20 test queries** with ground-truth relevant FAQ IDs for evaluation.

The data is automatically downloaded in the notebook.

## Your Tasks

### Required (100 points)

| Component | Points | Description |
|-----------|--------|-------------|
| Semantic Search | 20 | Implement semantic_search() using sentence-transformers |
| TF-IDF Baseline | 10 | Implement tfidf_search() using scikit-learn |
| Response Generation | 15 | Implement generate_response() with confidence logic |
| Evaluation | 20 | Implement evaluate_retrieval() and create bar chart |
| Error Analysis | 10 | 8+ examples with explanations |
| Interactive Demo | 5 | Implement chat() function |
| Code Quality | 10 | Clean, well-commented code |
| Reflection Essay | 10 | 300-500 word reflection |

### Optional Bonus (+1 point each)

Bonus points are capped at +5 on every problem set, which is out of 100.

| Bonus | Points | Description |
|-------|--------|-------------|
| Multi-Turn Conversation | +1 | Implement ConversationManager for context tracking |
| LLM-Based Generation | +1 | Use FLAN-T5 for response generation |
| Hybrid Search | +1 | Combine TF-IDF and semantic scores |
| UMAP Visualization | +1 | Visualize the FAQ embedding space |

## Technical Requirements

- All libraries are installed in the notebook
- A CPU is enough (free molab works)
- No API keys required
- No external servers

## Submission

### How to Submit

1. **Open the starter notebook**: [open it in molab](https://molab.marimo.io/github/ContextLab/llm-course/blob/main/book/content/assignments/customer_service.py) and sign in with a Google or GitHub account. Press **Fork** to make your own copy, which molab saves for you.
2. **Do the work** in that notebook.
3. **Submit**: sign in with the button at the top of the notebook, then press **Submit** at the bottom. You can submit again until the deadline; your last submission counts.

If the Submit button doesn't work, download the notebook from the notebook menu (a `.py` file) and upload it to this assignment on Canvas before the deadline. [More about submitting](https://context-lab.com/llm-course/assignments/).

### Checklist

- All required functions implemented (no NotImplementedError)
- Evaluation metrics computed with bar chart
- Error analysis with 8+ examples
- Reflection written (300-500 words)
- All cells execute without errors

**Deadline:** February 15, 2027 at 11:59 PM EST

## Questions?

1. Check this README and notebook markdown cells
2. Review Lecture 17 slides
3. Post in the course Discord
4. Attend office hours
