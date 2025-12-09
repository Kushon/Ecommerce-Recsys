# E-Commerce Recommendation System
A recommendation system for an online store with five approaches: Baseline, Content-Based, Collaborative Filtering, Hybrid, and LLM-based (Ollama).

Demonstrates a comparison of methods in terms of speed and quality on synthetic data (500 users, 100 products, 5000 interactions). 

## Installation
Clone the repo:
```bash
$ git clone https://github.com/Kushon/SE-Agent.git
```

## Prerequisites
- [uv](https://docs.astral.sh/uv/)
- [ollama](https://ollama.com/)

Install [ministral-3:8b](https://ollama.com/library/ministral-3):
```bash
$ ollama pull ministral-3:8b
```

## Usage
```bash
$ uv run main.py
```