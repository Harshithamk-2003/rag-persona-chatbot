# RAG Persona Chatbot

## Overview

This project builds a simple Retrieval-Augmented Generation (RAG) system over conversation data with:

* Topic-based checkpoints (chronological)
* 100-message checkpoints
* Persona extraction (habits, personality, facts, communication style)
* A Streamlit chatbot to query the system

---

## How Topic Detection Works

* Each message is converted to an embedding using SentenceTransformers (`all-MiniLM-L6-v2`)
* Cosine similarity is computed between consecutive messages
* If similarity < **0.5**, a **topic break** is created
* Messages are grouped into topic segments

---

## Checkpoints

1. **Topic Checkpoints**

   * Segments based on detected topic changes
   * Each segment has a simple summary (first 1–2 messages)

2. **100-Message Checkpoints**

   * Fixed-size chunks every 100 messages
   * Independent of topics

---

## Retrieval (RAG)

* For a user query, the system:

  * Uses keyword matching over topic summaries (lightweight retrieval)
  * Combines relevant summaries as context
* If the query is about persona, answers are generated directly from persona JSON

---

## Persona Extraction

Rule-based extraction from messages:

* **Habits**: keywords like “sleep”, “eat”, “moving”
* **Personality**: “excited”, “thanks”, “lol”
* **Facts**: mentions like “Portland”, “student”
* **Communication Style**: short messages, questions, emojis

Output is structured as JSON.

---

## Chatbot

* Built using Streamlit
* Supports queries like:

  * “What are their habits?”
  * “What kind of person is this?”
  * “How do they talk?”
  * “Give summary”

---

## Run Locally

```bash
pip install -r requirements.txt
python main.py
python -m streamlit run app.py
```

---

## Project Structure

```
rag-project/
├── app.py
├── main.py
├── requirements.txt
└── data/
    └── conversations.csv
```

---

## Demo

Add Loom video link here

---

## Notes

* No heavy external APIs used
* Focus on logic: chronological processing, topic segmentation, and structured persona extraction
