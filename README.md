# Automated Keyword Extraction from Research Papers & Documents Using NLP

[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

Academic NLP research project developed at **School of Computing, Amrita Vishwa Vidyapeetham, Amaravati** under the supervision of **Dr. Riyanka Manna**.

---

## 📌 Project Overview

This repository provides both an **interactive Streamlit web application** (`app.py`) and the **original research notebook** (`NLP_CODE.ipynb`) for extracting high-salience keywords and technical phrases from unstructured academic research papers, abstracts, PDFs, and Word documents.

---

## 🔬 Methods Implemented

1. **Statistical & Frequency Techniques**:
   - **TF-IDF**: Term salience weighted across sentence segments and full text (`scikit-learn`).
   - **RAKE**: Rapid Automatic Keyword Extraction scoring phrase degree-to-frequency ratio.
   - **YAKE!**: Unsupervised statistical feature-based keyword extraction.
2. **Graph-Based Ranking**:
   - **TextRank (Word Co-occurrence Network)**: Weighted `networkx` co-occurrence graph with **PageRank** centrality & interactive Plotly network visualization.
3. **Semantic Diversity Reranking**:
   - **MMR (Maximal Marginal Relevance)**: Cosine-similarity reranking with interactive diversity slider (`λ`) to balance relevance vs non-redundancy.
4. **Hybrid Ensemble**:
   - Configurable weighted fusion combining normalized scores across all 5 extractors.

---

## 🛠️ Run the Web App Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Supports pasted text, benchmark abstracts, and uploaded `.pdf`, `.docx`, or `.txt` files.

---

## 👥 Contributors

* **K. Sai Uma Shankar** (`AV.EN.U4CSE22119`)
* **P. Sashi Vardhan** (`AV.EN.U4CSE22132`)
* **R. Navaneeth** (`AV.EN.U4CSE22164`)
* **G. Ram Trilok** (`AV.EN.U4CSE22109`)
* **G. Sai Charan** (`AV.EN.U4CSE22157`)

**Project Supervisor**: **Dr. Riyanka Manna**, *Department of Computer Science and Engineering, Amrita Vishwa Vidyapeetham, Amaravati*.

---

## 📄 Deliverables in this Repository

- [`app.py`](app.py) & [`extractors.py`](extractors.py): Interactive Streamlit web app and modular extraction pipeline.
- [`NLP_CODE.ipynb`](NLP_CODE.ipynb): Research notebook with preprocessing, model implementations, and comparative evaluations.

## 📄 License
MIT License.
