# 🔍 Automated Keyword Extraction from Research Papers & Documents Using NLP

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-2563eb?style=for-the-badge&logo=streamlit&logoColor=white)](https://automated-keyword-extraction-nlp.streamlit.app/)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

Academic NLP research project developed at **School of Computing, Amrita Vishwa Vidyapeetham, Amaravati** under the supervision of **Dr. Riyanka Manna**.

> 🚀 **Live App:** [automated-keyword-extraction-nlp.streamlit.app](https://automated-keyword-extraction-nlp.streamlit.app/)  
> 📦 **GitHub Repo:** [github.com/umashankar1735/automated-keyword-extraction-nlp](https://github.com/umashankar1735/automated-keyword-extraction-nlp)

---

## 📌 Project Overview

This repository provides both an **interactive Streamlit web application** ([app.py](app.py)) and the **original comparative research notebook** ([NLP_CODE.ipynb](NLP_CODE.ipynb)) for extracting high-salience keywords and multi-word technical phrases from unstructured research papers, abstracts, PDFs, and Word documents.

---

## 🔬 Methods & Interactive Features

1. **Statistical & Frequency Techniques**:
   - **TF-IDF**: Sentence-level `TfidfVectorizer` salience scoring (`scikit-learn`).
   - **RAKE**: Rapid Automatic Keyword Extraction scoring phrase degree-to-frequency ratios.
   - **YAKE!**: Unsupervised statistical keyword extraction converted to normalized salience.
2. **Graph-Based Ranking**:
   - **TextRank (Word Co-occurrence Network)**: Weighted `networkx` co-occurrence graph with **PageRank** centrality and an interactive Plotly network visualization.
3. **Semantic Diversity Reranking (MMR)**:
   - **Maximal Marginal Relevance**: Character + word n-gram cosine similarity reranking with an interactive diversity slider (`λ`) to balance relevance vs. non-redundancy.
4. **Hybrid Ensemble & Interactive Dashboard**:
   - Weighted fusion across all 5 extractors with customizable sidebar weights, Top-K & N-gram controls.
   - **Inline Highlighted Document Preview**, **Salience Bar Chart**, **Co-occurrence Network Graph**, **Side-by-Side Method Comparison**, and **CSV Export** for `.pdf`, `.docx`, `.txt`, and pasted text.

---

## 📂 Project Structure

```text
automated-keyword-extraction-nlp/
├── .streamlit/
│   └── config.toml            # Theme accent color
├── app.py                     # Interactive Streamlit dashboard
├── extractors.py              # Modular TF-IDF, RAKE, YAKE!, TextRank, MMR & Hybrid engine
├── NLP_CODE.ipynb             # Original exploratory & comparative evaluation notebook
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🛠️ Run Locally

```bash
git clone https://github.com/umashankar1735/automated-keyword-extraction-nlp.git
cd automated-keyword-extraction-nlp
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## 👥 Contributors

* **K. Sai Uma Shankar** (`AV.EN.U4CSE22119`)
* **P. Sashi Vardhan** (`AV.EN.U4CSE22132`)
* **R. Navaneeth** (`AV.EN.U4CSE22164`)
* **G. Ram Trilok** (`AV.EN.U4CSE22109`)
* **G. Sai Charan** (`AV.EN.U4CSE22157`)

**Project Supervisor:** **Dr. Riyanka Manna**, *Department of Computer Science and Engineering, Amrita Vishwa Vidyapeetham, Amaravati*.

---

## 📄 License

Licensed under the [MIT License](LICENSE).
