# AI-Powered CV–Job Matching System

## 📌 Overview
This project presents an end-to-end Natural Language Processing (NLP) system designed to evaluate the similarity between a candidate’s CV and a job description. The system generates a match score and highlights key overlapping skills to support transparent and interpretable decision-making.

The goal of this project is to simulate a real-world recruitment support tool that balances semantic understanding with explainability, which is critical in high-stakes domains such as hiring.

---

## 🎯 Objectives
- Build an NLP pipeline to compare CVs and job descriptions
- Implement both keyword-based and semantic similarity methods
- Provide interpretable outputs for users
- Expose the model through a FastAPI-based API
- Address ethical considerations and bias in AI-driven hiring

---

## 🧠 Approach

### 1. Text Preprocessing
Basic preprocessing steps were applied:
- Lowercasing
- Removal of punctuation and numbers
- Whitespace normalization

The preprocessing was intentionally kept minimal to preserve important technical terms such as Python, SQL, and TensorFlow.

---

### 2. Feature Extraction

#### 🔹 TF-IDF (Baseline)
- Captures keyword importance and overlap
- Highly interpretable
- Used for extracting matching keywords

#### 🔹 Sentence Embeddings (Semantic Model)
- Model: all-MiniLM-L6-v2
- Captures contextual and semantic meaning
- Handles variations in wording (e.g., "ML" vs "Machine Learning")

---

### 3. Similarity Computation
- Cosine similarity is used to measure similarity between vectors
- Produces a score between 0 and 1

---

### 4. Hybrid Scoring Strategy
To balance performance and interpretability:

Final Score =  
0.7 × Semantic Similarity + 0.3 × TF-IDF Similarity

- Semantic score improves understanding of meaning  
- TF-IDF score ensures transparency  

---

### 5. Explainability
The system extracts:
- Top overlapping keywords between CV and job description

This allows users to understand why a particular score was assigned.

---

## ⚙️ API Implementation

The system is deployed using FastAPI, providing a simple interface for interaction.

### Endpoint
POST /match

### Input (JSON)
{
  "cv_text": "Your CV content here",
  "job_description": "Job description here"
}

### Output (JSON)
{
  "final_match_score": 82.5,
  "semantic_score": 85.3,
  "tfidf_score": 76.2,
  "top_matching_keywords": ["python", "machine learning", "data"]
}

---

## 🚀 Setup & Installation

### 1. Clone the repository
git clone ....
cd cv-job-matcher

### 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

### 3. Install dependencies
pip install -r requirements.txt

---

## ▶️ Running the Application

Start the FastAPI server:

uvicorn app:app --reload

Open in browser:
http://127.0.0.1:8000/docs

Use the interactive Swagger UI to test the API.

---

## 📊 Example Use Case
- Upload a CV and job description
- Receive a match score
- Identify missing or relevant skills

This can assist:
- Recruiters in initial screening
- Candidates in tailoring their CVs

---

## ⚖️ Ethical Considerations

AI systems in hiring must be used responsibly. This project highlights:

- Bias Risk: Models may reflect biases present in job descriptions or historical hiring data  
- Transparency: Providing keyword explanations improves trust  
- Decision Support: The system is designed to assist, not replace, human judgment  

---

## ⚠️ Limitations

- No large-scale labelled dataset for evaluation  
- TF-IDF lacks semantic understanding  
- Embeddings reduce interpretability  
- Performance may vary across industries and CV formats  

---

## 🔮 Future Improvements

- Fine-tuning embedding models on recruitment datasets  
- Adding named entity recognition (skills extraction)  
- Building a frontend interface for user interaction  
- Incorporating feedback-based learning  

---

## 🧾 Tech Stack

- Python  
- scikit-learn  
- sentence-transformers  
- FastAPI  
- NumPy  

---

## 👤 Author
Shakil Ahmed

MSc Artificial Intelligence student with a focus on applied machine learning and real-world AI systems.

---

## ⭐ Key Takeaway
This project demonstrates how to build a practical, explainable AI system that balances performance with transparency—an essential requirement for real-world deployment.
