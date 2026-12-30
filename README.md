# AI Customer Support – Intelligent Ticket Classification & Resolution Recommendation

An AI-powered customer support application that automatically classifies customer support tickets into predefined categories and recommends relevant solutions using Machine Learning and Natural Language Processing (NLP).

The application helps streamline customer support operations by reducing manual ticket categorization and assisting support teams in identifying relevant resolutions.

## 🚀 Project Overview

Customer support teams receive numerous tickets related to billing, cancellations, refunds, technical issues, and product-related queries. Manually categorizing these tickets and identifying appropriate solutions can be time-consuming.

This project addresses that challenge by implementing:

- **Automatic Ticket Classification:** Predicts the category of a customer support ticket.
- **Confidence Score:** Displays the model's prediction confidence.
- **Resolution Recommendation:** Identifies relevant solutions from a predefined knowledge base using semantic similarity.
- **Interactive Web Interface:** Provides a user-friendly interface built with Streamlit.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| TF-IDF Vectorization | Text feature extraction |
| Logistic Regression | Ticket classification |
| Cosine Similarity | Resolution recommendation |
| NLP | Text preprocessing and analysis |
| Streamlit | Interactive web application |
| Joblib | Saving and loading trained models |

## 🧠 Machine Learning Workflow

1. **Data Collection:** Used customer support ticket data for model development.
2. **Data Preprocessing:** Prepared and cleaned ticket descriptions for text analysis.
3. **Text Vectorization:** Applied TF-IDF (Term Frequency–Inverse Document Frequency) to convert text into numerical feature vectors.
4. **Model Training:** Trained a Logistic Regression classifier to categorize support tickets.
5. **Model Evaluation:** Evaluated the model using accuracy, precision, recall, F1-score, and cross-validation.
6. **Model Saving:** Saved the trained classifier and TF-IDF vectorizer using Joblib.
7. **Resolution Recommendation:** Implemented cosine similarity to identify relevant solutions from the knowledge base.

## 📊 Model Performance

The final ticket classification model achieved the following results on the held-out test dataset:

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 90.48% |
| Cross-Validation Accuracy | 89.52% |
| Cross-Validation Macro F1-Score | 87.12% |

**Note:** The test dataset contained 21 samples. These results represent the current experimental model performance and should be interpreted in the context of the relatively small evaluation dataset.

## ✨ Key Features

- Automated customer support ticket classification.
- Five ticket categories:
  - Billing
  - Cancellation
  - Technical
  - Product
  - Refund
- Prediction confidence score.
- Knowledge-base-based resolution recommendations.
- Cosine similarity score for recommendation relevance.
- Interactive ticket input.
- Example ticket buttons.
- Reset functionality.

## 📁 Project Structure

```text
AI_Customer_Support/
│
├── data/
│   ├── resolution_knowledge_base.csv
│   ├── ticket_type_model.pkl
│   └── ticket_type_tfidf.pkl
│
├── notebooks/
│   └── Model development and experimentation notebooks
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- VS Code or another Python IDE

### Step 1: Clone the Repository

```bash
git clone https://github.com/SharatRhobans/AI_Customer_Support.git
```

### Step 2: Navigate to the Project Directory

```bash
cd AI_Customer_Support
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows:

```bash
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your default browser.

## 🔍 How the Application Works

**Ticket Classification:**

The customer enters a support ticket description. The trained TF-IDF vectorizer transforms the text into numerical features, and the Logistic Regression model predicts the appropriate ticket category.

**Resolution Recommendation:**

The application compares the submitted ticket with the existing knowledge base using TF-IDF-based text similarity and cosine similarity. It then identifies and recommends the most relevant available solution.

## 🔮 Future Enhancements

- Expand the training dataset with more diverse customer support tickets.
- Improve model generalization using larger and more representative datasets.
- Experiment with advanced NLP models and embeddings.
- Integrate a real-time customer support ticket database.
- Add an administrator dashboard with ticket analytics.
- Deploy the application to a cloud platform.

## 👨‍💻 Author

**Sharat Rhoban S**

B.E. Electronics and Communication Engineering | 2026

**Areas of Interest:** Data Analytics, Machine Learning, Artificial Intelligence, and NLP.

## 📌 Project Status

Proof of Concept (POC) – Developed as a practical implementation of Machine Learning and NLP techniques for automating customer support ticket classification and resolution recommendations.

## 🌐 Live Demo

Try the application here:

[AI Customer Support – Live Application](https://aicustomersupport-cyhs7lz45tntmltuknwo22.streamlit.app/)

---

⭐ If you find this project interesting, feel free to explore the repository and its implementation.
