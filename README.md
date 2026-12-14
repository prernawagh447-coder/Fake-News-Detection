# 📰 Fake News Detection System

A complete end-to-end Machine Learning and Natural Language Processing (NLP) system designed to detect and classify news articles as **REAL** or **FAKE**. Built with Python, NLTK, Scikit-Learn (TF-IDF Vectorizer + Logistic Regression), and an interactive Streamlit web dashboard.

---

## 🚀 Features

- **Text Preprocessing with NLTK:**
  - Lowercasing, removal of URLs, HTML tags, and non-alphabetic characters.
  - English stopword removal (`nltk.corpus.stopwords`).
  - Word stemming via `PorterStemmer`.
- **TF-IDF Feature Extraction:**
  - Converts text into numerical vectors using `TfidfVectorizer` (sublinear term frequency scaling, unigram + bigram support).
- **Logistic Regression Classifier:**
  - High-performance, interpretable binary classification (`REAL` vs `FAKE`).
  - Outputs prediction confidence scores and class probability breakdown.
- **Model Persistence with Joblib:**
  - Saves trained model (`model.joblib`) and fitted vectorizer (`vectorizer.joblib`) for zero-delay inference.
- **Modern Streamlit Web UI:**
  - Enter news title and body or test instantly with pre-loaded real/fake samples.
  - Interactive prediction cards with color-coded feedback.
  - In-depth linguistic breakdown (inspect cleaned tokens & matched TF-IDF vocabulary).

---

## 📁 Project Structure

```
Fake_News_Detection/
│
├── train.py               # Model training & evaluation script
├── app.py                 # Streamlit web application
├── news.csv               # Dataset with 'title', 'text', 'label'
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
│
├── model.joblib           # Trained Logistic Regression model (generated after training)
└── vectorizer.joblib      # Fitted TF-IDF Vectorizer (generated after training)
```

---

## 📊 Dataset Format

The dataset must be a CSV file (`news.csv`) containing the following three columns:

| Column | Description | Example |
| :--- | :--- | :--- |
| `title` | Headline of the news article | `"NASA Rover Discovers Ancient Riverbed on Mars"` |
| `text` | Full body content of the article | `"NASA's Perseverance rover has collected geological evidence..."` |
| `label` | Ground truth label (`REAL` or `FAKE`) | `REAL` or `FAKE` |

> *Note: The system automatically normalizes variations like `1`/`0`, `real`/`fake`, or `True`/`False`.*

---

## ⚙️ Installation & Setup

### 1. Clone or Open the Project Directory
```bash
cd Fake_News_Detection
```

### 2. (Optional) Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🏋️ Training the Model

Run `train.py` to preprocess the dataset, train the Logistic Regression model, evaluate accuracy, and save the artifacts:

```bash
python train.py
```

### Optional Command-Line Arguments:
```bash
python train.py --data news.csv --model_out model.joblib --vectorizer_out vectorizer.joblib --test_size 0.2
```

### What `train.py` does:
1. Downloads NLTK resources (`stopwords`, `punkt`, `wordnet`) automatically.
2. Combines `title` and `text` into a single text representation.
3. Cleans, stems, and filters stopwords.
4. Splits the data into stratified Train/Test splits (default: 80% train, 20% test).
5. Fits a `TfidfVectorizer` (N-gram range `(1, 2)`).
6. Trains a `LogisticRegression` model.
7. Prints Training & Testing Accuracy, Classification Report, and Confusion Matrix.
8. Saves `model.joblib` and `vectorizer.joblib`.

---

## 🌐 Running the Streamlit Web Application

Once the model is trained, launch the interactive web application:

```bash
streamlit run app.py
```

The web application will open in your default browser at:
`http://localhost:8501`

### Using the Web UI:
1. Click **"Load Real News Sample"** or **"Load Fake News Sample"** for a quick demonstration, or paste your own article title and text.
2. Click **"Predict Authenticity"**.
3. View the prediction banner (`REAL NEWS` in green or `FAKE NEWS` in red) along with the confidence percentage.
4. Expand the **Inspect NLTK Preprocessed Text & Extracted Features** section to view how the text was processed.

---

## 🧪 Model Pipeline Overview

```mermaid
graph LR
    A["Raw News Article (Title + Text)"] --> B["NLTK Preprocessing<br/>(Lowercase, Regex, Stopwords, Stemming)"]
    B --> C["TF-IDF Vectorizer<br/>(Term Frequency - Inverse Document Frequency)"]
    C --> D["Logistic Regression Classifier"]
    D --> E["Prediction: REAL or FAKE<br/>+ Probability Scores"]
```

---

## 🛠️ Requirements

- Python 3.9+
- `pandas`
- `numpy`
- `scikit-learn`
- `nltk`
- `joblib`
- `streamlit`
