# Amazon Product Reviews Analysis

NLP and Machine Learning project exploring customer sentiment, recurring topics, semantic review clusters, and rating–sentiment inconsistencies in Amazon product reviews.

## Workflow

### 1. Data Preparation & EDA
Explored review distributions, star ratings, product feedback, and text characteristics using Pandas, NumPy, Matplotlib, and Seaborn.

### 2. Text Preprocessing & Feature Extraction
Text cleaning using Regex, stopword removal, CountVectorizer for document-term representation, and TF-IDF for numerical feature extraction.

### 3. Sentiment Classification
Multiclass Logistic Regression using TF-IDF features to classify reviews into Positive, Neutral, and Negative categories. Evaluated using Accuracy, Precision, Recall, F1-score, and Confusion Matrix.

### 4. Topic Modeling — LDA
Applied Latent Dirichlet Allocation to discover recurring topics using document-term matrices. Examined document-topic and topic-word distributions to interpret discovered themes.

### 5. Semantic Clustering — Word2Vec + KMeans
Trained Word2Vec embeddings using Gensim, converted reviews into fixed-dimensional vectors using mean pooling, and applied KMeans to group semantically similar reviews. Extracted frequent words to interpret and label clusters.

### 6. Dimensionality Reduction
Used t-SNE to visualize review clusters in 2D and PCA to examine embedding variance and cumulative explained variance.

### 7. Rating–Sentiment Discrepancy Analysis
Used VADER to extract textual sentiment and compared it against numerical star ratings to identify mismatches in customer feedback.

## Visualizations

| Visualization | Description |
|---|---|
| Rating Distribution | Distribution of customer star ratings |
| Rating Distribution Boxplot | Rating distribution and spread |
| Sentiment Label Distribution | Distribution of sentiment categories |
| Top 20 Positive & Negative Words | Frequently occurring sentiment-related words |
| PCA Topic Visualization | PCA-based topic/embedding visualization |
| t-SNE Topic Visualization | 2D visualization of discovered clusters |
| Rating–Sentiment Mismatch | Discrepancies between ratings and textual sentiment |

## Technology Stack

**Language:** Python

**Data Analysis:** Pandas, NumPy

**Visualization:** Matplotlib, Seaborn

**NLP:** NLTK, Regex, CountVectorizer, TF-IDF, VADER

**Machine Learning:** Scikit-learn, Logistic Regression, LDA, KMeans

**Word Embeddings:** Gensim, Word2Vec

**Dimensionality Reduction:** PCA, t-SNE

**Environment:** Jupyter Notebook

## Project Structure

```text
Amazon Product Review/
│
├── data/
│   └── Reviews.csv
│
├── notebooks/
│   └── data_mining.ipynb
│
├── plots/
│   ├── PCA Topic Visualization.png
│   ├── Rating Distribution Boxplot.png
│   ├── Rating Distribution.png
│   ├── Sentiment Label Distribution.png
│   ├── Top 20 Words With Positive & Negative ...
│   ├── Top Product Rate-Sentiment Mismatch.png
│   └── TSNE Topic Visualization.png
│
├── .gitignore
└── requirements.txt
```

## Key Outcomes

- Sentiment classification using TF-IDF and Logistic Regression.
- Topic discovery using LDA and Word2Vec-based clustering.
- Semantic grouping and visualization of customer reviews.
- Identification of rating–sentiment inconsistencies.
