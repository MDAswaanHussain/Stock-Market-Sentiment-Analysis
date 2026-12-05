# Stock Market Sentiment Analysis Using NLP and Deep Learning

## Project Overview

I developed this project to understand how Natural Language Processing (NLP) and Deep Learning can be applied to financial market analytics.

The stock market generates a large amount of textual information through financial news, social media discussions, market updates and investor opinions. Analysing this information manually can be difficult because of the volume of data generated every day.

Through this project, I wanted to explore how a deep learning model could process unstructured financial text and classify the underlying market sentiment as positive or negative.

I implemented a Long Short-Term Memory (LSTM) neural network using TensorFlow and Keras to learn patterns from previously labelled financial text and predict the sentiment of unseen records.

This project covers the complete deep learning workflow, starting from data understanding and exploratory data analysis to text preprocessing, tokenization, word embeddings, model development and performance evaluation.

---

## Business Problem

Financial markets are influenced by several factors, including company performance, economic developments, government policies, financial news and investor sentiment.

Financial analysts and investment professionals frequently monitor news articles and social media discussions to understand how investors perceive different companies and market conditions.

However, manually processing thousands of financial news updates and social media posts can be time-consuming.

The objective of this project is to develop a sentiment classification model that automatically analyses financial text and identifies whether the underlying sentiment is positive or negative.

Such a system could potentially support financial analysts by organizing large volumes of unstructured information and providing additional insights into market sentiment.

The current implementation focuses on sentiment classification rather than predicting exact stock prices or future stock market returns.

---

## Project Objectives

- Understand the role of Natural Language Processing in financial analytics.
- Analyse financial news and stock market-related social media data.
- Perform exploratory data analysis to understand the dataset.
- Clean and preprocess unstructured financial text.
- Convert textual information into numerical sequences using tokenization.
- Implement word embeddings to represent textual information.
- Develop an LSTM-based deep learning model.
- Classify financial text into positive and negative sentiment categories.
- Evaluate model performance using multiple classification metrics.
- Understand the potential business applications and limitations of financial sentiment analysis.

---

## Technologies and Libraries Used

| Technology / Library | Purpose |
|---|---|
| Python | Primary programming language |
| Jupyter Notebook | Interactive development and experimentation |
| Pandas | Data loading, manipulation and preprocessing |
| NumPy | Numerical computing and array operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization and confusion matrix |
| NLTK | Stopword removal and NLP resources |
| Gensim | Text tokenization and preprocessing |
| WordCloud | Visualization of frequently occurring words |
| Scikit-learn | Train-test splitting and model evaluation |
| TensorFlow | Deep learning framework |
| Keras | Neural network architecture and model training |
| JupyterThemes | Notebook visualization styling |

---

## Dataset Description

The project uses a CSV dataset containing 5,791 financial news and stock market-related text records.

The dataset contains financial statements, market updates and social media discussions associated with different sentiment labels.

### Dataset Attributes

| Column | Data Type | Description |
|---|---|---|
| Text | String | Financial news or stock market-related textual information |
| Sentiment | Integer | Numerical label representing positive or negative sentiment |

I considered the `Text` column as the input feature and the `Sentiment` column as the target variable.

### Dataset Summary

| Attribute | Value |
|---|---:|
| Total Records | 5,791 |
| Total Columns | 2 |
| Input Features | 1 |
| Target Variables | 1 |
| Missing Values | 0 |
| Sentiment Categories | 2 |

### Sentiment Distribution

| Sentiment | Numerical Label | Number of Records | Percentage |
|---|---:|---:|---:|
| Positive | 1 | 3,685 | 63.63% |
| Negative | 0 | 2,106 | 36.37% |
| Total | - | 5,791 | 100% |

The dataset contains a higher proportion of positive sentiment records compared to negative sentiment records.

This class imbalance is important when evaluating model performance because accuracy alone may not provide a complete understanding of the model's classification capabilities.

---

## Project Workflow

```mermaid
flowchart TD
    A[Financial News and Social Media Dataset]
    A --> B[Data Loading and Understanding]
    B --> C[Exploratory Data Analysis]
    C --> D[Text Cleaning]
    D --> E[Stopword Removal]
    E --> F[Text Preprocessing]
    F --> G[Train-Test Split]
    G --> H[Tokenization]
    H --> I[Sequence Padding]
    I --> J[Word Embedding Layer]
    J --> K[LSTM Neural Network]
    K --> L[Dense Layer]
    L --> M[Dropout Layer]
    M --> N[Softmax Output Layer]
    N --> O[Sentiment Prediction]
    O --> P[Model Evaluation]
    P --> Q[Financial Sentiment Classification]
```

---

## Implementation and Methodology

### 1. Data Loading and Understanding

I started by loading the financial sentiment dataset using Pandas.

```python
import pandas as pd

stock_df = pd.read_csv("data/stock_sentiment.csv")
```

Before proceeding with model development, I explored the dataset to understand its structure, characteristics and quality.

The initial data analysis included:

- Checking the total number of records.
- Understanding the available columns.
- Inspecting data types.
- Checking for missing values.
- Identifying unique sentiment labels.
- Understanding the distribution of sentiment categories.
- Examining sample financial text records.

The dataset contained 5,791 records with no missing values in either column.

Since the sentiment labels were already represented numerically, additional label encoding was not required at this stage.

---

### 2. Exploratory Data Analysis (EDA)

Before building the deep learning model, I performed exploratory data analysis to understand the characteristics of the dataset.

I used Matplotlib and Seaborn to visualize the distribution of sentiment categories.

The sentiment distribution revealed that positive sentiment records were more frequent than negative sentiment records.

Understanding this distribution helped me recognize the importance of evaluating the model using precision, recall and F1-score in addition to accuracy.

#### Word Frequency Analysis

I also generated a word cloud for positive sentiment records to understand which words appeared frequently in that category.

Word clouds provide a simple visual representation of frequently occurring words within textual data.

This helped me explore the vocabulary used in financial discussions.

However, frequent occurrence does not necessarily mean that a word is an important predictor of sentiment. Further analysis would be required to establish its contribution to model predictions.

---

### 3. Text Cleaning

Financial news and social media discussions often contain punctuation marks, symbols, URLs and other textual elements that can introduce noise into the dataset.

I applied text cleaning techniques before converting the text into numerical representations.

#### Removing Punctuation

I created a function to remove standard punctuation characters from each text record.

```python
import string

def remove_func(message):
    cleaned_text = [
        char for char in message
        if char not in string.punctuation
    ]

    return "".join(cleaned_text)
```

This function was applied to the dataset to create a new column containing text without punctuation.

The purpose of this step was to simplify the textual content before further preprocessing.

However, financial text can contain meaningful punctuation and symbols, such as percentage signs, decimal points and stock ticker identifiers. Removing these elements may also result in the loss of useful financial information.

---

### 4. Stopword Removal and Text Preprocessing

Stopwords are frequently occurring words that may not contribute significantly to certain text classification tasks.

I used the Natural Language Toolkit (NLTK) to obtain a collection of English stopwords.

```python
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")

stop_words = stopwords.words("english")
```

After examining the dataset, I extended the stopword collection to include additional frequently occurring terms.

These included:

```python
stop_words.extend([
    "from",
    "subject",
    "https",
    "re",
    "edu",
    "use",
    "will",
    "aap",
    "co",
    "day",
    "user",
    "stock",
    "today",
    "week",
    "year"
])
```

I then used Gensim's `simple_preprocess()` function to perform tokenization and lowercase normalization.

```python
import gensim

def preprocess(text):
    result = []

    for token in gensim.utils.simple_preprocess(text):
        if len(token) >= 3 and token not in stop_words:
            result.append(token)

    return result
```

The preprocessing workflow involved:

- Removing standard punctuation characters.
- Converting words into lowercase.
- Tokenizing financial text.
- Removing common English stopwords.
- Removing selected frequently occurring words.
- Filtering tokens containing fewer than three characters.
- Preparing cleaned text for subsequent processing.

#### Example of Text Preprocessing

**Original Text:**

The company's strong earnings growth has increased investor confidence!

**Processed Text:**

company strong earnings growth increased investor confidence

This preprocessing step reduced some of the unnecessary information in the textual data.

One limitation of the approach is that removing stopwords can also remove important negation and directional words such as `not`, `up` and `down`. These words can significantly affect the meaning of financial statements.

Preserving financially relevant words would be an important improvement to the preprocessing pipeline.

---

### 5. Vocabulary Creation

After preprocessing the financial text, I identified the unique words present in the dataset.

The vocabulary represents the collection of unique tokens available for numerical representation and subsequent model training.

The reference implementation identified approximately 9,268 unique words.

This vocabulary size was used to configure the tokenizer and the embedding layer of the neural network.

Understanding vocabulary size is important because it directly influences the dimensionality and computational requirements of the embedding layer.

A more robust implementation would calculate the vocabulary size using only the training dataset.

---

### 6. Training and Testing Data

I divided the dataset into training and testing sets using an 80:20 ratio.

```python
from sklearn.model_selection import train_test_split

X = stock_df["Text_Pre-processed"]
y = stock_df["Sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2
)
```

### Dataset Distribution

| Dataset | Percentage | Number of Records |
|---|---:|---:|
| Training Dataset | 80% | 4,632 |
| Testing Dataset | 20% | 1,159 |
| Total | 100% | 5,791 |

The training dataset is used to learn patterns from previously labelled financial text.

The testing dataset is kept separate to evaluate the trained model on unseen records.

During model training, an additional 20% of the training dataset was reserved for validation.

The validation dataset helped monitor model performance during the training process.

The reference train-test split does not specify a fixed random seed or stratification. Adding these parameters would improve reproducibility and help maintain class representation.

---

### 7. Tokenization

Deep learning models cannot directly process raw textual information.

Therefore, I used the Keras Tokenizer to convert the preprocessed words into numerical sequences.

```python
from tensorflow.keras.preprocessing.text import Tokenizer

tokenizer = Tokenizer(num_words=total_words)

tokenizer.fit_on_texts(X_train)

train_sequences = tokenizer.texts_to_sequences(X_train)

test_sequences = tokenizer.texts_to_sequences(X_test)
```

The tokenizer assigns a numerical index to words in its vocabulary.

#### Example of Tokenization

| Word | Token ID |
|---|---:|
| Market | 1 |
| Growth | 2 |
| Profit | 3 |
| Earnings | 4 |
| Investors | 5 |

The sentence:

```text
market earnings growth
```

Could be represented as:

```text
[1, 4, 2]
```

The token IDs above are illustrative examples.

The tokenizer was fitted using the training dataset before transforming both training and testing records.

This is important because it prevents the tokenizer from directly learning word-frequency patterns from the test records.

An improvement would be to include an out-of-vocabulary token to handle previously unseen words more effectively.

---

### 8. Sequence Padding

Financial text records have different lengths depending on the amount of information they contain.

To make the input sequences consistent, I used sequence padding.

```python
from tensorflow.keras.preprocessing.sequence import pad_sequences

padded_train = pad_sequences(
    train_sequences,
    maxlen=15,
    padding="post",
    truncating="post"
)

padded_test = pad_sequences(
    test_sequences,
    maxlen=15,
    padding="post",
    truncating="post"
)
```

All input sequences were converted into a fixed length of 15 tokens.

Shorter sequences were padded with zeros at the end, while longer sequences were truncated.

#### Example

For illustration, consider a maximum sequence length of six.

**Original Sequences:**

```text
[12, 45, 87]

[21, 56, 78, 32, 19]
```

**After Padding:**

```text
[12, 45, 87, 0, 0, 0]

[21, 56, 78, 32, 19, 0]
```

Sequence padding allows the neural network to process inputs with a consistent shape.

However, restricting the sequence length to 15 tokens can result in the loss of important contextual information from longer financial news statements.

---

### 9. Target Variable Transformation

The target variable contains two sentiment categories represented by numerical labels.

I converted these labels into categorical representations using Keras.

```python
from tensorflow.keras.utils import to_categorical

y_train_cat = to_categorical(y_train, 2)

y_test_cat = to_categorical(y_test, 2)
```

### One-Hot Encoding

| Sentiment | Original Label | Encoded Representation |
|---|---:|---|
| Negative | 0 | [1, 0] |
| Positive | 1 | [0, 1] |

This representation is compatible with the two-neuron output layer of the neural network.

---

## Deep Learning Model Development

For this project, I implemented a sequential deep learning model based on Long Short-Term Memory (LSTM).

The main reason for selecting LSTM was its ability to process sequential data and learn relationships between words appearing within a sentence.

Unlike traditional Bag-of-Words approaches, an LSTM model can consider the order in which words appear in the input sequence.

This is particularly useful for sentiment analysis because the meaning of a sentence often depends on the relationship between its words.

---

## Understanding Long Short-Term Memory (LSTM)

Long Short-Term Memory is a type of Recurrent Neural Network designed to learn dependencies within sequential data.

Traditional recurrent neural networks may struggle to retain information across longer sequences because of problems such as vanishing gradients.

LSTM networks address some of these challenges through a memory cell and gating mechanisms.

### Components of an LSTM

| Component | Purpose |
|---|---|
| Forget Gate | Determines which previous information should be discarded |
| Input Gate | Controls which new information should be stored |
| Cell State | Maintains information across sequence steps |
| Output Gate | Determines which information should be passed to the output |

For financial sentiment analysis, understanding word relationships is important because statements containing similar words can express different meanings.

For example:

```text
The company reported strong earnings.
```

Compared with:

```text
The company failed to report strong earnings.
```

Although both statements contain similar financial terms, their underlying meanings differ.

LSTM provides a mechanism for learning sequential patterns that may help distinguish such statements, provided the relevant words are preserved during preprocessing.

---

## Model Architecture

```mermaid
flowchart TD
    A[Input Financial Text]
    B[Tokenized Sequence - 15 Tokens]
    C[Embedding Layer - 512 Dimensions]
    D[LSTM Layer - 256 Units]
    E[Dense Layer - 128 Units - ReLU]
    F[Dropout Layer - 30 Percent]
    G[Output Layer - 2 Units - Softmax]
    H[Negative Sentiment - Class 0]
    I[Positive Sentiment - Class 1]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    G --> I
```

### Neural Network Configuration

| Layer | Configuration | Purpose |
|---|---|---|
| Input | 15 Tokens | Fixed-length numerical sequence |
| Embedding | 512 Dimensions | Learn numerical representations of words |
| LSTM | 256 Units | Learn sequential relationships |
| Dense | 128 Neurons | Learn higher-level classification features |
| Activation | ReLU | Introduce non-linearity |
| Dropout | 0.3 | Reduce overfitting |
| Output | 2 Neurons | Represent two sentiment categories |
| Output Activation | Softmax | Generate sentiment class probabilities |

The architecture uses a standard unidirectional LSTM rather than a bidirectional LSTM.

---

### 1. Embedding Layer

The embedding layer converts integer-based word representations into dense numerical vectors.

```python
Embedding(total_words, output_dim=512)
```

Instead of treating words as independent numerical identifiers, the embedding layer learns a continuous vector representation during model training.

Each word is represented using a 512-dimensional vector.

These representations are learned from the dataset rather than using externally pretrained embeddings.

The embedding layer helps the neural network learn useful relationships between textual features.

---

### 2. LSTM Layer

```python
LSTM(256)
```

The LSTM layer contains 256 hidden units.

Its main responsibility is to process the embedded word sequences and capture sequential relationships between words.

The output of this layer provides a numerical representation of the input sequence that can be used for sentiment classification.

---

### 3. Dense Layer

```python
Dense(128, activation="relu")
```

The dense layer contains 128 neurons with the ReLU activation function.

This layer processes the information generated by the LSTM and learns combinations of features relevant to sentiment classification.

The ReLU activation function introduces non-linearity into the model, allowing it to learn more complex patterns.

---

### 4. Dropout Layer

```python
Dropout(0.3)
```

Dropout is a regularization technique used to reduce overfitting.

During training, a proportion of the layer's activations is randomly set to zero.

In this implementation, the dropout rate was set to 30%.

This encourages the neural network to learn more distributed representations instead of depending heavily on specific neurons.

---

### 5. Output Layer

```python
Dense(2, activation="softmax")
```

The output layer contains two neurons representing the two sentiment categories.

The Softmax activation function converts the output values into probabilities whose sum is equal to one.

#### Example Prediction

```text
Negative Sentiment: 0.18

Positive Sentiment: 0.82
```

In this illustrative example, the model would classify the input as positive sentiment because it has the highest predicted probability.

These probabilities represent the model's classification confidence, not the probability that a stock price will rise or fall.

---

## Model Implementation

The complete neural network architecture was implemented using TensorFlow and Keras.

```python
from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Dropout
)

model = Sequential()

model.add(
    Embedding(
        total_words,
        output_dim=512
    )
)

model.add(LSTM(256))

model.add(
    Dense(
        128,
        activation="relu"
    )
)

model.add(Dropout(0.3))

model.add(
    Dense(
        2,
        activation="softmax"
    )
)

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["acc"]
)

model.summary()
```

---

## Model Parameters

| Layer | Trainable Parameters |
|---|---:|
| Embedding Layer | 4,745,216 |
| LSTM Layer | 787,456 |
| Dense Layer | 32,896 |
| Dropout Layer | 0 |
| Output Layer | 258 |
| Total Parameters | 5,565,826 |

The reference architecture contains approximately 5.57 million trainable parameters.

A significant proportion of these parameters belongs to the embedding layer.

Considering the relatively small dataset, this model capacity may contribute to overfitting.

Experimenting with smaller embedding dimensions and fewer LSTM units could improve computational efficiency and generalization.

---

## Model Compilation

Before training, I configured the optimizer, loss function and evaluation metric.

### Compilation Configuration

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Loss Function | Binary Cross-Entropy |
| Evaluation Metric | Accuracy |
| Output Activation | Softmax |

### Adam Optimizer

Adam is an adaptive optimization algorithm that adjusts learning rates for individual model parameters during training.

I used Adam because it is commonly applied to neural network training and provides an effective starting point without extensive manual learning-rate tuning.

### Binary Cross-Entropy

Binary Cross-Entropy measures the difference between predicted probabilities and actual binary labels.

The reference implementation uses this loss function with two one-hot-encoded output classes.

Categorical Cross-Entropy would also be a conventional choice for the two-neuron Softmax architecture used in this project.

An alternative implementation could use a single sigmoid output neuron with binary cross-entropy.

---

## Model Training

The model was trained using the preprocessed and padded training sequences.

```python
model.fit(
    padded_train,
    y_train_cat,
    batch_size=32,
    validation_split=0.2,
    epochs=3
)
```

### Training Configuration

| Hyperparameter | Value |
|---|---:|
| Batch Size | 32 |
| Epochs | 3 |
| Validation Split | 20% |
| Embedding Dimensions | 512 |
| LSTM Units | 256 |
| Dense Units | 128 |
| Dropout Rate | 0.3 |

### Training Results

The following results were recorded in the reference notebook.

| Epoch | Training Accuracy | Validation Accuracy | Training Loss | Validation Loss |
|---|---:|---:|---:|---:|
| 1 | 67.61% | 75.19% | 0.6105 | 0.5028 |
| 2 | 87.31% | 77.13% | 0.3189 | 0.5640 |
| 3 | 94.47% | 76.38% | 0.1546 | 0.7131 |

The training accuracy improved significantly across the three epochs.

However, the validation accuracy reached its highest value during the second epoch and decreased slightly during the third epoch.

At the same time, validation loss continued to increase while training loss decreased.

This indicates that the model may have started overfitting the training dataset.

One possible improvement would be to use early stopping and restore the model weights associated with the best validation performance.

---

## Sentiment Prediction

After training the model, I generated predictions using the testing dataset.

```python
import numpy as np

predictions = model.predict(padded_test)

predicted_labels = np.argmax(
    predictions,
    axis=1
)

actual_labels = np.argmax(
    y_test_cat,
    axis=1
)
```

The model returns probabilities for the two sentiment categories.

I used the `argmax()` function to identify the category with the highest predicted probability.

The resulting numerical predictions were compared with the original test labels to evaluate the performance of the model.

---

## Model Evaluation

I evaluated the model using multiple classification metrics to understand its overall performance.

Accuracy alone may not provide sufficient information because the dataset contains an imbalance between positive and negative sentiment records.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Percentage of correctly classified records |
| Precision | Proportion of predicted positive records that are actually positive |
| Recall | Proportion of actual positive records correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| ROC-AUC | Measures discrimination between sentiment categories |
| Confusion Matrix | Distribution of correct and incorrect classifications |

### Reference Model Performance

The following metrics are from the reference notebook. They provide a baseline for comparison with my independently implemented version.

| Evaluation Metric | Result |
|---|---:|
| Final Training Accuracy | 94.47% |
| Best Validation Accuracy | 77.13% |
| Final Validation Accuracy | 76.38% |
| Testing Accuracy | 77.83% |
| Precision | 79.38% |
| Recall | 87.53% |
| F1-Score | 83.26% |
| Reported ROC-AUC | 74.42% |

The precision, recall and F1-score reported above correspond to the positive sentiment category.

Actual results may vary depending on the train-test split, random weight initialization, library versions and training configuration.

---

## Confusion Matrix

I used a confusion matrix to understand how the model classified positive and negative financial text.

```python
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(
    actual_labels,
    predicted_labels
)
```

The matrix was visualized using Seaborn.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.title("Sentiment Classification Confusion Matrix")

plt.show()
```

The confusion matrix provides information about:

- True positives: Positive sentiment correctly classified.
- True negatives: Negative sentiment correctly classified.
- False positives: Negative sentiment incorrectly classified as positive.
- False negatives: Positive sentiment incorrectly classified as negative.

Understanding these errors is particularly important in financial analytics because incorrect sentiment classifications could influence the interpretation of market-related information.

---

## Interpretation of Results

The reference model achieved a testing accuracy of approximately 77.83% and a positive-class F1-score of approximately 83.26%.

The recall score of 87.53% indicates that the model was able to identify a substantial proportion of positive sentiment records in the test dataset.

However, the difference between training and testing accuracy suggests that the model did not generalize as effectively as it learned the training data.

The increasing validation loss also indicates potential overfitting.

Another important observation is that the reference notebook calculates ROC-AUC using predicted class labels rather than predicted probabilities.

A more informative ROC-AUC evaluation would use the predicted probabilities of the positive sentiment category.

```python
from sklearn.metrics import roc_auc_score

positive_probabilities = predictions[:, 1]

auc_score = roc_auc_score(
    actual_labels,
    positive_probabilities
)
```

This improved evaluation method can provide a better understanding of model performance across different classification thresholds.

One of my main takeaways from this project is that achieving high training accuracy does not necessarily mean that a model will perform equally well on unseen data.

Model generalization, class distribution and appropriate evaluation metrics are equally important.

---

## Example Sentiment Classification Scenarios

The following examples illustrate the intended behaviour of a financial sentiment classification system.

These are illustrative scenarios rather than verified predictions from the trained model.

| Financial Statement | Expected Sentiment |
|---|---|
| Company reports strong quarterly earnings growth | Positive |
| Shares rise following an increase in annual revenue | Positive |
| Investors remain optimistic about future business expansion | Positive |
| Company reports a significant decline in quarterly profits | Negative |
| Market falls following weak economic indicators | Negative |
| Shares decline after disappointing financial results | Negative |

Financial sentiment can be more complex than these examples suggest.

For instance, a company may report a decline in profits while exceeding analyst expectations, leading to a positive market reaction.

Such situations require more contextual information than simple binary sentiment classification.

---

## Business Applications

This project helped me understand how Natural Language Processing and Deep Learning could potentially support financial analytics and business decision-making.

### 1. Financial News Monitoring

A sentiment classification system could help financial analysts organize and monitor large volumes of financial news.

Instead of manually reviewing every article, analysts could use sentiment labels as an additional mechanism for filtering information.

### 2. Investor Sentiment Analysis

Social media platforms contain discussions about companies, market trends and investor expectations.

Sentiment analysis could help summarize the general tone of these discussions.

### 3. Financial Risk Monitoring

Negative sentiment could be used as one of several indicators when monitoring potential business or financial risks.

Such indicators would need to be combined with verified financial information and appropriate risk assessment methods.

### 4. Business Intelligence Dashboards

Sentiment predictions could potentially be integrated into business intelligence tools such as Power BI.

A dashboard could visualize:

- Positive and negative sentiment distribution.
- Sentiment trends over time.
- Company-specific sentiment.
- Frequently discussed financial topics.
- Changes in sentiment following major business announcements.

These features would require additional data fields, including company identifiers and timestamps.

### 5. Investment Research Support

Sentiment information could provide an additional input for financial research when combined with fundamental analysis, technical indicators and economic data.

The sentiment model should not be treated as an independent investment recommendation system.

### 6. Corporate Reputation Monitoring

Similar NLP techniques could be adapted to analyse public opinions regarding companies, business announcements and corporate performance.

This could help organizations understand how external audiences perceive their activities.

These are potential applications of similar systems. They are not deployed or validated business capabilities of the current project.

---

## Business Value

From a business analytics perspective, the potential value of this project comes from converting unstructured textual information into structured data that can be analysed more efficiently.

| Business Challenge | Potential Solution |
|---|---|
| Large volumes of financial news | Automated sentiment categorization |
| Unstructured social media discussions | NLP-based text processing |
| Time-consuming manual analysis | Automated text classification |
| Difficulty summarizing investor opinions | Sentiment aggregation |
| Limited visibility into textual information | Integration with analytics dashboards |
| Monitoring changing public sentiment | Sentiment trend analysis |

The project demonstrates how machine learning can transform unstructured information into structured outputs that could support analytical workflows.

Actual improvements in productivity, costs or financial decision-making have not been measured in this implementation.

---

## Sentiment Analysis vs Stock Price Prediction

An important distinction I learned while working on this project is the difference between sentiment classification and stock price prediction.

| Parameter | Sentiment Analysis | Stock Price Prediction |
|---|---|---|
| Problem Type | Classification | Regression or directional classification |
| Input | Financial news and textual data | Historical prices and additional market features |
| Output | Positive or negative sentiment | Predicted price or future market movement |
| Primary Objective | Understand textual sentiment | Forecast future market behaviour |
| Current Implementation | Implemented | Not implemented |

Although financial sentiment may be related to market behaviour, positive news does not always result in an increase in stock prices.

Similarly, negative news does not necessarily result in a decline.

Stock prices are influenced by multiple factors, including expectations, valuation, liquidity, macroeconomic developments and information already reflected in market prices.

The current dataset does not contain historical stock prices, trading volumes or timestamps required to establish a reliable relationship between sentiment and future market returns.

Therefore, this project focuses on financial sentiment classification rather than direct stock price forecasting.

---

## Repository Structure

```text
Stock-Market-Sentiment-Analysis/
|
|-- data/
|   |
|   |-- stock_sentiment.csv
|
|-- 005_Stock_Sentiment_Analysis.ipynb
|
|-- README.md
|
|-- .gitignore
```

### Repository Contents

| File / Directory | Description |
|---|---|
| data/ | Contains the financial sentiment dataset |
| stock_sentiment.csv | Financial text and sentiment labels |
| 005_Stock_Sentiment_Analysis.ipynb | Complete NLP and deep learning implementation |
| README.md | Project documentation |
| .gitignore | Excludes unnecessary local files from version control |

The dataset should only be included in a public repository if its redistribution is permitted.

---

## Installation and Execution

### Prerequisites

Make sure the following software is installed on your system:

- Python 3
- pip
- Jupyter Notebook
- Git (optional)

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Stock-Market-Sentiment-Analysis.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Stock-Market-Sentiment-Analysis
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```cmd
.venv\Scripts\activate
```

Activate the virtual environment on Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 4: Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn nltk gensim wordcloud scikit-learn tensorflow notebook jupyterthemes
```

### Step 5: Download NLTK Resources

```bash
python -m nltk.downloader stopwords
```

### Step 6: Verify the Dataset Location

Ensure that the dataset is available at:

```text
data/stock_sentiment.csv
```

### Step 7: Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the following notebook:

```text
005_Stock_Sentiment_Analysis.ipynb
```

Execute all the notebook cells sequentially to perform:

1. Data loading.
2. Exploratory data analysis.
3. Text preprocessing.
4. Tokenization.
5. Sequence padding.
6. Deep learning model development.
7. Model training.
8. Sentiment prediction.
9. Performance evaluation.

### Compatibility Note

The reference notebook was developed using older versions of Python, TensorFlow, Keras and other supporting libraries.

Some APIs may require modifications when running the notebook with newer library versions.

For example, older Seaborn syntax:

```python
sns.countplot(stock_df["Sentiment"])
```

Can be replaced with:

```python
sns.countplot(
    x="Sentiment",
    data=stock_df
)
```

The Keras Tokenizer API used in the reference implementation is also a legacy text preprocessing approach. A modern alternative is the Keras `TextVectorization` layer.

The installation instructions are a suggested setup and have not been validated as a version-pinned environment.

---

## Challenges Faced and Limitations

While working on this project, I identified several challenges associated with financial text analysis and deep learning model development.

### 1. Limited Dataset Size

The dataset contains 5,791 records, which is relatively small for training a neural network containing approximately 5.57 million parameters.

A larger dataset could help the model learn more diverse financial language patterns.

### 2. Class Imbalance

The dataset contains more positive sentiment records than negative sentiment records.

This could influence the model's ability to classify minority-class records effectively.

### 3. Financial Language Complexity

Financial terminology can have different meanings depending on the context.

Words such as `short`, `long`, `loss`, `bearish` and `bullish` require domain-specific understanding.

### 4. Loss of Context During Preprocessing

Removing stopwords, punctuation and short tokens can discard meaningful financial information.

For example, removing negation words could change the intended meaning of a sentence.

### 5. Fixed Sequence Length

The input sequence length was restricted to 15 tokens.

Longer financial statements may lose important information during truncation.

### 6. Model Overfitting

The model achieved higher training accuracy than validation and testing accuracy.

This suggests that additional regularization, early stopping or architectural changes may be required.

### 7. Binary Sentiment Classification

The current implementation classifies text as either positive or negative.

It does not explicitly identify neutral, mixed or uncertain sentiment.

### 8. Lack of Temporal Information

The dataset does not include timestamps or corresponding historical stock prices.

Therefore, the project cannot establish whether sentiment predicts future stock market movements.

### 9. Lack of Company-Level Analysis

The current dataset does not contain a dedicated company identifier or stock ticker column.

Company-specific sentiment analysis would require additional structured information or entity extraction.

### 10. Model Reproducibility

The reference implementation does not specify fixed random seeds for data splitting and model training.

This means that performance metrics may vary between different executions.

### 11. Real-Time Data Integration

The current implementation uses a static CSV dataset.

It does not retrieve live financial news, social media updates or stock market data.

---

## Future Enhancements

I would like to extend this project by exploring the following improvements.

### NLP and Machine Learning Improvements

- Improve the text cleaning pipeline for financial terminology.
- Preserve negation words and meaningful financial symbols.
- Introduce an out-of-vocabulary token.
- Compare different tokenization techniques.
- Implement TF-IDF as a traditional feature extraction baseline.
- Compare LSTM performance with Logistic Regression and Support Vector Machines.
- Explore pretrained word embeddings such as Word2Vec and GloVe.
- Experiment with Bidirectional LSTM and GRU architectures.
- Explore transformer-based language models.
- Evaluate FinBERT for domain-specific financial sentiment analysis.

### Model Performance Improvements

- Use stratified train-test splitting.
- Set fixed random seeds for reproducibility.
- Experiment with different embedding dimensions.
- Optimize the number of LSTM and dense units.
- Implement early stopping and model checkpointing.
- Perform hyperparameter tuning.
- Explore class weighting for imbalanced sentiment labels.
- Evaluate precision and recall separately for each sentiment category.
- Calculate ROC-AUC using predicted probabilities.

### Financial Analytics Improvements

- Integrate company identifiers and stock ticker symbols.
- Introduce positive, negative and neutral sentiment categories.
- Collect timestamped financial news data.
- Analyse company-specific sentiment over time.
- Explore sentiment changes around earnings announcements.
- Combine sentiment information with historical stock prices.
- Investigate the relationship between sentiment and future stock returns.
- Use chronological data splitting and backtesting when evaluating stock movement predictions.

### Application Development

- Develop a Streamlit-based interactive user interface.
- Allow users to enter financial news and view sentiment classifications.
- Create a FastAPI service for model inference.
- Store structured sentiment results in PostgreSQL.
- Develop a Power BI dashboard for sentiment visualization.
- Integrate supported financial news APIs.
- Explore cloud-based model deployment.

These features represent future development opportunities and are not part of the current implementation.

---

## Key Learnings

Working on this project helped me gain practical experience in applying Natural Language Processing and Deep Learning to a financial analytics problem.

Some of the major concepts I learned through this project include:

### Data Analytics

- Understanding and analysing real-world textual datasets.
- Performing exploratory data analysis using Python.
- Identifying class imbalance.
- Visualizing word frequency and sentiment distribution.
- Interpreting data from a business perspective.

### Natural Language Processing

- Cleaning and preprocessing unstructured text.
- Performing tokenization and stopword removal.
- Understanding vocabulary creation.
- Converting text into numerical sequences.
- Applying sequence padding.
- Understanding word embeddings.

### Deep Learning

- Understanding Recurrent Neural Networks.
- Learning the working principles of LSTM.
- Building sequential neural network architectures.
- Configuring embedding, recurrent and dense layers.
- Applying dropout regularization.
- Understanding activation functions and loss functions.
- Training neural networks using TensorFlow and Keras.

### Model Evaluation

- Evaluating classification models using multiple metrics.
- Interpreting confusion matrices.
- Understanding precision, recall and F1-score.
- Identifying potential overfitting.
- Understanding the importance of validation data.
- Recognizing the difference between training performance and generalization.

### Business and Financial Analytics

- Understanding the potential role of sentiment analysis in financial markets.
- Converting unstructured financial information into structured analytical outputs.
- Identifying potential business applications of NLP.
- Understanding the limitations of automated financial analytics.
- Recognizing the difference between sentiment classification and stock price forecasting.

One of my biggest takeaways from this project is that developing a deep learning model is not limited to building a neural network architecture.

Understanding the data, selecting appropriate preprocessing techniques, evaluating model performance and interpreting results from a business perspective are equally important.

---

## Conclusion

This project provided me with practical experience in developing an end-to-end deep learning solution for financial sentiment classification.

By combining exploratory data analysis, Natural Language Processing, word embeddings and an LSTM neural network, I explored how unstructured financial text can be converted into structured sentiment predictions.

The project helped me understand the potential applications of artificial intelligence in financial analytics, business intelligence and automated text classification.

It also highlighted the importance of data quality, appropriate feature representation, model generalization and reliable evaluation techniques.

Moving forward, I would like to explore more advanced NLP architectures, including transformer-based financial language models, and investigate how sentiment information can be combined with structured financial data.

My long-term objective is to strengthen my understanding of how Data Analytics, Machine Learning and Artificial Intelligence can be used to solve practical business problems.



---

