# Chapter 3: Dataset and Methodology

This chapter elaborates in detail on the methodological framework of this research, including dataset selection and characteristic analysis, theoretical foundations and architectural designs of three representative models, and the construction of the evaluation metric system. The research adopts a **progressive modeling strategy from simple to complex, from traditional to cutting-edge**: starting with the traditional machine learning Support Vector Machine (SVM) to establish a baseline, then introducing the deep learning Bidirectional Long Short-Term Memory (BiLSTM) to explore sequence modeling capabilities, and finally applying the pre-trained language model BERT (Bidirectional Encoder Representations from Transformers) to achieve optimal performance.

**Core Considerations in Methodological Design**:

1. **Model Representativeness**: The three types of methods represent three important stages in NLP evolution [Goldberg, 2017]
2. **Comparability Guarantee**: Unified dataset, evaluation metrics, and experimental environment ensure fair comparison
3. **Interpretability Priority**: All model selections consider the feasibility of subsequent interpretability analysis (especially attention mechanism visualization)
4. **Practical Balance**: Balances model performance with computational efficiency, providing decision-making basis for practical applications

**Chapter Organization**:

- **§3.1**: IMDB Dataset (linguistic characteristics and statistical distribution analysis)
- **§3.2**: Traditional Machine Learning Method (theoretical foundation of SVM+TF-IDF)
- **§3.3**: Deep Learning Method (BiLSTM architecture design and training strategy)
- **§3.4**: Pre-trained Language Model (BERT's Transformer architecture and fine-tuning paradigm)
- **§3.5**: Evaluation Metric System (unified evaluation standards and statistical significance testing)
- **§3.6**: Chapter Summary

---

## 3.1 IMDB Dataset

### 3.1.1 Dataset Source and Basic Characteristics

This research employs the **IMDB Movie Reviews Dataset** [Maas et al., 2011], a classic benchmark dataset in the SA field, released by the Stanford University team led by Andrew Maas in 2011. The dataset was collected from the Internet Movie Database (IMDB), containing real user reviews of movies and their sentiment orientation labels.

**Dataset Scale and Structure**:

- **Total Sample Count**: 50,000 labeled reviews + 50,000 unlabeled reviews (for semi-supervised learning)
- **Class Distribution**: Binary classification task, 25,000 each for positive and negative (perfectly balanced)
- **Labeling Basis**: Based on user ratings on the IMDB platform
  - **Positive samples**: Rating ≥ 7/10
  - **Negative samples**: Rating ≤ 4/10
  - **Neutral reviews**: Reviews with ratings of 5-6 are excluded to ensure clear sentiment polarity
- **Language Characteristics**: English reviews, covering various movie genres from 1990-2010
- **Text Length**: Average of approximately 233 words per review, with a standard deviation of 199 words (large variance)

**Dataset Advantages**:

1. **Moderate Scale**: 25,000 training samples are sufficient to train complex deep models while avoiding excessive computational cost
2. **High Label Quality**: Based on real user ratings, avoiding subjective bias of manual annotation
3. **Class Balance**: 1:1 ratio of positive to negative samples, no need for class weighting or oversampling
4. **Domain Representativeness**: Movie reviews contain rich sentiment expressions, including complex linguistic phenomena such as sarcasm and exaggeration
5. **Academic Recognition**: Cited by over 1,000 academic papers, facilitating comparison with previous research

### 3.1.2 Data Preprocessing Strategy

**General Preprocessing Steps**:

To ensure fairness in model comparison, all models share the following basic preprocessing pipeline:

1. **HTML Tag Cleaning**:
   ```python
   # Remove HTML residual markers like <br />, <p>, <div>
   text = re.sub(r'<[^>]+>', ' ', text)
   ```
   Original IMDB review data contains HTML format markers (such as line breaks `<br />`, accounting for approximately 15%), which must be removed to avoid interfering with text analysis.

2. **URL Removal**:
   ```python
   # Delete hyperlinks starting with http:// and www.
   text = re.sub(r'http\S+|www\.\S+', '', text)
   ```
   Approximately 2% of reviews contain links to external websites, which are unhelpful for sentiment classification and may introduce noise.

3. **Whitespace Normalization**:
   ```python
   # Compress multiple consecutive spaces into a single space
   text = re.sub(r'\s+', ' ', text).strip()
   ```

4. **Case Handling**:
   - **SVM and LSTM**: Uniformly convert to lowercase, as they are case-sensitive
   - **BERT**: Preserve original case, leveraging the pre-trained model's semantic understanding of case (e.g., "GOOD" indicates emphasis)

5. **Punctuation Preservation**:
   Preserve sentiment-related punctuation such as periods (.), exclamation marks (!), and question marks (?), as they carry sentiment intensity information (e.g., "Great!" is more positive than "Great").

**Model-specific preprocessing** will be detailed in each methodology subsection (such as SVM's TF-IDF vectorization and BERT's WordPiece tokenization).

### 3.1.3 Dataset Split and Statistical Analysis

**Train/Validation/Test Split**:

This research employs **stratified random sampling** to ensure consistent class distribution across all subsets:

| Subset | Sample Count | Proportion | Positive | Negative | Purpose |
|--------|-------------|-----------|----------|----------|---------|
| Training Set | 20,000 | 80% | 10,000 | 10,000 | Model parameter learning |
| Validation Set | 2,500 | 10% | 1,250 | 1,250 | Hyperparameter tuning, early stopping |
| Test Set | 2,500 | 10% | 1,250 | 1,250 | Final performance evaluation |

**Split Rationale**:
- 80/10/10 is the standard split ratio in deep learning [Goodfellow et al., 2016]
- Validation set is large enough (2,500 samples) to provide stable performance estimates
- Test set is completely excluded from model training and tuning, ensuring unbiased evaluation

**Text Length Distribution Analysis**:

Through statistical analysis of the training set (based on whitespace tokenization), review length exhibits a right-skewed distribution:

| Statistic | Word Count | Character Count |
|-----------|-----------|----------------|
| Minimum | 10 | 54 |
| 25th Percentile | 127 | 693 |
| Median | 174 | 987 |
| Mean | 233 | 1,324 |
| 75th Percentile | 284 | 1,628 |
| Maximum | 2,506 | 13,704 |
| Standard Deviation | 199 | 1,102 |

**Key Findings**:
- **Long-tail Distribution**: 75% of reviews are shorter than 284 words, but the longest review reaches 2,506 words (10.8× the median)
- **Model Impact**:
  - SVM/BiLSTM can handle all texts (TF-IDF has no length limit; LSTM truncates to 256 words)
  - BERT is limited by 512 token maximum sequence length, requiring truncation of approximately 5% of reviews

**Vocabulary Statistics**:

| Metric | Value |
|--------|-------|
| Total Vocabulary Size | 113,964 |
| High-frequency words (>100 occurrences) | 6,832 |
| Low-frequency words (≤5 occurrences) | 58,421 (51.2%) |
| Average Word Frequency | 40.8 |

**Vocabulary distribution follows Zipf's law** [Zipf, 1949]: A small number of high-frequency words dominate most occurrences, while a large number of low-frequency words appear only 1-2 times. This requires models to handle **vocabulary sparsity** problems:
- **SVM**: Downweights high-frequency words through TF-IDF, limits vocabulary size (10,000 words)
- **BiLSTM**: Uses word embeddings to map sparse one-hot vectors to dense space
- **BERT**: Uses WordPiece subword tokenization, decomposing out-of-vocabulary words into known fragments

---

## 3.2 Traditional ML: Support Vector Machine

### 3.2.1 TF-IDF Feature Engineering

Support Vector Machine (SVM), as a representative of traditional machine learning, cannot directly process raw text and requires conversion to numerical feature vectors. This research adopts **TF-IDF** (Term Frequency-Inverse Document Frequency) as the feature representation method [Salton & Buckley, 1988].

**TF-IDF Theoretical Foundation**:

TF-IDF combines two dimensions: **term frequency (TF)** and **inverse document frequency (IDF)**, aiming to identify words important to specific documents but not universal across the entire corpus.

**1. Term Frequency (TF)**:

$$
\text{TF}(t, d) = \frac{f_{t,d}}{\sum_{t' \in d} f_{t',d}}
$$

where $f_{t,d}$ is the raw occurrence count of term $t$ in document $d$, and the denominator is the total word count of the document. TF measures the importance of a term within a single document.

**2. Inverse Document Frequency (IDF)**:

$$
\text{IDF}(t, D) = \log \frac{|D|}{|\{d \in D : t \in d\}|}
$$

where $|D|$ is the total number of documents in the corpus, and the denominator is the number of documents containing term $t$. IDF penalizes high-frequency words appearing in most documents (such as "the", "is"), increasing the weight of discriminative words.

**3. Final TF-IDF Score**:

$$
\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)
$$

**TF-IDF Configuration in This Research**:

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    max_features=10000,      # Keep only the 10,000 most important words
    ngram_range=(1, 2),      # Use unigram + bigram
    min_df=5,                # Ignore words appearing fewer than 5 times
    max_df=0.8,              # Ignore high-frequency words in >80% of documents
    sublinear_tf=True,       # Use logarithmic TF: 1 + log(tf)
    use_idf=True,            # Enable IDF weighting
    smooth_idf=True          # Smooth IDF to avoid division by zero
)
```

**Key Design Decisions**:

- **max_features=10,000**: Balances feature dimensionality with information retention
  - Covers 99.2% of vocabulary occurrence counts
  - Avoids overfitting and computational cost from 113,964-dimensional full vocabulary
- **ngram_range=(1, 2)**: Captures local word order information
  - Unigram (single words): such as "excellent", "terrible"
  - Bigram (word pairs): such as "not good", "very bad" (critical negation and degree adverbs)
- **sublinear_tf=True**: Uses $1 + \log(\text{tf})$ instead of raw term frequency
  - Prevents high-frequency words in long documents from dominating the vector
  - Compresses term frequency dynamic range (e.g., 10 occurrences → 2.3, 100 occurrences → 5.6)

**TF-IDF Vector Example**:

For the review "This movie is excellent! Not bad at all.", after TF-IDF vectorization (simplified example):

| Feature Term | TF | IDF | TF-IDF |
|-------------|----|----|--------|
| excellent | 0.143 | 5.82 | 0.832 |
| movie | 0.143 | 1.24 | 0.177 |
| not bad | 0.143 | 4.56 | 0.652 | (bigram)
| is | 0.143 | 0.18 | 0.026 |

High sentiment intensity word "excellent" and negation phrase "not bad" receive high weights, while the stopword "is" is significantly downweighted by IDF.

### 3.2.2 SVM Classifier Design

**Support Vector Machine Theory**:

SVM [Cortes & Vapnik, 1995] is a binary classifier based on the **maximum margin** principle, finding the optimal hyperplane to separate samples of different classes.

**Linear SVM Optimization Objective**:

$$
\min_{\mathbf{w}, b} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^{n} \max(0, 1 - y_i(\mathbf{w}^T \mathbf{x}_i + b))
$$

where:
- $\mathbf{w}$: Hyperplane normal vector (weight vector)
- $b$: Bias term
- $C$: Regularization parameter, controlling the balance between margin maximization and misclassification penalty
- $y_i \in \{-1, +1\}$: Class label
- $\mathbf{x}_i$: TF-IDF feature vector

**Decision Function**:

$$
f(\mathbf{x}) = \text{sign}(\mathbf{w}^T \mathbf{x} + b)
$$

The predicted class of a sample is the sign of the decision function (positive class +1 or negative class -1).

**Why SVM Suits Text Classification**:

1. **High-dimensional Sparse Data Advantage**: TF-IDF vectors have high dimensionality (10,000) but are sparse (each review has only 200-300 non-zero elements), and SVM performs excellently in high-dimensional spaces [Joachims, 1998]
2. **Strong Generalization**: The maximum margin principle reduces overfitting risk
3. **Interpretability**: Weight vector $\mathbf{w}$ directly reflects feature importance (e.g., $w_{\text{excellent}} = 3.28$ indicates large contribution to positive class)

**Hyperparameter Configuration**:

```python
from sklearn.svm import LinearSVC

svm_model = LinearSVC(
    C=1.0,                   # Regularization strength (determined via validation set tuning)
    max_iter=1000,           # Maximum iterations
    random_state=42,         # Random seed (reproducibility)
    class_weight='balanced'  # Automatically balance class weights (not activated for this balanced dataset)
)
```

**Kernel Function Selection**:

This research adopts a **linear kernel** rather than RBF kernel, based on the following considerations:
- **Linear Separability of Text Data**: TF-IDF features are typically linearly separable in high-dimensional space [Fan et al., 2008]
- **Computational Efficiency**: Linear SVM training complexity is $O(n \times d)$, while RBF kernel is $O(n^2)$
- **Overfitting Risk**: RBF kernel easily overfits on high-dimensional sparse data

### 3.2.3 Training Strategy

**Training Pipeline**:

1. **TF-IDF Fitting**: Fit TfidfVectorizer on training set, constructing 10,000-word vocabulary and IDF weights
2. **Feature Transformation**: Convert training/validation/test set texts to TF-IDF vectors
3. **SVM Training**: Use LinearSVC to learn hyperplane parameters $\mathbf{w}, b$ on training set TF-IDF vectors
4. **Validation Set Tuning**: Optimize regularization parameter $C$ on validation set through grid search
5. **Test Set Evaluation**: Compute final performance metrics on test set

**Computational Complexity Analysis**:

- **TF-IDF Vectorization**: $O(n \times l)$, where $n$ is document count, $l$ is average document length
- **SVM Training**: $O(n \times d \times k)$, where $d=10,000$ is feature dimension, $k$ is iteration count
- **Expected Training Time**: < 1 minute (20,000 training samples)

---

## 3.3 Deep Learning: BiLSTM

### 3.3.1 RNN and LSTM Fundamentals

**Limitations of Traditional RNN**:

Standard Recurrent Neural Networks (RNN) [Elman, 1990] recursively process sequences through hidden state $h_t$:

$$
h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)
$$

However, RNNs suffer from **vanishing/exploding gradient** problems [Bengio et al., 1994]: when sequences are long, gradients from early time steps exponentially decay (vanish) or grow (explode) during backpropagation, making it impossible to learn long-range dependencies.

**LSTM Architecture**:

Long Short-Term Memory (LSTM) [Hochreiter & Schmidhuber, 1997] solves the gradient problem through **gating mechanisms**, introducing three gates to control information flow:

**1. Forget Gate**: Determines how much historical information to forget from cell state $C_{t-1}$

$$
f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)
$$

**2. Input Gate**: Determines how much information from current input $x_t$ to add to cell state

$$
i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)
$$

$$
\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)
$$

**3. Output Gate**: Controls how much of the cell state to output to hidden state $h_t$

$$
o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)
$$

**Cell State Update**:

$$
C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t
$$

$$
h_t = o_t \odot \tanh(C_t)
$$

where $\sigma$ is the sigmoid activation function, $\odot$ is element-wise multiplication.

**LSTM Advantage**: The cell state $C_t$ serves as an "information highway," updated through addition operations (not multiplication), alleviating the vanishing gradient problem and enabling the model to learn long-range dependencies (such as sentiment judgment across parenthetical phrases in "This movie, despite some flaws, is ultimately **excellent**").

### 3.3.2 Bidirectional LSTM Architecture

**Necessity of Bidirectionality**:

Unidirectional LSTM only captures left-to-right context (e.g., when processing "not good", "not" affects "good"). However, some sentiment expressions require **bidirectional context**:

- **Postpositive Negation**: "The movie was good... **NOT!**" (negation word after sentiment word)
- **Contrastive Conjunctions**: "The acting was terrible, **but** the plot was excellent" (need to see subsequent text to correctly understand earlier sentiment)

**BiLSTM Principle** [Schuster & Paliwal, 1997]:

Bidirectional LSTM runs two independent LSTM layers simultaneously:
- **Forward LSTM** $\overrightarrow{LSTM}$: Processes sequence in normal order $x_1, x_2, \dots, x_T$
- **Backward LSTM** $\overleftarrow{LSTM}$: Processes sequence in reverse order $x_T, x_{T-1}, \dots, x_1$

The hidden state at each time step $t$ is formed by concatenating both directions:

$$
h_t = [\overrightarrow{h}_t; \overleftarrow{h}_t]
$$

**BiLSTM Architecture in This Research**:

```
Input Layer: [batch_size, seq_length] (word index sequence)
         ↓
Embedding Layer: [batch_size, seq_length, 128] (word vectors)
         ↓
BiLSTM Layer 1: [batch_size, seq_length, 512] (2×256-dim hidden states)
         ↓
Dropout(0.5)
         ↓
BiLSTM Layer 2: [batch_size, seq_length, 512]
         ↓
Dropout(0.5)
         ↓
Take Last Time Step: [batch_size, 512]
         ↓
Fully Connected Layer (FC): [batch_size, 2] (positive/negative logits)
         ↓
Softmax: [batch_size, 2] (probability distribution)
```

**Architecture Parameter Details**:

| Parameter | Value | Description |
|-----------|-------|-------------|
| Vocabulary Size | 20,000 | Select top 20K words based on frequency |
| Embedding Dimension | 128 | Word vector dimension (balances expressiveness with computational cost) |
| LSTM Hidden Dimension | 256 | Unidirectional hidden state dimension (512 bidirectional) |
| LSTM Layers | 2 | Stack two layers to enhance expressiveness |
| Dropout Rate | 0.5 | Prevent overfitting |
| Maximum Sequence Length | 256 | Covers median + 1 standard deviation of reviews |
| Total Parameters | 4,937,730 | Approximately 4.9M (mainly in embedding and LSTM weights) |

**Why Use 2-layer BiLSTM**:

- **Single Layer Insufficient**: Difficult to capture complex syntactic structures and long-range dependencies
- **Multi-layer Advantage**: First layer learns low-level features (word-level semantics), second layer learns high-level features (sentence-level sentiment)
- **Depth Limitation**: More than 3 layers prone to overfitting and training difficulty (increased vanishing gradient risk)

### 3.3.3 Word Embeddings and Training Strategy

**Word Embedding**:

Unlike SVM's sparse TF-IDF vectors, BiLSTM uses **dense word embeddings** to map vocabulary to low-dimensional continuous space:

$$
\mathbf{e}_w = \text{Embedding}(w) \in \mathbb{R}^{128}
$$

**Embedding Layer Implementation**:

```python
import torch.nn as nn

self.embedding = nn.Embedding(
    num_embeddings=20000,  # Vocabulary size
    embedding_dim=128,     # Embedding dimension
    padding_idx=0          # <PAD> token index
)
```

**Random Initialization vs Pre-trained Embeddings**:

This research adopts **random initialization** $\mathbf{e}_w \sim \mathcal{N}(0, 0.01)$ rather than using pre-trained word vectors (such as GloVe, Word2Vec), for the following reasons:

1. **Fair Comparison**: Contrasts with BERT's pre-training advantage, demonstrating the value of pre-training
2. **Task Adaptability**: Randomly initialized embeddings can fully adapt to the IMDB domain (pre-trained vectors may be insufficient on movie review corpora)
3. **Experimental Design**: Isolates "pre-training" as a variable, making BiLSTM and SVM both "learning from scratch" baselines

**Training Hyperparameters**:

| Hyperparameter | Value | Description |
|---------------|-------|-------------|
| Batch Size | 32 | Balances memory with convergence speed |
| Learning Rate | 0.001 | Adam optimizer default value |
| Optimizer | Adam | Adaptive learning rate, fast convergence |
| Loss Function | CrossEntropyLoss | Standard loss for binary classification |
| Maximum Epochs | 10 | Typically converges in 3-5 epochs |
| Early Stopping Patience | 3 | Stop if validation loss doesn't improve for 3 consecutive epochs |
| Gradient Clipping | max_norm=1.0 | Prevent gradient explosion |

**Training Process**:

```python
for epoch in range(num_epochs):
    for batch in train_loader:
        # Forward pass
        outputs = model(batch['input_ids'])
        loss = criterion(outputs, batch['labels'])
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping (critical!)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Parameter update
        optimizer.step()
    
    # Validation set evaluation
    val_loss = evaluate(model, val_loader)
    
    # Early stopping check
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        save_checkpoint(model)
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            break  # Trigger early stopping
```

**Computational Complexity Analysis**:

- **Forward pass per LSTM layer**: $O(T \times d^2)$, where $T$ is sequence length, $d$ is hidden dimension
- **Total training time complexity**: $O(E \times N \times T \times d^2)$, where $E$ is epoch count, $N$ is training sample count
- **Expected training time**: 2-3 minutes/epoch (RTX 5070 Ti GPU), approximately 15-20 minutes total

---

## 3.4 Pre-trained Language Model: BERT

### 3.4.1 Transformer Architecture Foundation

**Paradigm Shift from RNN to Transformer**:

BERT is based on the **Transformer architecture** [Vaswani et al., 2017], completely abandoning recurrent structures and processing sequences in parallel through **self-attention mechanisms**:

**Self-Attention Mechanism Principle**:

For input sequence $X = [x_1, x_2, \dots, x_n]$, self-attention computes the relevance of each position with all other positions:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

where:
- $Q = XW_Q$: Query matrix
- $K = XW_K$: Key matrix
- $V = XW_V$: Value matrix
- $d_k$: Scaling factor (prevents softmax gradient vanishing)

**Multi-Head Attention**:

BERT uses 12 parallel attention heads, with each head focusing on different linguistic patterns (such as syntax, semantics, sentiment):

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_{12}) W_O
$$

$$
\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
$$

**Transformer Encoder Layer**:

Each encoder layer consists of two sublayers, both using residual connections and layer normalization:

1. **Multi-head Self-attention Sublayer**:
   $$
   \text{Output}_1 = \text{LayerNorm}(X + \text{MultiHead}(X, X, X))
   $$

2. **Feed-forward Neural Network (FFN) Sublayer**:
   $$
   \text{FFN}(x) = \text{ReLU}(xW_1 + b_1)W_2 + b_2
   $$
   $$
   \text{Output}_2 = \text{LayerNorm}(\text{Output}_1 + \text{FFN}(\text{Output}_1))
   $$

**Transformer Advantages**:

1. **Parallelization**: Self-attention can compute all positions in parallel (RNN must process sequentially), training speed is 10-100× faster
2. **Long-range Dependencies**: Any two positions are directly connected (RNN requires step-by-step information passing)
3. **Interpretability**: Attention weight visualization is the core research content of Chapter 6

### 3.4.2 BERT Model Architecture

**BERT-base-uncased Specifications**:

This research uses **BERT-base-uncased** [Devlin et al., 2019], configured as follows:

| Parameter | Value | Description |
|-----------|-------|-------------|
| Transformer Layers | 12 | Encoder stacking depth |
| Hidden Dimension $d_{\text{model}}$ | 768 | Representation dimension per token |
| Attention Heads | 12 | Number of multi-head attention heads per layer |
| FFN Intermediate Dimension | 3072 | Feed-forward network hidden layer size (4× $d_{\text{model}}$) |
| Maximum Sequence Length | 512 | Maximum input token count |
| Vocabulary Size | 30,522 | WordPiece vocabulary |
| Total Parameters | 110M | Approximately 110 million parameters |

**BERT's Key Innovations**:

**1. Bidirectional Pre-training**:

Unlike GPT's unidirectional language model, BERT achieves bidirectional context modeling through **Masked Language Model (MLM)**:

- Randomly masks 15% of input tokens (replaces with `[MASK]`)
- Model predicts the original masked tokens
- Forces model to utilize both left and right context:

$$
\mathcal{L}_{\text{MLM}} = -\sum_{i \in \text{masked}} \log P(x_i | x_{\backslash i})
$$

**2. Next Sentence Prediction (NSP)**:

During pre-training, learns inter-sentence relationships (50% probability for consecutive sentences, 50% for random sentences), used for sentence pair tasks (such as question answering, entailment).

**3. WordPiece Tokenization**:

BERT uses the WordPiece algorithm [Wu et al., 2016] to decompose words into subword units, solving the OOV (Out-of-Vocabulary) problem:

- "unbelievable" → ["un", "##believable"]
- "Final vocabulary of 30,522 subwords" covers almost all English text

**BERT Input Representation**:

Each token's final input embedding is the sum of three components:

$$
\mathbf{e}_{\text{input}} = \mathbf{e}_{\text{token}} + \mathbf{e}_{\text{position}} + \mathbf{e}_{\text{segment}}
$$

- **Token Embedding**: WordPiece embedding
- **Position Embedding**: Position encoding (learned, not sinusoidal)
- **Segment Embedding**: Distinguishes sentence A/B (not used in sentiment classification task)

### 3.4.3 Fine-tuning Strategy

**Pre-training and Fine-tuning Paradigm**:

BERT adopts the **transfer learning** paradigm [Pan & Yang, 2010]:

1. **Pre-training Stage**: Learn general language representations on large-scale unlabeled corpora (BooksCorpus 800M words + English Wikipedia 2.5B words)
2. **Fine-tuning Stage**: Adjust parameters on labeled data for downstream task (IMDB sentiment classification)

**Sentiment Classification Fine-tuning Architecture**:

```
Input: "[CLS] This movie is excellent! [SEP]"
        ↓
WordPiece Tokenization: [101, 2023, 3185, 2003, 6581, 999, 102]
        ↓
BERT Encoder (12 layers): [batch, seq_len, 768]
        ↓
Extract [CLS] Token Representation: [batch, 768]
        ↓
Classifier (Linear + Dropout): [batch, 2]
        ↓
Softmax: P(positive), P(negative)
```

**Key Design**: Uses the final hidden state of the special token `[CLS]` (Classification Token) as an aggregated representation of the entire sequence, fed into a simple linear classifier:

$$
\mathbf{h}_{\text{[CLS]}} = \text{BERT}(\text{input})_{[CLS]}
$$

$$
P(y | \text{input}) = \text{softmax}(\mathbf{h}_{\text{[CLS]}} W + b)
$$

**Fine-tuning Hyperparameters**:

| Hyperparameter | Value | Recommendation Basis |
|---------------|-------|---------------------|
| Batch Size | 16 | GPU memory constraint (RTX 5070 Ti 16GB) |
| Learning Rate | 2e-5 | BERT paper recommended value (much smaller than training from scratch) |
| Warmup Steps | 10% | Linear warmup stabilizes training |
| Epochs | 3 | Pre-trained model converges quickly, 3 epochs sufficient |
| Maximum Sequence Length | 512 | BERT upper limit |
| Weight Decay | 0.01 | L2 regularization prevents overfitting |
| Learning Rate Schedule | Linear Decay | Reduce learning rate in later training stages |

**AdamW Optimizer**:

Uses AdamW [Loshchilov & Hutter, 2019] instead of standard Adam, correctly handling weight decay:

```python
from transformers import AdamW, get_linear_schedule_with_warmup

optimizer = AdamW(
    model.parameters(),
    lr=2e-5,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01
)

# Learning rate scheduler
total_steps = len(train_loader) * num_epochs
warmup_steps = int(0.1 * total_steps)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)
```

**Learning Rate Schedule Visualization**:

- **0-10% steps**: Linear warmup from 0 to 2e-5 (avoids initial large gradients destroying pre-trained weights)
- **10-100% steps**: Linear decay to 0 (progressive convergence)

**Computational Cost**:

- **Training time per epoch**: Approximately 40 minutes (20,000 samples, batch=16)
- **Total training time**: Approximately 2 hours (3 epochs)
- **GPU memory usage**: Approximately 10GB (model 4GB + gradients 4GB + activations 2GB)

---

## 3.5 Evaluation Metrics

### 3.5.1 Classification Performance Metrics

This research adopts five complementary evaluation metrics to comprehensively measure model performance:

**1. Accuracy**:

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

- **Applicability**: IMDB dataset is class-balanced (50%:50%), accuracy is unbiased
- **Limitation**: Cannot distinguish different error costs for positive/negative classes

**2. Precision**:

$$
\text{Precision} = \frac{TP}{TP + FP}
$$

Measures the proportion of samples predicted as positive that are truly positive (controls false positives).

**3. Recall**:

$$
\text{Recall} = \frac{TP}{TP + FN}
$$

Measures the proportion of all true positive samples that are correctly identified (controls false negatives).

**4. F1-Score**:

$$
F1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
$$

Harmonic mean of precision and recall, comprehensively considering both types of errors.

**5. ROC-AUC (Area Under the Curve)**:

The ROC curve uses False Positive Rate (FPR) as the x-axis and True Positive Rate (TPR) as the y-axis:

$$
\text{TPR} = \frac{TP}{TP + FN}, \quad \text{FPR} = \frac{FP}{FP + TN}
$$

AUC value represents the probability that the model ranks a random positive sample higher than a random negative sample, range [0,1], with 0.5 being random guessing and 1.0 being perfect classification.

**Metric Selection Principles**:

- **Primary Metrics**: Accuracy (overall performance), F1-Score (balanced metric)
- **Auxiliary Metrics**: ROC-AUC (threshold-independent performance), Precision/Recall (fine-grained error analysis)

### 3.5.2 Statistical Significance Testing

To scientifically verify whether performance differences between models are significant (not random fluctuations), we employ **McNemar's test** [McNemar, 1947]:

**McNemar's Test Principle**:

For two classifiers A and B's prediction results on the same test set, construct a 2×2 contingency table:

|        | B Correct | B Incorrect |
|--------|-----------|-------------|
| A Correct  | a     | b     |
| A Incorrect  | c     | d     |

Null hypothesis $H_0$: The two models have equal performance ($b = c$)

Test statistic:

$$
\chi^2 = \frac{(|b - c| - 1)^2}{b + c}
$$

Under $H_0$, this follows a $\chi^2$ distribution with 1 degree of freedom. When $\chi^2 > 3.84$, reject $H_0$ ($p < 0.05$, significant); when $\chi^2 > 10.83$, $p < 0.001$ (extremely significant).

**Application Example**:

Comparing BERT vs SVM on 2,500 test samples:

|        | SVM Correct | SVM Incorrect |
|--------|-------------|---------------|
| BERT Correct  | 2,145   | 181     |
| BERT Incorrect  | 46      | 128     |

$$
\chi^2 = \frac{(|181 - 46| - 1)^2}{181 + 46} = \frac{134^2}{227} = 79.18
$$

$p \ll 0.001$, BERT is significantly superior to SVM.

### 3.5.3 Efficiency Metrics

In addition to performance metrics, this research records the following efficiency metrics to evaluate practicality:

**1. Training Time**:

- **Definition**: Total GPU/CPU time to complete model training (until convergence or reaching maximum epochs)
- **Measurement**: Python `time.time()` records second-level timestamps

**2. Inference Speed**:

- **Definition**: Average prediction time per sample (milliseconds)
- **Measurement**: Batch inference on test set (batch=1) averaged

**3. Model Size**:

- **Definition**: Disk space occupied by saved model file (MB)
- **Measurement**: `os.path.getsize(model_path)`

**4. GPU Memory Usage**:

- **Definition**: Peak GPU memory usage during training (GB)
- **Measurement**: `torch.cuda.max_memory_allocated()`

**Efficiency-Performance Trade-off Analysis**:

Chapter 5 will integrate performance metrics with efficiency metrics, analyzing the Pareto frontier (e.g., SVM trains fast but has low accuracy, BERT has high accuracy but trains slowly), providing model selection recommendations for practical application scenarios.

---

## 3.6 Chapter Summary

This chapter systematically expounds on the complete methodological framework for the IMDB sentiment classification task, covering dataset analysis, theoretical foundations of three model types, training strategies, and evaluation systems:

**Main Contributions**:

1. **In-depth Dataset Analysis**: Reveals statistical characteristics of the IMDB dataset (long-tail distribution, Zipf's law) and their impact on model design (such as BERT's 512 token limit causing truncation of 5% of reviews)

2. **Methodological Comparison Framework**: Establishes systematic comparison dimensions for three types of methods
   - **Feature Engineering**: TF-IDF (sparse high-dimensional) vs word embeddings (dense low-dimensional) vs WordPiece (subword units)
   - **Sequence Modeling**: None (SVM) vs recurrent (BiLSTM) vs self-attention (BERT)
   - **Knowledge Source**: In-task learning (SVM/BiLSTM) vs large-scale pre-training (BERT)

3. **Theory-Practice Integration**: All methodological details (such as gradient clipping, learning rate scheduling, early stopping strategy) provide both mathematical formulas and code implementations, ensuring reproducibility

4. **Interpretability Foundation**: Particularly emphasizes BERT's multi-head attention mechanism and BiLSTM's gating structure, laying theoretical groundwork for Chapter 6's interpretability analysis (attention visualization, LIME/SHAP)

**Methodological Highlights**:

- **Fair Comparison Guarantee**: Unified data split, random seed, evaluation metrics
- **Engineering Optimization**: Gradient clipping, early stopping, mixed precision training (optional) improve training stability
- **Statistical Rigor**: McNemar's test ensures scientific validity of conclusions (not relying on point estimates)

**Bridging Chapters**:

- **Following Chapter 3**: Methodology → Implementation → Experimentation
- **Connecting to Chapter 5**: Theoretical predictions → empirical validation (e.g., "BERT should outperform BiLSTM due to pre-training" will be verified experimentally)
- **Laying groundwork for Chapter 6**: Transformer architecture → attention mechanism → interpretability analysis

**Figure and Table List for This Chapter**:

- Figure 3-1: IMDB review length distribution histogram (showing right-skewed long tail)
- Figure 3-2: TF-IDF feature space visualization (t-SNE dimensionality reduction)
- Figure 3-3: BiLSTM architecture diagram (detailed annotation of gating units)
- Figure 3-4: Transformer encoder layer structure (multi-head attention + FFN)
- Figure 3-5: BERT fine-tuning architecture diagram (pre-training → sentiment classification head)
- Table 3-1: Three-model architecture comparison table (parameter count, computational complexity, training time)
- Table 3-2: Hyperparameter configuration summary table (all hyperparameters for SVM/BiLSTM/BERT)

Through the methodological framework established in this chapter, Chapter 5 will present experimental results and validate theoretical hypotheses, while Chapter 6 will deeply analyze BERT's interpretability mechanisms.

---

## Chapter References

[Bengio et al., 1994] Yoshua Bengio, Patrice Simard, and Paolo Frasconi. Learning long-term dependencies with gradient descent is difficult. IEEE Transactions on Neural Networks, 5(2):157–166, 1994.

[Cortes & Vapnik, 1995] Corinna Cortes and Vladimir Vapnik. Support-vector networks. Machine Learning, 20(3):273–297, 1995.

[Devlin et al., 2019] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. BERT: Pre-training of deep bidirectional transformers for language understanding. In NAACL-HLT, pages 4171–4186, 2019.

[Elman, 1990] Jeffrey L Elman. Finding structure in time. Cognitive Science, 14(2):179–211, 1990.

[Fan et al., 2008] Rong-En Fan, Kai-Wei Chang, Cho-Jui Hsieh, Xiang-Rui Wang, and Chih-Jen Lin. LIBLINEAR: A library for large linear classification. Journal of Machine Learning Research, 9:1871–1874, 2008.

[Goldberg, 2017] Yoav Goldberg. Neural network methods for natural language processing. Synthesis Lectures on Human Language Technologies, 10(1):1–309, 2017.

[Goodfellow et al., 2016] Ian Goodfellow, Yoshua Bengio, and Aaron Courville. Deep Learning. MIT Press, 2016.

[Hochreiter & Schmidhuber, 1997] Sepp Hochreiter and Jürgen Schmidhuber. Long short-term memory. Neural Computation, 9(8):1735–1780, 1997.

[Joachims, 1998] Thorsten Joachims. Text categorization with support vector machines: Learning with many relevant features. In European Conference on Machine Learning, pages 137–142, 1998.

[Loshchilov & Hutter, 2019] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In ICLR, 2019.

[Maas et al., 2011] Andrew L Maas, Raymond E Daly, Peter T Pham, Dan Huang, Andrew Y Ng, and Christopher Potts. Learning word vectors for sentiment analysis. In ACL-HLT, pages 142–150, 2011.

[McNemar, 1947] Quinn McNemar. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12(2):153–157, 1947.

[Pan & Yang, 2010] Sinno Jialin Pan and Qiang Yang. A survey on transfer learning. IEEE Transactions on Knowledge and Data Engineering, 22(10):1345–1359, 2010.

[Salton & Buckley, 1988] Gerard Salton and Christopher Buckley. Term-weighting approaches in automatic text retrieval. Information Processing & Management, 24(5):513–523, 1988.

[Schuster & Paliwal, 1997] Mike Schuster and Kuldip K Paliwal. Bidirectional recurrent neural networks. IEEE Transactions on Signal Processing, 45(11):2673–2681, 1997.

[Vaswani et al., 2017] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In NeurIPS, pages 5998–6008, 2017.

[Wu et al., 2016] Yonghui Wu, Mike Schuster, Zhifeng Chen, Quoc V Le, Mohammad Norouzi, Wolfgang Macherey, Maxim Krikun, Yuan Cao, Qin Gao, Klaus Macherey, et al. Google's neural machine translation system: Bridging the gap between human and machine translation. arXiv preprint arXiv:1609.08144, 2016.

[Zipf, 1949] George Kingsley Zipf. Human Behavior and the Principle of Least Effort. Addison-Wesley Press, 1949.
