# Chapter 2: Literature Review

Sentiment analysis (SA), as one of the core tasks in Natural Language Processing (NLP), aims to automatically identify and extract subjective sentiment information from text. Since the early 2000s, SA technology has undergone a paradigm evolution from **rule-based methods** to **traditional machine learning**, then to **deep learning**, and ultimately to **pre-trained large models** [Pang & Lee, 2008].

This chapter systematically reviews the key technological developments in the SA field, providing a theoretical foundation for the methodological choices and interpretability analysis in this research.

**Chapter Organization**:

- **§2.1**: Evolution of SA methods (technological development trajectory from lexicon methods to deep learning)
- **§2.2**: Deep learning applications in NLP (breakthroughs in word embeddings, RNN/LSTM, attention mechanisms)
- **§2.3**: Pre-trained model revolution (Transformer architecture, rise of BERT family models)
- **§2.4**: Model interpretability research (attention analysis, LIME/SHAP, current status of trustworthy AI research)
- **§2.5**: Chapter summary

---

## 2.1 Evolution of Sentiment Analysis Methods

### 2.1.1 Early Methods: Lexicon-based and Rule-based Approaches

Early SA research primarily relied on **sentiment lexicons** and **hand-crafted rules**. Representative work includes:

- **Sentiment Lexicon Construction**: Lexicons such as SentiWordNet [Baccianella et al., 2010] and VADER [Hutto & Gilbert, 2014] assign polarity scores (positive/negative/neutral) to each vocabulary word
- **Rule-driven Methods**: Adjusting sentence polarity by identifying negation words (such as "not"), intensifiers (such as "very"), and contrastive conjunctions (such as "but")

**Advantages**:

- Highly interpretable (directly traceable to sentiment words and grammatical rules)
- No need for labeled data (lexicons can be reused)
- Domain knowledge can be directly incorporated into rules

**Limitations**:

- Difficult to handle complex linguistic phenomena (sarcasm, metaphor, context dependency)
- High cost of lexicon construction and poor domain transferability
- Performance limited by rule coverage (typically accuracy <75%)

### 2.1.2 Traditional Machine Learning Era

**From 2002 to 2012**, machine learning methods began to dominate SA research. The pioneering work of Pang et al. [2002] first applied classifiers such as **Naive Bayes**, **Support Vector Machines (SVM)**, and **Maximum Entropy** to movie review sentiment classification, achieving 82.9% accuracy on the Stanford movie review dataset.

**Feature Engineering Paradigm**:

1. **Bag-of-Words (BoW) Model**:
   - Unigram/Bigram/N-gram feature extraction
   - TF-IDF weighting scheme [Salton & Buckley, 1988]
   
2. **Linguistic Features**:
   - Part-of-speech (POS) tagging
   - Syntactic dependencies
   - Negation scope detection

3. **Sentiment-specific Features**:
   - Sentiment word frequency statistics
   - Polarity shifting patterns

**Representative Models**:

| Model | Characteristics | Performance Range | References |
|-------|----------------|-------------------|------------|
| **Naive Bayes** | Based on conditional independence assumption, computationally efficient | 75-80% | [Pang et al., 2002] |
| **SVM** | Maximum margin classifier, strong generalization ability | 82-88% | [Pang & Lee, 2004] |
| **Logistic Regression** | Probabilistic output, easy to interpret | 80-85% | [Fan et al., 2008] |
| **Random Forest** | Ensemble learning, feature importance visualization | 83-87% | [Breiman, 2001] |

**Key Contributions**:

- **Dataset Construction**: The IMDB dataset [Maas et al., 2011] and Stanford Sentiment Treebank [Socher et al., 2013] became standard evaluation benchmarks
- **Cross-domain Transfer Learning**: Blitzer et al. [2007] proposed Structural Correspondence Learning (SCL) to address domain adaptation problems
- **Aspect-based Sentiment Analysis**: Expanded from document-level and sentence-level to aspect-level fine-grained analysis [Hu & Liu, 2004]

**Limitations**:

- Feature engineering relies on domain expert knowledge
- BoW models lose word order and semantic information
- Difficult to capture long-range dependencies

---

## 2.2 Deep Learning for NLP

### 2.2.1 Word Embedding Revolution

In **2013**, Mikolov et al. proposed **Word2Vec** [Mikolov et al., 2013], marking a breakthrough in distributed semantic representations. The core idea is based on the **distributional hypothesis**: "words with similar contexts have similar semantics."

**Word2Vec Model Architecture**:

1. **CBOW** (Continuous Bag-of-Words): Predicts the center word from context words
   
   $$
   p(w_t | w_{t-n}, \ldots, w_{t-1}, w_{t+1}, \ldots, w_{t+n})
   $$

2. **Skip-gram**: Predicts context words from the center word (performs better in SA)
   
   $$
   p(w_{t+j} | w_t), \quad j \in [-n, n], j \neq 0
   $$

**Subsequent Improvements**:

- **GloVe** [Pennington et al., 2014]: Combines global word co-occurrence matrices with local context windows
- **FastText** [Bojanowski et al., 2017]: Subword embeddings to handle out-of-vocabulary (OOV) words

**Impact on Sentiment Analysis**:

- Compresses word representation from high-dimensional sparse one-hot vectors to low-dimensional dense vectors (typically 300 dimensions)
- Semantically similar words are close in the embedding space (such as "excellent" and "outstanding")
- Can be pre-trained on large-scale unlabeled corpora (such as Wikipedia) and transferred to downstream tasks

### 2.2.2 Recurrent Neural Networks and LSTM

**Recurrent Neural Networks (RNN)** capture sequential information through hidden states, naturally suited for text processing. However, original RNNs face the **vanishing/exploding gradient** problem [Bengio et al., 1994].

**LSTM Breakthrough**:

Hochreiter and Schmidhuber [1997] proposed **Long Short-Term Memory (LSTM)**, solving the long-range dependency problem through **gating mechanisms**:

$$
\begin{aligned}
f_t &= \sigma(W_f \cdot [h_{t-1}, x_t] + b_f) \quad \text{(Forget Gate)} \\
i_t &= \sigma(W_i \cdot [h_{t-1}, x_t] + b_i) \quad \text{(Input Gate)} \\
\tilde{C}_t &= \tanh(W_C \cdot [h_{t-1}, x_t] + b_C) \quad \text{(Candidate)} \\
C_t &= f_t \odot C_{t-1} + i_t \odot \tilde{C}_t \quad \text{(Cell State)} \\
o_t &= \sigma(W_o \cdot [h_{t-1}, x_t] + b_o) \quad \text{(Output Gate)} \\
h_t &= o_t \odot \tanh(C_t) \quad \text{(Hidden State)}
\end{aligned}
$$

**Bidirectional LSTM (BiLSTM)** [Schuster & Paliwal, 1997]:

- **Forward LSTM**: Scans text from left to right $\overrightarrow{h}_t$
- **Backward LSTM**: Scans text from right to left $\overleftarrow{h}_t$
- **Final representation**: Concatenates bidirectional hidden states $h_t = [\overrightarrow{h}_t; \overleftarrow{h}_t]$

**Applications in Sentiment Analysis**:

- Tang et al. [2015] proposed **Target-dependent LSTM**, achieving SOTA in aspect-level SA
- Wang et al. [2016] proposed **Attention-based LSTM**, highlighting key sentiment words through attention weights
- Typical performance: 88-91% accuracy on the IMDB dataset [Maas et al., 2011]

**Limitations**:

- Sequential computation leads to slow training (cannot be parallelized)
- Even with LSTM, very long sequences (>500 words) still have gradient issues
- Limited hidden state capacity makes it difficult to model complex global dependencies

### 2.2.3 CNN for Text Classification

Kim [2014] demonstrated that simple **Convolutional Neural Networks (CNN)** perform excellently in sentence classification tasks:

- Uses multi-scale convolutional kernels (such as 3-gram, 4-gram, 5-gram) to capture local n-gram patterns
- Extracts most salient features through max-pooling
- Trains faster than RNN (can be parallelized), with performance approaching LSTM for short text classification

---

## 2.3 Pre-trained Model Revolution

### 2.3.1 Transformer Architecture Breakthrough

In **2017**, Vaswani et al. proposed **Transformer** [Vaswani et al., 2017], fundamentally changing the NLP research paradigm. The core innovation is the **self-attention mechanism**, completely abandoning recurrent and convolutional structures.

**Self-Attention Mechanism Principle**:

For input sequence $X = [x_1, x_2, \ldots, x_n]$, Query, Key, and Value matrices are obtained through linear transformations:

$$
Q = XW_Q, \quad K = XW_K, \quad V = XW_V
$$

**Scaled Dot-Product Attention** computes attention weights:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

where $d_k$ is the Key vector dimension (typically 64), and division by $\sqrt{d_k}$ prevents softmax gradients from becoming too small.

**Multi-Head Attention**:

Computes $h$ groups of attention in parallel (BERT-base uses 12 heads), capturing different semantic relationships:

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W_O
$$

$$
\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
$$

**Transformer Advantages**:

- **Parallel Computation**: All positions are processed simultaneously, training speed is 10-100× faster
- **Long-range Dependency Modeling**: Path length between any two words is O(1) (compared to O(n) for RNN)
- **Interpretability Potential**: Attention weight visualization reveals model attention patterns

### 2.3.2 BERT Family Models

**The Birth of BERT**:

Devlin et al. [2019] proposed **BERT** (Bidirectional Encoder Representations from Transformers), achieving SOTA performance on 11 NLP tasks. Three core innovations:

1. **Bidirectional Pre-training**:
   - Unlike GPT's unidirectional language model (only looks at left context)
   - Simultaneously utilizes both left and right context information

2. **Masked Language Model (MLM)**:
   - Randomly masks 15% of input tokens
   - Model predicts masked words, forcing learning of bidirectional representations
   
   $$
   \mathcal{L}_{\text{MLM}} = -\mathbb{E}_{x \sim \mathcal{D}} \log P(x_i | x_{\backslash i})
   $$

3. **Next Sentence Prediction (NSP)**:
   - Predicts whether sentence B follows sentence A
   - Helps understand inter-sentence relationships (though subsequent research showed NSP has limited effect [Liu et al., 2019])

**BERT-base Architecture Specifications**:

- **Layers**: 12 Transformer encoder layers
- **Hidden dimension**: 768
- **Attention heads**: 12 (64 dimensions per head)
- **Parameters**: 110M
- **Pre-training corpus**: BooksCorpus (800M words) + English Wikipedia (2,500M words)

**Performance Leap in Sentiment Analysis**:

| Dataset | Traditional Method (SVM) | LSTM | BERT | Improvement |
|---------|-------------------------|------|------|-------------|
| IMDB | 87-88% | 89-90% | **93-94%** | +5-6% |
| SST-2 | 85% | 87-88% | **93.5%** | +8.5% |
| Yelp | 90% | 91% | **95.6%** | +5.6% |

**BERT Variants**:

1. **RoBERTa** [Liu et al., 2019]:
   - Removes NSP task
   - Larger batch size (8K vs 256)
   - Longer pre-training time (500K steps vs 100K steps)
   - Dynamic masking (changes mask positions each epoch)
   - **Result**: Outperforms BERT by 1-2% on most tasks

2. **DistilBERT** [Sanh et al., 2019]:
   - Knowledge distillation compresses BERT
   - Retains 97% performance but reduces parameters by 40% (66M), speeds up by 60%
   - Suitable for resource-constrained scenarios (mobile devices, real-time systems)

3. **ALBERT** [Lan et al., 2020]:
   - Parameter sharing (cross-layer weight sharing)
   - Sentence Order Prediction (SOP) replaces NSP
   - Reduces parameters by 89% with slight performance improvement

### 2.3.3 Pre-training and Fine-tuning Paradigm

**Two-stage Learning Paradigm**:

1. **Pre-training Stage**:
   - Self-supervised learning on large-scale unlabeled corpora (MLM, NSP tasks)
   - Learns general language representations (lexical, syntactic, semantic knowledge)
   - Train once, reuse for multiple tasks

2. **Fine-tuning Stage**:
   - Supervised learning on labeled data for downstream tasks
   - Adds task-specific classification layers (such as linear layer for sentiment classification)
   - End-to-end training (all model parameters are updated)

**Fine-tuning Strategy** (using BERT sentiment classification as example):

- **Classification Head Design**: Uses the final hidden state of [CLS] token $h_{\text{[CLS]}}$ through a linear layer for classification
  
  $$
  \mathbf{y} = \text{softmax}(W \cdot h_{\text{[CLS]}} + b)
  $$

- **Hyperparameter Settings**:
  - Learning rate: 2e-5 (much smaller than 1e-3 for training from scratch)
  - Batch size: 16 or 32
  - Epochs: 2-4 (excessive fine-tuning leads to forgetting pre-trained knowledge)

- **Optimizer**: AdamW [Loshchilov & Hutter, 2019] (Adam variant with decoupled weight decay)

**Advantages of Pre-trained Models**:

- **Few-shot Learning Capability**: Can achieve >90% accuracy even with only 1,000 labeled data points
- **Generalization Ability**: Linguistic knowledge acquired from pre-training can transfer to different domains/tasks
- **End-to-end Optimization**: Joint optimization of feature extraction and classifier avoids error propagation

---

## 2.4 Research on Model Interpretability

### 2.4.1 Definition and Taxonomy of Interpretability

**Interpretability Definition**:

Lipton [2018] defines interpretability as "the degree to which a human can understand the basis of a model's decisions." Doshi-Velez and Kim [2017] further propose a three-tier definition:

1. **Transparency**: The model itself can be understood by humans (such as linear models, decision trees)
2. **Post-hoc Interpretability**: Explaining black-box models through external methods (such as LIME, SHAP)
3. **Functional Transparency**: Understanding how the model maps inputs to outputs

**Interpretability Method Classification**:

Guidotti et al. [2018] propose a systematic classification framework:

| Dimension | Category | Representative Methods |
|-----------|----------|----------------------|
| **Explanation Scope** | Global Explanation | Feature importance ranking, rule extraction |
|  | Local Explanation | LIME, SHAP, counterfactual explanations |
| **Model Dependency** | Model-specific | Attention visualization, gradient analysis |
|  | Model-agnostic | LIME, SHAP, perturbation analysis |
| **Explanation Form** | Feature Importance | SHAP values, attention weights |
|  | Rule Extraction | Decision tree approximation, logical rules |
|  | Example-based | Prototype samples, adversarial examples |

### 2.4.2 Interpretability of Attention Mechanisms

**Attention as Explanation Hypothesis**:

After Bahdanau et al. [2015] proposed the attention mechanism, many researchers hypothesized that "attention weights reflect the importance for model decisions." For example, in SA, high attention weights should concentrate on sentiment words.

**Controversy and Criticism**:

Jain and Wallace [2019] challenged this hypothesis through experiments, finding:

1. **Attention inconsistent with gradients**: Words with high attention weights do not necessarily have large gradients
2. **Counterfactual test failure**: Modifying attention weight distributions does not necessarily change model predictions
3. **Multiple attention distributions produce the same output**: Multiple "optimal" attention patterns exist

Wiegreffe and Pinter [2019] propose a defense view:

- Attention provides **sufficient but not necessary** explanation
- In multi-head attention, different heads capture different linguistic phenomena
- Need to cross-validate with other methods (such as LIME, SHAP)

**BERT Attention Analysis**:

Clark et al. [2019] systematically analyze BERT-base's 144 attention heads (12 layers × 12 heads), finding:

- **Shallow layers** (1-4): Focus on **position and syntax** (such as adjacent words, punctuation)
- **Middle layers** (5-8): Focus on **grammatical structure** (such as subject-verb relations, modification relations)
- **Deep layers** (9-12): Focus on **semantic relevance** (such as coreference, long-range dependencies)

**Special Patterns**:

- **[SEP] attention**: Some heads focus on [SEP] tokens, possibly for sentence-level representation
- **Broad attention**: Some heads assign uniform weights to all words, possibly capturing global information
- **Focused attention**: Some heads highly concentrate on few key words (such as sentiment words, negation words)

### 2.4.3 LIME and Local Interpretability

**LIME Principle**:

Ribeiro et al. [2016] proposed **LIME** (Local Interpretable Model-agnostic Explanations), with the core idea:

> In the **local neighborhood** of prediction sample $x$, approximate the **complex black-box model** with an **interpretable model** (such as a linear model).

**Algorithm Process**:

1. **Generate perturbed samples**: Randomly delete words from input text, generating $N$ neighborhood samples
   
   $$
   x' \sim \pi_x(x') = \exp\left(-\frac{d(x, x')^2}{\sigma^2}\right)
   $$
   
   where $d(x, x')$ is sample distance (such as Jaccard distance), $\pi_x$ is neighborhood kernel function

2. **Black-box model prediction**: Compute prediction probability $f(x')$ for all neighborhood samples

3. **Train interpretable model**: Learn linear model $g$ to minimize weighted loss
   
   $$
   \xi(x) = \arg\min_{g \in \mathcal{G}} \mathcal{L}(f, g, \pi_x) + \Omega(g)
   $$
   
   where $\mathcal{L}$ is loss function (such as mean squared error), $\Omega(g)$ is complexity penalty (encouraging sparse solutions)

4. **Extract feature weights**: Linear model coefficients represent vocabulary contribution to prediction

**Applications in Sentiment Analysis**:

- Identify words contributing most to positive/negative predictions (such as "excellent" → positive, "terrible" → negative)
- Reveal context patterns the model relies on (such as the negation effect of "not" in "not good")

**Limitations**:

- Neighborhood definition sensitivity: Perturbation strategy affects explanation quality
- High computational cost: Each sample requires thousands of model inferences
- Linear approximation assumption: Complex decision boundaries may not be characterized by linear models

### 2.4.4 SHAP and Game-theoretic Explanation

**SHAP Theoretical Foundation**:

Lundberg and Lee [2017] proposed **SHAP** (SHapley Additive exPlanations), based on **Shapley values** from game theory [Shapley, 1953]. Core idea:

> The contribution of feature $i$ is its **average marginal contribution** across all possible **feature coalitions**.

**Shapley Value Definition**:

For feature set $F = \{1, 2, \ldots, p\}$ and value function $v(S)$ (model output for feature subset $S$), the Shapley value of feature $i$ is:

$$
\phi_i = \sum_{S \subseteq F \backslash \{i\}} \frac{|S|! (|F| - |S| - 1)!}{|F|!} \left[ v(S \cup \{i\}) - v(S) \right]
$$

**SHAP Unified Framework**:

SHAP proves that the unique explanation method satisfying three axioms (local accuracy, missingness, consistency) is the Shapley value. SHAP values satisfy:

$$
f(x) = \phi_0 + \sum_{i=1}^{p} \phi_i
$$

meaning model output can be decomposed into the sum of feature contributions (additive interpretability).

**Optimization Algorithms for Deep Learning**:

- **DeepSHAP** [Lundberg & Lee, 2017]: Uses backpropagation to compute SHAP values, 100-1000× faster
- **GradientSHAP**: Combines Integrated Gradients with Shapley values
- **KernelSHAP**: Model-agnostic method applicable to arbitrary black-box models

**Applications in BERT Sentiment Analysis**:

- Quantifies precise contribution value (positive/negative) of each token to sentiment prediction
- Identifies roles of key sentiment words, negation words, and modifiers
- Reveals contextual interaction effects (such as sentiment reversal around "but")

**SHAP Advantages**:

- **Theoretical guarantee**: The unique attribution method satisfying fairness axioms
- **Global consistency**: SHAP values across all samples can be aggregated for global feature importance
- **Additive interpretability**: Contribution values can be directly added, aligning with human intuition

**Limitations**:

- Extremely high computational cost: Exact computation requires $O(2^p)$ model evaluations
- Approximation algorithms introduce error: Approximation quality of methods like DeepSHAP depends on reference distribution selection
- Adversarial example vulnerability: Input perturbations may cause drastic SHAP value changes [Slack et al., 2020]

### 2.4.5 Challenges and Debates in Interpretability

**The Dilemma of Evaluating Interpretability**:

Doshi-Velez and Kim [2017] point out that there is currently no widely accepted standard for evaluating interpretability. They propose a three-tier evaluation framework:

1. **Application-grounded Evaluation**: Have domain experts evaluate explanation quality in actual tasks
2. **Human-grounded Evaluation**: Design simplified tasks for non-experts to evaluate explanation comprehensibility
3. **Functionally-grounded Evaluation**: Define formal proxy metrics (such as sparsity, consistency)

**Inconsistency of Explanation Methods**:

Neely et al. [2021] found that different explanation methods (attention, LIME, SHAP, gradients) give important feature rankings with **correlation below 0.5** on the same model, raising questions about explanation credibility.

**Limitations of Attention Mechanisms**:

- **Multi-head redundancy**: Some attention heads learn similar patterns, not fully utilizing representational capacity
- **Questionable causality**: Attention weights show correlation, but not necessarily causality
- **Context dependency**: Attention patterns for the same word vary greatly across different contexts

**Future Directions for Trustworthy AI**:

Arrieta et al. [2020] in their survey point out future trends in explainable AI:

1. **Inherently Interpretable Models**: Design naturally transparent neural network architectures
2. **Causal Inference**: Beyond correlation, identify causal effects of features on predictions
3. **Counterfactual Explanations**: "If feature X is changed, how will the prediction change?"
4. **Adversarial Robustness**: Explanations should remain stable against input perturbations

---

## 2.5 Chapter Summary

This chapter systematically reviews the technical evolution in the SA field from traditional methods to modern deep learning, as well as the latest advances in model interpretability research. **Core conclusions** are summarized as follows:

### 2.5.1 Main Thread of Technical Evolution

1. **From Feature Engineering to Representation Learning**:
   - Traditional methods rely on manual feature engineering (TF-IDF, N-grams), with accuracy limited to 85-88%
   - Word embeddings (Word2Vec, GloVe) introduce distributed semantic representations, breaking the one-hot sparsity bottleneck
   - LSTM/BiLSTM captures sequential dependencies through recurrent structures, improving performance to 89-91%

2. **From Sequential Modeling to Parallel Modeling**:
   - Sequential computation in RNN/LSTM limits training speed and long-sequence modeling capability
   - Transformer's self-attention mechanism enables parallelization, reducing path length from O(n) to O(1)
   - Pre-training and fine-tuning paradigm (BERT) achieves SOTA on 11 NLP tasks, with SA accuracy breaking 93%

3. **From Black-box Models to Interpretable Models**:
   - Deep learning models (LSTM, BERT) are criticized as "black boxes" lacking decision transparency
   - Attention mechanisms provide an intrinsic interpretability window, though causality is debated
   - Post-hoc explanation methods like LIME and SHAP address black-box deficiencies, providing local and global attribution

### 2.5.2 Implications for This Study

Based on the literature review, the **methodological choices** of this research have solid theoretical foundations:

1. **Rationality of Model Selection**:
   - **SVM** represents the pinnacle of traditional machine learning, serving as a strong baseline
   - **BiLSTM** represents early deep learning paradigm, verifying recurrent structure performance in SA
   - **BERT** represents cutting-edge pre-trained large models, testing Transformer architecture advantages

2. **Complementarity of Interpretability Methods**:
   - **Attention Analysis** (model-specific): Reveals BERT's internal hierarchical feature extraction mechanism
   - **LIME** (local explanation): Identifies key words for individual sample predictions
   - **SHAP** (global explanation): Quantifies average contribution of all features, providing statistical significance

3. **Research Gaps and Contributions**:
   - **Gap 1**: Existing BERT interpretability research mostly focuses on single methods (such as only analyzing attention), lacking multi-method cross-validation
   - **Gap 2**: The SA field lacks systematic analysis of BERT attention's **hierarchical evolution mechanism** (shallow→middle→deep layers)
   - **Gap 3**: The deep reasons for BiLSTM's anomalous performance on IMDB dataset (underperforming SVM) have not been fully explored

### 2.5.3 Unresolved Questions

The literature review reveals the following open questions, which will be explored in subsequent chapters:

| Question | Current Status | This Research's Exploration Direction |
|----------|---------------|-------------------------------------|
| **BERT Attention Causality** | Controversy persists [Jain & Wallace, 2019] | Cross-validate attention with LIME/SHAP (§6.4) |
| **BiLSTM Performance Bottleneck** | Literature mostly assumes LSTM always outperforms traditional methods | Empirical analysis of BiLSTM failure reasons on IMDB dataset (§5.3) |
| **Quantifying Pre-training Value** | Lacks quantitative analysis | Compare performance difference between random initialization vs pre-trained weights (§5.2) |
| **Interpretability Method Consistency** | Neely et al. [2021] found correlation <0.5 | Compute inter-correlation coefficients of attention-LIME-SHAP (§6.4) |

### 2.5.4 Connection to Thesis Structure

This chapter's literature review lays the theoretical foundation for subsequent chapters:

- **→ Chapter 3**: Based on methodological progress in §2.1-§2.3, design comparative experiments for SVM, BiLSTM, and BERT models
- **→ Chapter 5**: Validate literature conclusions on BERT performance advantages from §2.3.2, quantifying improvement magnitude
- **→ Chapter 6**: Apply attention, LIME, and SHAP methods from §2.4 to deeply analyze BERT interpretability
- **→ Chapter 7**: Respond to unresolved questions from §2.5.3, proposing original contributions

---

## Chapter References

[Baccianella et al., 2010] Stefano Baccianella, Andrea Esuli, and Fabrizio Sebastiani. SentiWordNet 3.0: An Enhanced Lexical Resource for Sentiment Analysis and Opinion Mining. In LREC, volume 10, pages 2200–2204, 2010.

[Bengio et al., 1994] Yoshua Bengio, Patrice Simard, and Paolo Frasconi. Learning Long-term Dependencies with Gradient Descent is Difficult. IEEE Transactions on Neural Networks, 5(2):157–166, 1994.

[Bojanowski et al., 2017] Piotr Bojanowski, Edouard Grave, Armand Joulin, and Tomas Mikolov. Enriching Word Vectors with Subword Information. Transactions of the Association for Computational Linguistics, 5:135–146, 2017.

[Breiman, 2001] Leo Breiman. Random Forests. Machine Learning, 45(1):5–32, 2001.

[Fan et al., 2008] Rong-En Fan, Kai-Wei Chang, Cho-Jui Hsieh, Xiang-Rui Wang, and Chih-Jen Lin. LIBLINEAR: A Library for Large Linear Classification. Journal of Machine Learning Research, 9:1871–1874, 2008.

[Hu & Liu, 2004] Minqing Hu and Bing Liu. Mining and Summarizing Customer Reviews. In KDD, pages 168–177, 2004.

[Hutto & Gilbert, 2014] Clayton Hutto and Eric Gilbert. VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. In ICWSM, volume 8, pages 216–225, 2014.

[Jain & Wallace, 2019] Sarthak Jain and Byron C Wallace. Attention is not Explanation. In NAACL-HLT, pages 3543–3556, 2019.

[Lan et al., 2020] Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, and Radu Soricut. ALBERT: A Lite BERT for Self-supervised Learning of Language Representations. arXiv preprint arXiv:1909.11942, 2020.

[Liu et al., 2019] Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, and Veselin Stoyanov. RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv preprint arXiv:1907.11692, 2019.

[Loshchilov & Hutter, 2019] Ilya Loshchilov and Frank Hutter. Decoupled Weight Decay Regularization. In ICLR, 2019.

[Lundberg & Lee, 2017] Scott M Lundberg and Su-In Lee. A Unified Approach to Interpreting Model Predictions. In NeurIPS, volume 30, pages 4765–4774, 2017.

[Maas et al., 2011] Andrew L Maas, Raymond E Daly, Peter T Pham, Dan Huang, Andrew Y Ng, and Christopher Potts. Learning Word Vectors for Sentiment Analysis. In ACL-HLT, pages 142–150, 2011.

[Mikolov et al., 2013] Tomas Mikolov, Kai Chen, Greg S Corrado, and Jeffrey Dean. Efficient Estimation of Word Representations in Vector Space. arXiv preprint arXiv:1301.3781, 2013.

[Pang & Lee, 2004] Bo Pang and Lillian Lee. A Sentimental Education: Sentiment Analysis Using Subjectivity Summarization Based on Minimum Cuts. In ACL, pages 271–278, 2004.

[Pang & Lee, 2008] Bo Pang and Lillian Lee. Opinion Mining and Sentiment Analysis. Foundations and Trends in Information Retrieval, 2(1–2):1–135, 2008.

[Pang et al., 2002] Bo Pang, Lillian Lee, and Shivakumar Vaithyanathan. Thumbs up? Sentiment Classification Using Machine Learning Techniques. In EMNLP, pages 79–86, 2002.

[Pennington et al., 2014] Jeffrey Pennington, Richard Socher, and Christopher D Manning. GloVe: Global Vectors for Word Representation. In EMNLP, pages 1532–1543, 2014.

[Salton & Buckley, 1988] Gerard Salton and Christopher Buckley. Term-weighting Approaches in Automatic Text Retrieval. Information Processing & Management, 24(5):513–523, 1988.

[Sanh et al., 2019] Victor Sanh, Lysandre Debut, Julien Chaumond, and Thomas Wolf. DistilBERT, a Distilled Version of BERT: Smaller, Faster, Cheaper and Lighter. arXiv preprint arXiv:1910.01108, 2019.

[Schuster & Paliwal, 1997] Mike Schuster and Kuldip K Paliwal. Bidirectional Recurrent Neural Networks. IEEE Transactions on Signal Processing, 45(11):2673–2681, 1997.

[Shapley, 1953] Lloyd S Shapley. A Value for N-person Games. Contributions to the Theory of Games, 2(28):307–317, 1953.

[Slack et al., 2020] Dylan Slack, Sophie Hilgard, Emily Jia, Sameer Singh, and Himabindu Lakkaraju. Fooling LIME and SHAP: Adversarial Attacks on Post Hoc Explanation Methods. In AAAI/ACM AIES, pages 180–186, 2020.

[Socher et al., 2013] Richard Socher, Alex Perelygin, Jean Wu, Jason Chuang, Christopher D Manning, Andrew Y Ng, and Christopher Potts. Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank. In EMNLP, pages 1631–1642, 2013.

[Vaswani et al., 2017] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is All You Need. In NeurIPS, pages 5998–6008, 2017.
