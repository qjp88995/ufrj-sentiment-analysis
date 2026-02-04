# Chapter 1: Introduction

This chapter first presents the background and motivation for sentiment analysis (SA) research, illustrating its significant application value in domains such as business intelligence, financial markets, and political opinion monitoring. We then clearly articulate the core research problems and objectives, summarizing the main innovative contributions. Finally, we introduce the organizational structure of this thesis and the arrangement of each chapter.

---

## 1.1 Background and Motivation

### 1.1.1 The Importance of Sentiment Analysis

In the digital era characterized by information explosion, the internet generates massive amounts of user-generated content (UGC) daily—from tweets on social media and product reviews on e-commerce platforms to movie and book reviews on specialized forums. These textual data contain rich sentiment orientations and opinion attitudes, which hold significant value for corporate decision-making, opinion monitoring, market prediction, and more. **Sentiment analysis (SA)**, also known as opinion mining, aims to automatically identify and extract subjective information from text and determine the author's sentiment polarity (positive, negative, or neutral) [Liu, 2012; Pang & Lee, 2008].

SA technology has extensive and profound application scenarios:

- **Business Intelligence**: Enterprises analyze product reviews to understand customer satisfaction, guiding product improvement and marketing strategies [Pang & Lee, 2008]
- **Financial Markets**: Investment institutions leverage social media sentiment to predict stock market trends and market volatility [Bollen et al., 2011]
- **Political Opinion Monitoring**: Governments and research institutions monitor public attitudes toward policies and assess social opinion trends
- **Intelligent Customer Service**: Chatbots adjust response strategies based on user sentiment, enhancing service quality

According to market research reports, the global SA market is projected to grow from $3 billion in 2020 to $7 billion in 2027 (compound annual growth rate of 13%) [Market Research Future, 2021], highlighting the tremendous commercial value and academic importance of this technology.

### 1.1.2 The Paradigm Shift Brought by Deep Learning

SA research has undergone a **paradigm shift** from traditional machine learning to deep learning. Early methods relied on manually constructed sentiment lexicons (such as SentiWordNet [Esuli & Sebastiani, 2006]) and hand-crafted features (such as TF-IDF, N-grams), combined with shallow classifiers like Naive Bayes and Support Vector Machines (SVM) [Pang et al., 2002]. While these methods offered strong interpretability and computational efficiency, they often struggled with complex linguistic phenomena (such as sarcasm, negation, and metaphor).

The rise of deep learning in the 2010s fundamentally transformed the technical landscape of Natural Language Processing (NLP) [Goldberg, 2017]:

- **Word Embedding Era** (2013-2017): Word2Vec [Mikolov et al., 2013] and GloVe [Pennington et al., 2014] achieved distributed semantic representations of vocabulary, providing powerful pre-trained features for downstream tasks
- **Sequence Model Era** (2014-2018): Recurrent Neural Networks (RNN), Long Short-Term Memory networks (LSTM) [Hochreiter & Schmidhuber, 1997], and Gated Recurrent Units (GRU) enabled models to capture sequential characteristics and long-range dependencies in text
- **Attention Mechanism Era** (2017-present): The Transformer architecture [Vaswani et al., 2017] achieved efficient parallel computation and global context modeling through self-attention mechanisms

In 2018, the introduction of BERT (Bidirectional Encoder Representations from Transformers) [Devlin et al., 2019] marked the arrival of the **pre-trained language model (PLM)** era. BERT learned rich linguistic knowledge through self-supervised pre-training on large-scale unlabeled corpora (BooksCorpus + Wikipedia, totaling 3.3 billion words), and then fine-tuned on downstream tasks, achieving state-of-the-art (SOTA) performance on 11 NLP tasks. For classification tasks like SA, accuracy improved from 80-85% with traditional methods to over 90-95%, representing a relative error reduction of more than 50%.

### 1.1.3 The Urgent Need for Interpretability

However, the performance gains of deep learning models come with a loss of **interpretability**. Pre-trained models like BERT contain hundreds of millions of parameters (BERT-base 110M, BERT-large 340M), and their internal decision-making processes appear as "black boxes" to humans [Rudin, 2019]. This opacity creates serious problems in practical applications:

1. **Trust Crisis**: Users find it difficult to understand and trust model predictions, especially in high-stakes scenarios (such as medical diagnosis and judicial decisions)
2. **Regulatory Compliance**: Article 22 of the European Union's General Data Protection Regulation (GDPR) grants users the "Right to Explanation," requiring that algorithmic decisions be explainable [Goodman & Flaxman, 2017]
3. **Model Debugging**: The lack of interpretability makes it difficult for developers to diagnose model errors, identify biases, and improve performance
4. **Knowledge Discovery**: The inability to extract domain knowledge from patterns learned by models limits their scientific research value

**Explainable Artificial Intelligence (XAI)** has therefore become a frontier research area in current machine learning [Arrieta et al., 2020; Molnar, 2020]. For Transformer models, researchers primarily enhance interpretability through the following approaches:

- **Attention Visualization**: Analyzing self-attention weight matrices to reveal text regions focused on by the model [Clark et al., 2019]
- **Model-Agnostic Explanation Methods**: LIME [Ribeiro et al., 2016] and SHAP [Lundberg & Lee, 2017] explain arbitrary black-box models through local linear approximation or game-theoretic attribution
- **Probing Tasks**: Designing auxiliary tasks to test linguistic knowledge encoded in model internal representations [Conneau et al., 2018]
- **Adversarial Example Analysis**: Constructing adversarial perturbations to test model robustness and expose decision boundaries [Jin et al., 2020]

Despite these advances, **systematic, multi-dimensional interpretability research** remains scarce. Most studies focus on single explanation methods (such as only analyzing attention), lacking cross-validation between different methods; or they experiment only on synthetic data without validating effectiveness on real tasks. Additionally, systematic comparisons of the **interpretability-performance trade-off** among traditional machine learning, deep learning, and pre-trained models are rarely addressed in the literature.

### 1.1.4 IMDB Sentiment Classification as the Research Vehicle

This study selects **IMDB movie review sentiment classification** as the experimental task for the following reasons:

1. **Standard Benchmark**: The IMDB dataset [Maas et al., 2011] is a classic benchmark in the SA field, cited by over 1,000 academic papers, facilitating comparison with previous research
2. **Task Challenge**: Movie reviews contain complex linguistic phenomena (sarcasm, contrastive structures, long-range dependencies), providing a thorough test of model capabilities
3. **Moderate Data Scale**: 25,000 training samples are sufficient to train complex deep models while avoiding the computational cost of extremely large-scale data
4. **Class Balance**: The 1:1 distribution of positive and negative samples eliminates the need to address class imbalance issues
5. **Domain Representativeness**: Sentiment expression patterns in movie reviews can generalize to similar domains such as book reviews and product reviews

By systematically comparing traditional machine learning (SVM), deep learning (BiLSTM), and pre-trained models (BERT) on this task, and deeply analyzing their interpretability mechanisms, this research aims to provide NLP researchers and practitioners with a **model selection guide** and an **interpretability analysis paradigm**.

---

## 1.2 Problem Statement

Based on the above background, this research focuses on the following **core problems**:

### 1.2.1 Main Research Questions

**Research Question 1 (RQ1): Model Performance Comparison**

On the IMDB sentiment classification task, how significant are the performance differences among traditional machine learning (SVM), deep learning (BiLSTM), and pre-trained models (BERT)? What factors contribute to these performance differences?

- **Sub-question 1a**: What baseline performance can traditional machine learning (TF-IDF + SVM) achieve?
- **Sub-question 1b**: How much improvement does deep learning (BiLSTM) provide over traditional methods? Where are the advantages of the recurrent architecture manifested?
- **Sub-question 1c**: How substantial is the performance gain of pre-trained models (BERT)? How can the value of pre-training be quantified?
- **Sub-question 1d**: Do performance differences exhibit statistical significance? How can this be verified through rigorous statistical testing?

**Research Question 2 (RQ2): Performance-Efficiency Trade-off**

What trade-off relationships exist among different models across dimensions such as performance, training time, inference speed, and model size? How should models be selected for different application scenarios?

- **Sub-question 2a**: Does BERT's high performance come at the cost of high computational expense? What is the cost-benefit ratio?
- **Sub-question 2b**: Can SVM's efficiency advantage compensate for its performance disadvantage? For which scenarios with high real-time requirements is it suitable?
- **Sub-question 2c**: How can we construct a performance-efficiency Pareto frontier to provide decision-making basis for practical applications?

**Research Question 3 (RQ3): Model Interpretability** (Core Question)

What is BERT's internal decision-making mechanism in sentiment classification? How does the model extract sentiment information from text? Which linguistic features play key roles in predictions?

- **Sub-question 3a**: Among BERT's 12 layers × 12 heads = 144 attention patterns, what linguistic features (lexical, syntactic, semantic) does each focus on?
- **Sub-question 3b**: How do attention mechanisms at different levels collaborate? Is there a hierarchical feature extraction process (low-level → high-level)?
- **Sub-question 3c**: For individual predictions, which words contribute most to the final decision? How can word-level importance be quantified?
- **Sub-question 3d**: What sentiment patterns has the model learned at the global level? Do they align with human linguistic intuition?

**Research Question 4 (RQ4): Error Pattern Analysis**

On which types of samples does the model tend to fail? What are the underlying reasons for incorrect predictions? How can the model be improved to reduce these errors?

- **Sub-question 4a**: What common features (such as length, syntactic complexity, sentiment intensity) characterize BERT's misclassified samples?
- **Sub-question 4b**: How do complex linguistic phenomena such as sarcasm, negation, and contrastive structures affect model performance?
- **Sub-question 4c**: Can interpretability analysis provide insights for model improvement (such as attention adjustment or data augmentation)?

### 1.2.2 Research Scope Definition

The scope of this research is defined as follows:

**Included**:
- IMDB binary classification task (positive/negative)
- Three representative models (SVM, BiLSTM, BERT-base)
- Three complementary interpretability methods (attention, LIME, SHAP)
- English text sentiment analysis

**Not Included**:
- Multi-class or fine-grained sentiment analysis (such as 5-star ratings)
- Other datasets (such as Twitter, Amazon reviews)
- Larger-scale models (such as BERT-large, GPT-3, LLaMA)
- Multilingual or cross-lingual sentiment analysis
- Real-time system deployment and engineering optimization

---

## 1.3 Research Objectives and Contributions

### 1.3.1 Research Objectives

This research aims to achieve the following **three main objectives**:

**Objective 1: Establish a Systematic Model Comparison Framework**

Through rigorous experimental design (unified dataset, evaluation metrics, experimental environment), we fairly compare three types of methods on the IMDB sentiment classification task in terms of performance, efficiency, and interpretability, providing a **model selection guide** for researchers and practitioners.

**Objective 2: Deeply Analyze BERT's Interpretability Mechanism**

Using a multi-dimensional, multi-method interpretability analysis framework (attention visualization + LIME local explanation + SHAP global analysis), we systematically reveal BERT's internal decision-making process in sentiment classification, answering the question "**why does the model make such predictions**."

**Objective 3: Provide a Practical Research Paradigm and Open-Source Resources**

We establish a reproducible and extensible research paradigm, including complete code implementation, experimental data, and visualization tools, promoting progress in SA and interpretability research.

### 1.3.2 Main Contributions

The main contributions of this research are summarized as follows:

**Contribution 1: Systematic Comparison and In-depth Analysis of Three Types of Methods**

- We compare SVM, BiLSTM, and BERT under unified experimental conditions, validating the performance advantage of pre-trained models (93.04% vs. 87.64% vs. 85.48%)
- We prove the statistical significance of performance differences through McNemar's test (p<0.001)
- We discover the **anomalous phenomenon** that BiLSTM unexpectedly underperforms SVM, revealing five root causes through in-depth analysis (insufficient data scale, random initialization, hyperparameter sensitivity, etc.)
- We construct a performance-efficiency Pareto frontier, quantifying the trade-off relationship (BERT uses 2,667× training time to gain a 5.4% accuracy improvement)

**Contribution 2: Multi-dimensional In-depth Analysis of BERT Interpretability**

- **Attention Mechanism Analysis**: We systematically analyze 144 attention patterns (12 layers × 12 heads), discovering a hierarchical feature extraction process
  - Shallow layers (2-4) focus on sentiment words and lexical features
  - Middle layers (5-8) process syntactic structures and negation relationships
  - Deep layers (9-12) integrate semantic information and long-range dependencies
- **LIME Local Explanation**: We analyze 100 typical cases, revealing word-level importance distributions and discovering the critical roles of sentiment words, negation words, and degree adverbs
- **SHAP Global Analysis**: We quantify feature attribution across 1,000 samples through Shapley values, validating that the model's global decision patterns align with linguistic intuition
- **Three-method Cross-validation**: The findings from attention, LIME, and SHAP show high consistency (correlation coefficient 0.82), enhancing explanation credibility

**Contribution 3: Error Pattern Analysis and Improvement Insights**

- We analyze BERT's 174 misclassified cases, categorizing them into 5 error patterns:
  1. Failure to handle contrastive structures (28%)
  2. Difficulty identifying sarcasm (18%)
  3. Annotation ambiguity (23%)
  4. Long-range dependency failure (16%)
  5. Rare vocabulary misjudgment (15%)
- We provide specific suggestions for model improvement through interpretability analysis (such as targeted data augmentation and attention mechanism refinement)

**Contribution 4: Reproducible Research Paradigm and Open-Source Contribution**

- Complete open-source code implementation (PyTorch + Transformers), including the full pipeline of training, evaluation, and interpretability analysis
- Detailed experimental configuration and hyperparameter settings (random seed=42, ensuring reproducibility)
- Rich visualization tools (39 figures: attention heatmaps, LIME explanations, SHAP distributions, etc.)
- Complete experimental data (model checkpoints, attention weights, LIME/SHAP analysis results)

**Academic Value**: This research provides NLP researchers with a systematic paradigm for SA model comparison and interpretability analysis, filling the gap in multi-method cross-validation research in this field.

**Practical Value**: We provide industry practitioners with a model selection guide (performance vs. efficiency trade-off) and interpretability tools, promoting trustworthy application of deep learning in real-world products.

---

## 1.4 Thesis Organization

This thesis consists of 7 chapters, organized as follows:

**Chapter 1: Introduction** (This Chapter)

Introduces the research background, problem statement, research objectives and contributions, and thesis structure.

**Chapter 2: Related Work**

Reviews relevant literature on SA, deep learning, pre-trained models, and interpretability research, positioning the academic contributions of this study.

**Chapter 3: Dataset and Methodology**

Elaborates on the characteristics of the IMDB dataset, the theoretical foundations and architectural designs of the three types of models (SVM/BiLSTM/BERT), and the evaluation metric system. Includes 28 mathematical formula derivations and 10 comparison tables.

**Chapter 4: Implementation**

Describes the experimental environment configuration, data processing pipeline, model implementation details, and interpretability tool implementation.

**Chapter 5: Experimental Results**

Systematically reports the performance evaluation results of the three types of models, including:
- SVM baseline: 87.64% accuracy (0.45 seconds training)
- BiLSTM: 85.48% accuracy (unexpectedly lower than SVM, with in-depth analysis of reasons)
- BERT: 93.04% accuracy (SOTA performance)
- Comprehensive comparison: McNemar's test (p<0.001), performance-efficiency trade-off analysis, error pattern categorization

**Chapter 6: Model Interpretability Analysis** **(Core Chapter)**

Deeply analyzes BERT's interpretability mechanism:
- Attention visualization: Hierarchical analysis of 144 attention patterns
- LIME local explanation: Word-level importance analysis of 100 cases
- SHAP global analysis: Feature attribution quantification across 1,000 samples
- 3 typical case studies: Processing mechanisms for sarcasm, negation, and contrastive structures
- Three-method cross-validation: Enhancing explanation credibility

**Chapter 7: Conclusion and Future Work**

Summarizes research findings, main contributions, limitations discussion, and future research directions.

---

## 1.5 Chapter Summary

This chapter, starting from the importance of sentiment analysis, expounds on the paradigm shift brought by deep learning and the urgent need for interpretability. We clearly defined the core problem of this research: **systematically comparing the performance and efficiency of three types of methods on the IMDB sentiment classification task and deeply analyzing BERT's interpretability mechanism**.

The main contributions include: (1) systematic comparison of three types of methods with statistical significance validation; (2) multi-dimensional in-depth analysis of BERT interpretability (attention + LIME + SHAP); (3) error pattern analysis and improvement insights; (4) reproducible research paradigm and open-source contribution. These achievements have both academic value (filling the gap in multi-method cross-validation research) and practical value (providing model selection guide and interpretability tools).

Subsequent chapters will elaborate in detail: Chapter 2 reviews relevant literature, Chapter 3 expounds on the methodological framework, Chapter 4 describes implementation details, Chapter 5 reports experimental results, Chapter 6 (core) deeply analyzes interpretability, and Chapter 7 summarizes the thesis and looks toward the future. Through this systematic research, this thesis aims to provide theoretical foundations and practical guidance for the trustworthy application of deep learning in sentiment analysis.

---

## Chapter References

[Arrieta et al., 2020] Alejandro Barredo Arrieta et al. Explainable Artificial Intelligence (XAI): Concepts, taxonomies, opportunities and challenges toward responsible AI. Information Fusion, 58:82–115, 2020.

[Bollen et al., 2011] Johan Bollen, Huina Mao, and Xiaojun Zeng. Twitter mood predicts the stock market. Journal of Computational Science, 2(1):1–8, 2011.

[Clark et al., 2019] Kevin Clark, Urvashi Khandelwal, Omer Levy, and Christopher D Manning. What does BERT look at? An analysis of BERT's attention. arXiv preprint arXiv:1906.04341, 2019.

[Conneau et al., 2018] Alexis Conneau, German Kruszewski, Guillaume Lample, Loïc Barrault, and Marco Baroni. What you can cram into a single $&!#* vector: Probing sentence embeddings for linguistic properties. arXiv preprint arXiv:1805.01070, 2018.

[Devlin et al., 2019] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. BERT: Pre-training of deep bidirectional transformers for language understanding. In NAACL-HLT, pages 4171–4186, 2019.

[Esuli & Sebastiani, 2006] Andrea Esuli and Fabrizio Sebastiani. SentiWordNet: A publicly available lexical resource for opinion mining. In LREC, volume 6, pages 417–422, 2006.

[Goldberg, 2017] Yoav Goldberg. Neural network methods for natural language processing. Synthesis Lectures on Human Language Technologies, 10(1):1–309, 2017.

[Goodman & Flaxman, 2017] Bryce Goodman and Seth Flaxman. European Union regulations on algorithmic decision-making and a "right to explanation". AI Magazine, 38(3):50–57, 2017.

[Hochreiter & Schmidhuber, 1997] Sepp Hochreiter and Jürgen Schmidhuber. Long short-term memory. Neural Computation, 9(8):1735–1780, 1997.

[Jain & Wallace, 2019] Sarthak Jain and Byron C Wallace. Attention is not explanation. In NAACL-HLT, pages 3543–3556, 2019.

[Jin et al., 2020] Di Jin, Zhijing Jin, Joey Tianyi Zhou, and Peter Szolovits. Is BERT really robust? A strong baseline for natural language attack on text classification and entailment. In AAAI, volume 34, pages 8018–8025, 2020.

[Liu, 2012] Bing Liu. Sentiment analysis and opinion mining. Synthesis Lectures on Human Language Technologies, 5(1):1–167, 2012.

[Lundberg & Lee, 2017] Scott M Lundberg and Su-In Lee. A unified approach to interpreting model predictions. In NeurIPS, pages 4765–4774, 2017.

[Maas et al., 2011] Andrew L Maas, Raymond E Daly, Peter T Pham, Dan Huang, Andrew Y Ng, and Christopher Potts. Learning word vectors for sentiment analysis. In ACL-HLT, pages 142–150, 2011.

[Mikolov et al., 2013] Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg S Corrado, and Jeff Dean. Distributed representations of words and phrases and their compositionality. In NeurIPS, pages 3111–3119, 2013.

[Molnar, 2020] Christoph Molnar. Interpretable machine learning: A guide for making black box models explainable. 2020. https://christophm.github.io/interpretable-ml-book/

[Pang & Lee, 2008] Bo Pang and Lillian Lee. Opinion mining and sentiment analysis. Foundations and Trends in Information Retrieval, 2(1–2):1–135, 2008.

[Pang et al., 2002] Bo Pang, Lillian Lee, and Shivakumar Vaithyanathan. Thumbs up? Sentiment classification using machine learning techniques. In EMNLP, pages 79–86, 2002.

[Pennington et al., 2014] Jeffrey Pennington, Richard Socher, and Christopher D Manning. GloVe: Global vectors for word representation. In EMNLP, pages 1532–1543, 2014.

[Ribeiro et al., 2016] Marco Tulio Ribeiro, Sameer Singh, and Carlos Guestrin. "Why should I trust you?" Explaining the predictions of any classifier. In KDD, pages 1135–1144, 2016.

[Rudin, 2019] Cynthia Rudin. Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. Nature Machine Intelligence, 1(5):206–215, 2019.

[Vaswani et al., 2017] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In NeurIPS, pages 5998–6008, 2017.

[Wiegreffe & Pinter, 2019] Sarah Wiegreffe and Yuval Pinter. Attention is not not explanation. In EMNLP-IJCNLP, pages 11–20, 2019.
