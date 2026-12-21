# Optimizing Sentence Similarity Analysis in Medical Texts with Transformer Models

This project benchmarks pre-trained Transformer sentence embeddings and classical lexical baselines for semantic sentence similarity on biomedical texts using the **BIOSSES** dataset. Implemented in `DS_TEST.ipynb` (PyTorch, Hugging Face Transformers, Sentence Transformers, NLTK, and scikit-learn), the pipeline uses a custom scikit-learn estimator with 5-fold `GridSearchCV` to identify the best model and similarity metric pair.

## Key Results

Evaluated on the normalized **BIOSSES** dataset (`norm_score = score / 4.0`, scaled to `[0.0, 1.0]`) using 5-fold `GridSearchCV` with a vector cosine similarity scorer (`cosine_scorer`):

| Approach | Best Configuration | 5-Fold Mean Score |
| :--- | :--- | :---: |
| **Transformer Embedding** | `sentence-transformers/all-distilroberta-v1` + **Cosine Similarity** | **0.9676** (`0.967624`) |
| **Non-Model Lexical Baseline** | Q-gram (`q=2`) & WordNet (`measure='path'`) | **0.6923** (`0.692270`) |

- **Improvement over lexical baseline:** `+0.2754` (`+39.8%`) cosine alignment score.
- **Selected production configuration:** `sentence-transformers/all-distilroberta-v1` with PyTorch cosine similarity.

## Methods Implemented

### 1. Transformer Embedding Models Evaluated
- `sentence-transformers/all-mpnet-base-v2`
- `sentence-transformers/all-MiniLM-L6-v2`
- `sentence-transformers/all-distilroberta-v1`

Embeddings are computed on GPU (`torch.device("cuda")`). The `compute_embeddings` helper supports both `sentence-transformers` models (via `.encode(..., convert_to_tensor=True)`) and standard Hugging Face models (`AutoTokenizer` + `AutoModel`, truncated to `max_length=512`, mean-pooled over the last hidden state under `torch.no_grad()`).

### 2. Embedding-Based Similarity Metrics (5)
1. **Cosine Similarity** — `torch.nn.functional.cosine_similarity` between sentence embeddings.
2. **Euclidean Similarity** — L2 distance (`torch.norm(..., p=2)`) mapped to `(0, 1]` via $\text{sim} = \frac{1}{1 + d}$.
3. **Manhattan Similarity** — L1 distance (`torch.sum(torch.abs(...))`) mapped to `(0, 1]` via $\text{sim} = \frac{1}{1 + d}$.
4. **Pearson Correlation Similarity** — `torch.corrcoef` transformed to `[0, 1]` via the Half-Shift method: $\text{sim} = \frac{r + 1}{2}$ (preserving directionality).
5. **Jaccard Similarity** — Binarizes embeddings using threshold `0.00`, then computes intersection over union via `torch.logical_and` / `torch.logical_or`.

*(Alternative distance-to-similarity mappings considered in the notebook include exponential decay $e^{-d}$ and sigmoid $\frac{1}{1 + e^{-d}}$; $\frac{1}{1 + d}$ was selected for bounded range, symmetry, and direct interpretability.)*

### 3. Non-Model / Lexical Baselines (2)
1. **Q-gram Similarity** — Tokenized n-gram overlap (`nltk.word_tokenize` + `nltk.util.ngrams`, default `q=2`) computed as $\frac{\vert{}A \cap B\vert{}}{\vert{}A \cup B\vert{}}$.
2. **WordNet Semantic Similarity** — Average pairwise synset similarity across matching parts of speech using NLTK WordNet (`path` and `wup` Wu-Palmer measures).

### Sample Sanity-Check Outputs (Notebook Tests)
- `"I had a bad day"` vs. `"Everything was terrible today"` (`all-MiniLM-L6-v2`):
  - Half-Shift Pearson similarity: `0.8280`
  - Thresholded Jaccard similarity: `0.5560`
- `"Dogs are great pets."` vs. `"Cats are good animals."` (WordNet):
  - `path` similarity: `0.2242`
  - `wup` similarity: `0.3938`

## Dataset

Uses the **BIOSSES** biomedical semantic similarity benchmark loaded via Hugging Face `datasets`:
- Each sentence pair is rated by 5 domain experts; the dataset provides the mean rating (`score`, range `0–4`), normalized to `0.0–1.0` (`norm_score = score / 4.0`).
- Loaded via `load_dataset("biosses")` (uses the single full `train` split provided by the dataset).

**Reference:**
Soğancıoğlu, Gizem, Hakime Öztürk, and Arzucan Özgür. *"BIOSSES: a semantic sentence similarity estimation system for the biomedical domain."* Bioinformatics 33.14 (2017): i49–i58.

## Project Structure & Workflow

1. **Embedding & Metric Functions:** GPU-accelerated functions for all 5 embedding metrics plus lexical Q-gram and WordNet functions.
2. **Custom Estimators:** `SimilarityEstimator` and `SimilarityEstimatorNonModel` extending scikit-learn's `BaseEstimator` and `TransformerMixin`.
3. **Hyperparameter Search:** 5-fold `GridSearchCV` over model/metric grids (and `q`/`measure` for non-model baselines) scored with `cosine_scorer`.
4. **Final Selection:** Wraps the top-performing model (`all-distilroberta-v1`) and cosine similarity metric.

## Setup & Usage

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (for current `torch.device("cuda")` setting in `DS_TEST.ipynb`)

### Install Dependencies
```bash
pip install torch sentence-transformers transformers scikit-learn datasets pandas numpy nltk scipy

```

### Download NLTK Data

```python
import nltk
nltk.download("punkt")
nltk.download("wordnet")

```

### Run the Notebook

Open `DS_TEST.ipynb` in Jupyter Notebook / JupyterLab or Google Colab (with a GPU runtime enabled) and execute cells sequentially to reproduce the dataset loading, metric evaluations, and 5-fold grid search results.

## Known Limitations & Future Improvements

* **Evaluation metric alignment:** The notebook references Pearson correlation (`r`) as the standard BIOSSES evaluation guideline (Evans, 1996), while the implemented `GridSearchCV` scorer evaluates vector cosine similarity between predicted and target score vectors. Adding **Pearson** and **Spearman** correlation scorers alongside cosine similarity will provide stricter rank- and variance-sensitive benchmarking (since cosine similarity on non-negative vectors tends to compress near `1.0`).
* **Model caching & batching:** `compute_embeddings` currently reloads models per sentence pair; caching loaded models globally and encoding sentence pairs in batches would substantially speed up `GridSearchCV` runs.
* **Device fallback & logging:** Adding `torch.device("cuda" if torch.cuda.is_available() else "cpu")` enables CPU execution, and printing `abs(grid_search.best_score_)` is unnecessary once the custom scorer returns positive values directly.
* **Completing the final wrapper:** Finish the `compute_similarity(s1, s2)` inference function at the end of `DS_TEST.ipynb` with `all-distilroberta-v1` and export it as a standalone Python module or lightweight API.
