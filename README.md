# Optimizing Sentence Similarity Analysis in Medical Texts with Transformer Models

This project benchmarks pre-trained Transformer sentence embeddings and classical lexical baselines for semantic sentence similarity on biomedical texts using the **BIOSSES** dataset. Implemented in `DS_TEST.ipynb` (PyTorch, Hugging Face Transformers, Sentence Transformers, NLTK, and scikit-learn), the pipeline uses custom scikit-learn estimators with 5-fold `GridSearchCV` to identify the best model and similarity metric pair.

## Key Results

Evaluated on the normalized **BIOSSES** dataset (`100` sentence pairs, `norm_score = score / 4.0`, scaled to `[0.0, 1.0]`) using 5-fold `GridSearchCV` with a vector cosine similarity scorer (`cosine_scorer`):

| Approach | Best Configuration | 5-Fold Mean Score |
| :--- | :--- | :---: |
| **Transformer Embedding** | `sentence-transformers/all-distilroberta-v1` + **Cosine Similarity** | **0.9676** (`0.967624`) |
| **Non-Model Lexical Baseline** | Q-gram (`q=2`) & WordNet (`measure='wup'`) | **0.9115** (`0.911522`) |

- **Improvement over lexical baseline:** `+0.0561` (`+6.2%`) cosine alignment score.
- **Final selected configuration:** `sentence-transformers/all-distilroberta-v1` with PyTorch `cosine_similarity`, exposed via `compute_similarity(s1, s2)`.

### Final `compute_similarity(s1, s2)` Outputs
- `"I had a bad day"` vs. `"I had so much fun"` → **`0.3166`** (`0.316612`)
- `"I had a bad day"` vs. `"Everything was terrible today"` → **`0.4786`** (`0.478561`)

## Methods Implemented

### 1. Transformer Embedding Models Evaluated
- `sentence-transformers/all-mpnet-base-v2`
- `sentence-transformers/all-MiniLM-L6-v2`
- `sentence-transformers/all-distilroberta-v1`

Embeddings run on GPU when available and fall back to CPU automatically (`torch.device("cuda" if torch.cuda.is_available() else "cpu")`), with loaded models and tokenizers cached in `_MODEL_CACHE` / `_TOKENIZER_CACHE` per `(model_name, device)`. The `compute_embeddings` helper supports both `sentence-transformers` models (via `.encode(..., convert_to_tensor=True, device=str(device))`) and standard Hugging Face models (`AutoTokenizer` + `AutoModel`, truncated to `max_length=512`, attention-mask-weighted mean pooling over `last_hidden_state` under `torch.no_grad()`).

### 2. Embedding-Based Similarity Metrics (5)
1. **Cosine Similarity** — `torch.nn.functional.cosine_similarity` between sentence embeddings.
2. **Euclidean Similarity** — L2 distance (`torch.norm(..., p=2)`) mapped to `(0, 1]` via $\text{sim} = \frac{1}{1 + d}$.
3. **Manhattan Similarity** — L1 distance (`torch.sum(torch.abs(...))`) mapped to `(0, 1]` via $\text{sim} = \frac{1}{1 + d}$.
4. **Pearson Correlation Similarity** — `torch.corrcoef` transformed to `[0, 1]` via the Half-Shift method: $\text{sim} = \frac{r + 1}{2}$ (preserving directionality).
5. **Jaccard Similarity** — Binarizes embeddings using threshold `0.00`, then computes intersection over union via `torch.logical_and` / `torch.logical_or` (returning `0.0` if the union is empty).

*(Alternative distance-to-similarity mappings considered in the notebook include exponential decay $e^{-d}$ and sigmoid $\frac{1}{1 + e^{-d}}$; $\frac{1}{1 + d}$ was selected for bounded range, symmetry, and direct interpretability.)*

### 3. Non-Model / Lexical Baselines (2)
1. **Q-gram / Word N-gram Similarity** — Tokenized word n-gram Jaccard overlap (`nltk.word_tokenize` + `nltk.util.ngrams`, default `q=2`) computed as $\frac{\vert{}A \cap B\vert{}}{\vert{}A \cup B\vert{}}$, returning `0.0` if the union is empty.
2. **WordNet Semantic Similarity** — Average pairwise synset similarity across matching parts of speech using NLTK WordNet (`path` and `wup` Wu-Palmer measures; raises `ValueError` for unsupported measures).

During lexical grid search, Q-gram and WordNet scores are averaged equally via `compute_non_model_similarity`.

### Sample Sanity-Check Outputs (Notebook Tests)
- `"I had a bad day"` vs. `"Everything was terrible today"` (`all-MiniLM-L6-v2`):
  - Half-Shift Pearson similarity: `0.8280`
  - Thresholded Jaccard similarity: `0.5560`
- `"Dogs are great pets."` vs. `"Cats are good animals."` (WordNet):
  - `path` similarity: `0.2242`
  - `wup` similarity: `0.3938`

## Dataset

Uses the **BIOSSES** biomedical semantic similarity benchmark loaded via Hugging Face `datasets`:
- Each sentence pair is rated by 5 domain experts; the dataset provides the mean rating (`score`, range `0.0–4.0`, std `1.18`), normalized to `0.0–1.0` (`norm_score = score / 4.0`, std `0.29`).
- Contains **100** sentence pairs (`93` unique `sentence1`, `98` unique `sentence2`, `20` distinct score values).
- Loaded via `load_dataset("tabilab/biosses")` (uses the single full `train` split provided by the dataset; the legacy un-namespaced `"biosses"` ID was renamed on Hugging Face).

**Reference:**
Soğancıoğlu, Gizem, Hakime Öztürk, and Arzucan Özgür. *"BIOSSES: a semantic sentence similarity estimation system for the biomedical domain."* Bioinformatics 33.14 (2017): i49–i58.

## Project Structure & Workflow

1. **Embedding & Metric Functions:** Cached, GPU/CPU-aware functions for all 5 embedding metrics plus lexical word n-gram (Q-gram) and WordNet functions.
2. **Custom Estimators:** `SimilarityEstimator` and `SimilarityEstimatorNonModel` extending scikit-learn's `BaseEstimator` and `TransformerMixin`.
3. **Hyperparameter Search:** Separate 5-fold `GridSearchCV` runs (`grid_search_model` and `grid_search_lexical`) scored with `cosine_scorer` (aliasing scikit-learn's function as `sklearn_cosine_similarity` to avoid shadowing PyTorch's `cosine_similarity`).
4. **Final Selection:** Exposes `compute_similarity(s1, s2)` wrapping `all-distilroberta-v1` with PyTorch `cosine_similarity`, verified on opposite vs. semantically similar sentences.

## Setup & Usage

### Prerequisites
- Python 3.8+
- CUDA-capable GPU optional (automatically falls back to CPU; executed end-to-end on a Google Colab T4 GPU)

### Install Dependencies
```bash
pip install torch sentence-transformers transformers scikit-learn datasets pandas numpy nltk

```

### Download NLTK Data

```python
import nltk
nltk.download("punkt_tab")
nltk.download("wordnet")

```

### Run the Notebook

Open `DS_TEST.ipynb` in Jupyter Notebook / JupyterLab or Google Colab (T4 GPU recommended, CPU supported) and execute cells sequentially to reproduce the dataset loading, metric evaluations, 5-fold grid search results, and final `compute_similarity` checks.

## Known Limitations & Future Improvements

* **Evaluation metric alignment:** The notebook references Pearson correlation (`r`) as the standard BIOSSES evaluation guideline (Evans, 1996), while `GridSearchCV` evaluates vector cosine similarity between predicted and target score vectors. Because cosine similarity compresses non-negative vectors upward (contributing to the `0.9115` lexical baseline with `wup`), adding **Pearson** and **Spearman** correlation scorers will provide stricter rank- and variance-sensitive benchmarking.
* **Batch encoding:** Model/tokenizer caching is implemented via `_MODEL_CACHE` and `_TOKENIZER_CACHE`; encoding all sentence pairs in batches rather than pair-by-pair would further speed up runs on larger datasets.
* **Lexical combination weighting:** `compute_non_model_similarity` averages word n-gram (Q-gram) and WordNet scores equally; evaluating weighted combinations or rank metrics can clarify their individual contributions.
* **Deployment wrapper:** Export `compute_similarity(s1, s2)` as a standalone Python module or lightweight API if integrating into an application.
