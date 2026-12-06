# Assignment 13: Generative AI Essentials

**Student:** Tuzinde Mundende
**Program:** Willis College
**Notebook:** `Assignment13_Generative_AI_Essentials.ipynb` (Google Colab)

## Project overview

This project builds a small GPT-style text generator from scratch with TensorFlow / Keras. The model is a decoder-only transformer that reads text one character at a time and learns to predict the next character. It is trained on *Alice's Adventures in Wonderland* by Lewis Carroll, a public domain book from Project Gutenberg.

After training, the model:

- generates new text from a short seed (prompt),
- shows how temperature changes the output (safe and repetitive vs creative and noisy),
- powers a small content creation demo: a **Story Opener Generator** that drafts the first lines of a children's story in a classic storybook style.

## Dataset

| Item | Detail |
|---|---|
| Source | Project Gutenberg, eBook #11 (https://www.gutenberg.org/ebooks/11) |
| Licence | Public domain in Canada and the USA |
| Size after cleaning | 140,189 characters |
| Vocabulary | 38 characters (lowercase letters, digits, space, punctuation) |
| Split | 90% training, 10% validation (split by position, no overlap) |

Cleaning steps: remove the Project Gutenberg header and licence footer, lowercase the text, replace line breaks with spaces, remove rare symbols, and collapse extra spaces.

## Model

| Setting | Value |
|---|---|
| Type | Decoder-only transformer (mini GPT) |
| Tokenization | Character level |
| Context window | 100 characters |
| Embedding size | 128 |
| Transformer blocks | 2 |
| Attention heads | 4 per block, with a causal mask |
| Feed-forward size | 256 (GELU) |
| Parameters | 287,526 |
| Loss / optimizer | Sparse categorical cross-entropy / Adam (lr 0.001) |
| Training | Up to 15 epochs, early stopping, learning-rate reduction on plateau |

## Results

| Metric | Value |
|---|---|
| Best validation loss | 1.446 (epoch 13) |
| Validation perplexity | 4.24 |
| Validation next-character accuracy | 59.2% (training: 65.4%) |
| Training time (T4 GPU) | 2.2 minutes |

Charts produced by the notebook (saved in `outputs/`):

- `training_curves.png`: loss and accuracy per epoch
- `next_char_probabilities.png`: the model's top 10 guesses for the next character
- `quality_vs_diversity.png`: real-word rate vs unique-word ratio for each generated sample

## Repository structure

```
.
├── Assignment13_Generative_AI_Essentials.ipynb   # main notebook (all code in one cell)
├── README.md
├── Assignment13_Report_Tuzinde_Mundende.pdf     # 3-page report
└── outputs/                                      # created when the notebook runs
    ├── training_curves.png
    ├── next_char_probabilities.png
    ├── quality_vs_diversity.png
    ├── training_history.csv
    ├── temperature_samples.csv
    ├── story_openers.csv
    ├── quality_check.csv
    └── mini_gpt.weights.h5
```

## How to run

1. Open the notebook in Google Colab (click the file in this repository, then **Open in Colab**, or upload it at https://colab.research.google.com).
2. Go to **Runtime > Change runtime type** and choose **T4 GPU**. A CPU also works but is much slower (about 45 minutes).
3. Click **Run all**. The notebook downloads the book, trains the model, draws the charts and writes everything to the `outputs/` folder.
4. To try your own prompt, add a new cell after the run and call:

```python
print(generate("the white rabbit ran", length=200, temperature=0.7))
```

No setup is needed beyond Colab. TensorFlow, NumPy, pandas and Matplotlib are already installed there.

## Libraries

- TensorFlow / Keras: model building and training
- NumPy, pandas: data handling and results tables
- Matplotlib: training graphs and charts

## Limitations

- The model is very small and trained on one book, so the output copies the book's style and often makes up words. It is a learning project, not a production writing tool.
- Character-level tokens make the vocabulary tiny but the model has to learn spelling from scratch. Real GPT models use subword tokens and billions of parameters.
- Generated text should always be reviewed by a person before it is published.
