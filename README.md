# 💬 Arabic Sentiment Analysis

Sentiment classification (**Mixed, Negative, Positive**) of Arabic reviews with classical ML, deep learning and a fine-tuned Arabic transformer,
tested on **Jordanian-dialect tweets**, with a Streamlit app (single text with word-level explanations, and batch CSV scoring).

## Highlights
- **Best model:** TF-IDF + Logistic Regression, **62.0% test accuracy** and **61.7% macro-F1** on 800 unseen reviews
- Four models compared on the same split: TF-IDF + Logistic Regression, BiLSTM, BiGRU, MARBERTv2 (fine-tuned)
- **Dialect test:** accuracy on Jordanian tweets (AJGT) versus in-domain reviews, see the table below
- Data audit: 0 duplicate and 0 conflicting-label reviews found and removed before splitting
- Cleaning keeps negation words and emojis; the common "remove Arabic stop-words" step is deliberately **not** used because it deletes negation (لا، لم، لن، ما)

## Results (test set, 800 reviews)
| Model | Val macro-F1 | Test accuracy | Test macro-F1 | F1 Mixed | F1 Negative | F1 Positive |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 65.5% | 62.0% | 61.7% | 50.2% | 67.3% | 67.5% |
| BiLSTM | 65.1% | 62.0% | 61.9% | 54.2% | 66.0% | 65.6% |
| BiGRU | 62.4% | 59.2% | 59.3% | 55.0% | 63.5% | 59.5% |
| MARBERTv2 (fine-tuned) | 59.3% | 60.1% | 58.9% | 42.6% | 67.2% | 66.9% |

Model selection used the **validation** set; the test set was used once for these numbers. The transformer was fine-tuned on 2,000 of the 6,398 training reviews to keep Colab time reasonable.

![Model comparison](reports/model_comparison.png)
![Confusion matrices](reports/confusion_matrices.png)

## Dialect test: reviews vs Jordanian tweets
Models were trained on reviews only. AJGT (1,800 tweets, Positive/Negative) measures transfer to dialect, comparing P(Positive) with P(Negative).

| Model | Reviews accuracy (Pos vs Neg) | AJGT accuracy | Drop (points) | AJGT macro-F1 | Tweets the model would call Mixed |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 84.2% | 65.3% | 18.9 | 0.647 | 20.4% |
| BiLSTM | 79.2% | 59.0% | 20.2 | 0.581 | 12.7% |
| BiGRU | 75.8% | 64.7% | 11.1 | 0.647 | 19.6% |
| MARBERTv2 (fine-tuned) | 82.2% | 84.7% | -2.5 | 0.847 | 3.9% |

![Dialect gap](reports/dialect_gap.png)

## EDA highlights
![Class distribution](reports/eda_class_distribution.png)
![Distinctive words](reports/eda_distinctive_words.png)
![Word clouds](reports/eda_wordclouds.png)

## Pipeline
1. Arabic-aware EDA: quality audit, length, emojis/elongation, frequent and distinctive words, word clouds
2. Cleaning (`sentiment_core.py`): URLs, tashkeel, tatweel, letter elongation; normalisation only for TF-IDF
3. De-duplication, stratified 80/10/10 split, leakage check
4. Models, model selection on validation macro-F1, error analysis, hand-made challenge set
5. Explanations by word occlusion, Power BI exports (`powerbi/`), Streamlit app

## Run it
Open `Arabic_Sentiment_Full.ipynb` in Google Colab (GPU runtime) and run the cells in order, or:
```bash
pip install -r requirements.txt
streamlit run app.py        # needs models/ from the notebook (transformer or tfidf_lr.joblib)
```

## Repository
| Path | Purpose |
|---|---|
| `Arabic_Sentiment_Full.ipynb` | Complete pipeline |
| `sentiment_core.py` | Cleaning, predictors, explanations, batch scoring |
| `app.py` | Streamlit app |
| `reports/` | Figures, `metrics.json`, `results.md` |
| `powerbi/` | CSV exports for the Power BI dashboard |
| `models/labels.json`, `models/model_info.json` | Model metadata (the weights are not stored in Git) |

## Limitations
- Labels come from review ratings, so some "Mixed" and "Positive" reviews are inherently ambiguous
- The challenge set has 16 sentences and is only an illustration
- AJGT covers one dialect and one topic mix; other dialects may behave differently
- Sarcasm is not handled

## Author
Omar Alshorman · [LinkedIn](https://www.linkedin.com/in/omar-alshorman-388936221/)
