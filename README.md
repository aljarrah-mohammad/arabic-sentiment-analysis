# 💬 Arabic Sentiment Analysis

Sentiment classification (**Mixed, Negative, Positive**) of Arabic reviews with classical ML, deep learning and a fine-tuned Arabic transformer,
tested on **Jordanian-dialect tweets**, with a Streamlit app (single text with word-level explanations, and batch CSV scoring).

## Highlights
- **Best model:** MARBERTv2 (fine-tuned), **74.0% test accuracy** and **74.0% macro-F1** on 10,000 unseen reviews
- Four models compared on the same split: TF-IDF + Logistic Regression, BiLSTM, BiGRU, MARBERTv2 (fine-tuned)
- **Dialect test:** accuracy on Jordanian tweets (AJGT) versus in-domain reviews, see the table below
- Data audit: 0 duplicate and 0 conflicting-label reviews found and removed before splitting
- Cleaning keeps negation words and emojis; the common "remove Arabic stop-words" step is deliberately **not** used because it deletes negation (لا، لم، لن، ما)

## Results (test set, 10,000 reviews)
| Model | Val macro-F1 | Test accuracy | Test macro-F1 | F1 Mixed | F1 Negative | F1 Positive |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 68.1% | 68.7% | 68.6% | 59.1% | 73.8% | 72.8% |
| BiLSTM | 68.6% | 68.5% | 68.5% | 60.0% | 73.0% | 72.6% |
| BiGRU | 67.7% | 68.2% | 67.9% | 57.6% | 73.1% | 72.8% |
| MARBERTv2 (fine-tuned) | 72.9% | 74.0% | 74.0% | 64.8% | 79.1% | 78.3% |

Model selection used the **validation** set; the test set was used once for these numbers. The transformer was fine-tuned on 30,000 of the 79,994 training reviews to keep Colab time reasonable.

![Model comparison](reports/model_comparison.png)
![Confusion matrices](reports/confusion_matrices.png)

## Dialect test: reviews vs Jordanian tweets
Models were trained on reviews only. AJGT (1,800 tweets, Positive/Negative) measures transfer to dialect, comparing P(Positive) with P(Negative).

| Model | Reviews accuracy (Pos vs Neg) | AJGT accuracy | Drop (points) | AJGT macro-F1 | Tweets the model would call Mixed |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 88.1% | 70.1% | 18.1 | 0.700 | 20.8% |
| BiLSTM | 86.3% | 67.8% | 18.5 | 0.677 | 14.1% |
| BiGRU | 85.9% | 65.8% | 20.1 | 0.655 | 17.2% |
| MARBERTv2 (fine-tuned) | 90.9% | 86.4% | 4.5 | 0.864 | 12.1% |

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
Mohammad Aljarrah‏ · [LinkedIn](https://www.linkedin.com/in/mohammed-aljarrah-27a622243/)

