| Model | Val macro-F1 | Test accuracy | Test macro-F1 | F1 Mixed | F1 Negative | F1 Positive |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 65.5% | 62.0% | 61.7% | 50.2% | 67.3% | 67.5% |
| BiLSTM | 65.1% | 62.0% | 61.9% | 54.2% | 66.0% | 65.6% |
| BiGRU | 62.4% | 59.2% | 59.3% | 55.0% | 63.5% | 59.5% |
| MARBERTv2 (fine-tuned) | 59.3% | 60.1% | 58.9% | 42.6% | 67.2% | 66.9% |

| Model | Reviews accuracy (Pos vs Neg) | AJGT accuracy | Drop (points) | AJGT macro-F1 | Tweets the model would call Mixed |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 84.2% | 65.3% | 18.9 | 0.647 | 20.4% |
| BiLSTM | 79.2% | 59.0% | 20.2 | 0.581 | 12.7% |
| BiGRU | 75.8% | 64.7% | 11.1 | 0.647 | 19.6% |
| MARBERTv2 (fine-tuned) | 82.2% | 84.7% | -2.5 | 0.847 | 3.9% |
