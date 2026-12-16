| Model | Val macro-F1 | Test accuracy | Test macro-F1 | F1 Mixed | F1 Negative | F1 Positive |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 68.1% | 68.7% | 68.6% | 59.1% | 73.8% | 72.8% |
| BiLSTM | 68.6% | 68.5% | 68.5% | 60.0% | 73.0% | 72.6% |
| BiGRU | 67.7% | 68.2% | 67.9% | 57.6% | 73.1% | 72.8% |
| MARBERTv2 (fine-tuned) | 72.9% | 74.0% | 74.0% | 64.8% | 79.1% | 78.3% |

| Model | Reviews accuracy (Pos vs Neg) | AJGT accuracy | Drop (points) | AJGT macro-F1 | Tweets the model would call Mixed |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 88.1% | 70.1% | 18.1 | 0.700 | 20.8% |
| BiLSTM | 86.3% | 67.8% | 18.5 | 0.677 | 14.1% |
| BiGRU | 85.9% | 65.8% | 20.1 | 0.655 | 17.2% |
| MARBERTv2 (fine-tuned) | 90.9% | 86.4% | 4.5 | 0.864 | 12.1% |
