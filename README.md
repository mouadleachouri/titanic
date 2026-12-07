# titanic

Two attempts at the Kaggle competition [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic): predict which passengers survived from their class, sex, age, family and ticket.

## v1-scripts (March 2025)

A model comparison. `src/preprocess.py` drops the name, cabin and ticket columns, one-hot encodes sex and port of embarkation, and fills missing ages with a k-nearest-neighbours imputer. `models.py` then scores six classifiers by 5-fold cross-validated F1: logistic regression, ridge classifier, random forest, XGBoost, an SVM and a small Keras network. `src/train.py` fits XGBoost on the full training set and writes the submission to `output/xgboost.csv`.

```sh
cd v1-scripts
python models.py          # compare the models
python -m src.train       # write output/xgboost.csv
```

Both expect `train.csv` and `test.csv` in `v1-scripts/data/`.

## v2-notebooks (November 2025)

A second pass, starting over with more feature engineering and a simpler model. Run the notebooks in order:

1. `explore.ipynb`: survival rates by sex, class, age group, fare, port, ticket, cabin and family size.
2. `preprocess.ipynb`: new features (family size, and how many passengers share a last name or a ticket), then encoding.
3. `impute.ipynb`: robust scaling (median and interquartile range), then missing ages filled by `IterativeImputer`.
4. `model.ipynb`: logistic regression, 5-fold cross-validated accuracy **0.808 ± 0.012**. Predictions go to `predict.csv`.

These notebooks read `train.csv` and `test.csv` from `v2-notebooks/` itself.

## Data

Not included. Download it from the [competition page](https://www.kaggle.com/competitions/titanic/data).
