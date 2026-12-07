from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import f1_score
from src.preprocess import *
import numpy as np

def cross_validation_score(model, X, y, is_nn, **kwargs):
    if not is_nn:
        score = cross_val_score(model, X, y, scoring='f1')
        
    else:
        score = np.zeros(5)
        kf = KFold(n_splits=5, shuffle=True)
        for i, (train_index, val_index) in enumerate(kf.split(X)):
            X_train, X_val = X.iloc[train_index], X.iloc[val_index]
            y_train, y_val = y.iloc[train_index], y.iloc[val_index]
                    
            model.fit(X_train, y_train, **kwargs)
            y_pred = (model.predict(X_val) > 0.5).astype("int32")  # Regression --> Classification
            
            acc = f1_score(y_val, y_pred)
            score[i] = acc
    
    mean_score = score.mean()
    
    return score, mean_score

def display_cross_validation_score(model, X, y, is_nn, **kwargs):
    score, mean_score = cross_validation_score(model, X, y, is_nn, **kwargs)
    for i in range(1, 6):
        print(f'Fold {i:02}: {100*score[i-1]:02.2f}%')
    print('-'*15)
    print(f'Mean: {100*mean_score:05.2f}%'.center(15, ' '))
