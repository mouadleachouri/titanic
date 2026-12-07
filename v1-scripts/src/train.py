from src.preprocess import *
from xgboost import XGBClassifier


def predict(model, train_path, test_path):
    
    train = preprocessing(train_path, is_test=False)
    X_train, y_train = split_X_y(train)
    model.fit(X_train, y_train)
    
    X_test = preprocessing(test_path, is_test=True)
    y_pred = pd.DataFrame({'PassengerId': X_test.index, 'Survived': model.predict(X_test)})
    
    return y_pred


y_pred = predict(XGBClassifier(random_state=42), 'data/train.csv', 'data/test.csv')
y_pred.to_csv('output/xgboost.csv', index=False)
