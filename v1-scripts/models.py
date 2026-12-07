from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from src.evaluate import *
import tensorflow as tf
from tensorflow import keras

X_train, y_train = split_X_y(train)

models = {'LogisticReg': LogisticRegression(solver='newton-cg', random_state=42), 
          'RidgeClass': RidgeClassifier(solver='cholesky', random_state=42), 
          'RandForest': RandomForestClassifier(n_estimators=200, random_state=42), 
          'XGBoost': XGBClassifier(random_state=42), 
          'SVM': SVC(random_state=42)
          }

# Neural network
model = keras.Sequential([
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
models['NeuralNet'] = model


for model_name, model in models.items():
    print('\n' + model_name.center(15, ' '))
    print(''.center(15, '_'))
    if model_name == 'NeuralNet': is_nn = True
    else: is_nn = False
    display_cross_validation_score(model, X_train, y_train, is_nn=is_nn, epochs=100, batch_size=32, verbose=1)
