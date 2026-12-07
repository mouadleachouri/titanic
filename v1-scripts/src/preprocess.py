# Project: Titanic - Machine Learning from Disaster

import pandas as pd
from sklearn.impute import KNNImputer
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler




def preprocessing(data, is_test: bool):
    # Importing data
    df=pd.read_csv(data, index_col='PassengerId')
    # Droppin irrelevant columns and some nan's
    df.drop(columns=['Name', 'Cabin', 'Ticket'], inplace=True)
    if not is_test:
        df = df[df.Embarked.notnull()]
        df= df[df.Fare.notnull()]
    # One-hot encoding
    df = pd.get_dummies(df, columns=['Embarked','Sex'], dtype=float)
    # Imputing missing 'Age' values
    imputer= KNNImputer(n_neighbors= 10)
    return pd.DataFrame(imputer.fit_transform(df), columns=df.columns, index=df.index)


# Checking imputing accuracy for train data

"""scaler=StandardScaler()
train_imp_scaled=scaler.fit_transform(train_imp)

pca=PCA(n_components=3)
pca_result=pca.fit_transform(train_imp_scaled)
df_pca=pd.DataFrame(pca_result,columns=['x','y','z'])
explained=pca.explained_variance_ratio_
print(explained)

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(df_pca.x, df_pca.y, df_pca.z, c=train.Age.isna(), edgecolor='k')

ax.set_xlabel('X Axis')
ax.set_ylabel('Y Axis')
ax.set_zlabel('Z Axis')
ax.set_title('3D Scatter Plot')

plt.show()"""

def split_X_y(df):
    return df.drop(columns='Survived'), df.Survived

# Final results
train = preprocessing('data/train.csv', is_test=False)
test= preprocessing('data/test.csv', is_test=True)

