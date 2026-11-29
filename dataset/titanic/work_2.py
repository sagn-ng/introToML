import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

"""Training data"""
train_data_path='D:/introToML/dataset/titanic/melb_data.csv'

train_data=pd.read_csv(train_data_path)


sex_mapping = {'male': 1, 'female': 0}
train_data['Sex'] = train_data['Sex'].map(sex_mapping)

y=train_data['Survived']

features=['PassengerId', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']

X=train_data[features]


"""Build the final model"""
rf_final_model=RandomForestRegressor()

rf_final_model.fit(X, y)

"""Read the data from the test set"""
test_data_path='D:/introToML/dataset/titanic/test.csv'

test_data=pd.read_csv(test_data_path)
test_data['Sex'] = test_data['Sex'].map(sex_mapping)

test_X=test_data[features]
test_preds=rf_final_model.predict(test_X)

output=pd.DataFrame({
    'PassengerId': test_data['PassengerId'],
    'Survived': test_preds
})


output.to_csv('D:/introToML/dataset/titanic/submission.csv', index=False)