from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
import pandas as pd

train_data=pd.read_csv('D:/introToML/dataset/titanic/melb_data.csv')

sex_mapping = {'male': 1, 'female': 0}
train_data['Sex'] = train_data['Sex'].map(sex_mapping)


y=train_data['Survived']

features=['PassengerId', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']

X=train_data[features]

# Split into validation and training data
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

# Specify Model
sampleModel = DecisionTreeRegressor(random_state=1)
# Fit Model
sampleModel.fit(train_X, train_y)


def get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y):
    model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=0)
    model.fit(train_X, train_y)
    preds_val = model.predict(val_X)
    mae = mean_absolute_error(val_y, preds_val)
    return(mae)


candidate_max_leaf_nodes = [5, 25, 50, 100, 250, 500] #example
# Write loop to find the ideal tree size from candidate_max_leaf_nodes
store={
    leaf_mae: get_mae(leaf_mae, train_X, val_X, train_y, val_y) for leaf_mae in candidate_max_leaf_nodes
}

# Store the best value of max_leaf_nodes (it will be either 5, 25, 50, 100, 250 or 500)
best_tree_size = min(store, key=lambda k: store[k])


finalModel=DecisionTreeRegressor(random_state=1, max_leaf_nodes=best_tree_size)
finalModel.fit(X, y)


test_data=pd.read_csv('D:/introToML/dataset/titanic/test.csv')
test_data['Sex'] = test_data['Sex'].map(sex_mapping)
test_X=test_data[features]
test_preds=finalModel.predict(test_X)

output=pd.DataFrame({
    'PassengerId': test_data['PassengerId'],
    'Survived': test_preds
})

output.set_index(keys='PassengerId', inplace=True)

output.to_csv('D:/introToML/dataset/titanic/submission.csv')