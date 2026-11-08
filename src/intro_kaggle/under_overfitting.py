"""Load the libraries and the dataset"""
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import pandas as pd

# Path of the file to read
iowa_file_path = 'D:/introToML/dataset/train.csv'
home_data = pd.read_csv(iowa_file_path)

# Create target object and call it y
y = home_data.SalePrice

# Create X
features = ['LotArea', 'YearBuilt', '1stFlrSF', '2ndFlrSF', 'FullBath', 'BedroomAbvGr', 'TotRmsAbvGrd']
X = home_data[features]


"""Split the dataset and make a model"""
# Split into validation and training data
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

# Specify Model
iowa_model = DecisionTreeRegressor(random_state=1)
# Fit Model
iowa_model.fit(train_X, train_y)

#to help us find the MAEs and the best tree size
def get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y):
    model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=0)
    model.fit(train_X, train_y)
    preds_val = model.predict(val_X)
    mae = mean_absolute_error(val_y, preds_val)
    return(mae)


"""Step 1: Compare different tree sizes"""
candidate_max_leaf_nodes = [5, 25, 50, 100, 250, 500] #example
# Write loop to find the ideal tree size from candidate_max_leaf_nodes
store={
    leaf_mae: get_mae(leaf_mae, train_X, val_X, train_y, val_y) for leaf_mae in candidate_max_leaf_nodes
}


# Store the best value of max_leaf_nodes (it will be either 5, 25, 50, 100, 250 or 500)
best_tree_size = min(store, key=lambda k: store[k])
print(best_tree_size)


"""Step 2: Fit model using all data"""
final_model = DecisionTreeRegressor(max_leaf_nodes=best_tree_size)

final_model.fit(X, y)