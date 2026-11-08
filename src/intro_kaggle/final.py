import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

"""Training data"""
train_data_path='D:/introToML/dataset/house_prices_competition/train.csv'

train_data=pd.read_csv(train_data_path)

y = train_data.SalePrice

# Create X (After completing the exercise, you can return to modify this line!)
features = ['LotArea', 'YearBuilt', '1stFlrSF', '2ndFlrSF', 'FullBath', 'BedroomAbvGr', 'TotRmsAbvGrd']

# Select columns corresponding to features, and preview the data
X = train_data[features]


"""Build the final model"""
rf_final_model=RandomForestRegressor()

rf_final_model.fit(X, y)

"""Read the data from the test set"""
test_data_path='D:/introToML/dataset/house_prices_competition/test.csv'

test_data=pd.read_csv(test_data_path)

test_X=test_data[features]
test_preds=rf_final_model.predict(test_X)

output=pd.DataFrame({
    'Id': test_data.Id,
    'SalePrice': test_preds
})

output.to_csv('dataset/house_prices_competition/submission.csv', index=False)