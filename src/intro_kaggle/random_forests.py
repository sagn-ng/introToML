import pandas as pd
"""load the data"""
file_path = 'D:/introToML/dataset/melb_data.csv'
data = pd.read_csv(file_path) 

y = data.Price

melbourne_features = ['Rooms', 'Bathroom', 'Landsize', 'Lattitude', 'Longtitude']
X=data[melbourne_features]

from sklearn.model_selection import train_test_split
# the random_state argument guarantees we get the same split every time we
train_X, val_X, train_y, val_y = train_test_split(X, y,random_state = 0)

"""build a random forest model:"""
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

forest_model = RandomForestRegressor(random_state=1)
forest_model.fit(train_X, train_y)
melb_preds = forest_model.predict(val_X)
print(mean_absolute_error(val_y, melb_preds))