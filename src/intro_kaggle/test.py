import pandas as pd

melbourne_file_path = 'dataset/melb_data.csv'
melbourne_data = pd.read_csv(melbourne_file_path) 


melbourne_features = ['Rooms', 'Bathroom', 'Landsize', 'Lattitude', 'Longtitude']
X=melbourne_data[melbourne_features]

print(X.head())