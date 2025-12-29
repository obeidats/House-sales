import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

house_sales = pd.read_csv('house_sales.csv')
validation  = pd.read_csv('validation.csv')
train       = pd.read_csv('train.csv')

'''
Task 1
The team at RealAgents knows that the city that a property is located in makes a difference to the sale price.
Unfortuntately they believe that this isn't always recorded in the data.
Calculate the number of missing values of the city.
You should use the data in the file "house_sales.csv".
Your output should be an object missing_city, that contains the number of missing values in this column.
'''
print("house_sales Data \n",house_sales.head(5))
missing_city = house_sales['city'].isnull().sum()
print("Missing values in city:", missing_city)

print('----------------------------------------------------------------------------------------------------')

'''
Task 2
Before you fit any models, you will need to make sure the data is clean.
The table below shows what the data should look like.
Create a cleaned version of the dataframe.
You should start with the data in the file "house_sales.csv".
Your output should be a dataframe named clean_data.
All column names and values should match the table below.
'''

# 1) Check if 'house_id' column is unique
print(house_sales['house_id'].is_unique)    # True

# 2) replace missing values in 'city' column with "Unknown"
house_sales['city'] = house_sales['city'].fillna('Unknown')
print(house_sales['city'].isnull().sum())   # null = 0

# 3) in 'sale_price' column drop missing values (and) choose values that >=0 
house_sales = house_sales[ house_sales['sale_price'].dropna() & house_sales['sale_price']>=0 ]
print(house_sales['sale_price'])

# 4) in 'sale_date' column Replace missing values with 2023-01-01
house_sales['sale_date'] = house_sales['sale_date'].fillna('2023-01-01')
print("The number of missing values in sale date is = ",house_sales['sale_date'].isnull().sum()) # null = 0

# 5) in 'months_listed' column number of months rounded to one decimal place Then Replace missing values with mean
# Calculate mean of 'months_listed', rounded to one decimal place
mean_months = round(house_sales['months_listed'].mean(), 1)
# Replace missing values with that mean
house_sales['months_listed'] = house_sales['months_listed'].fillna(mean_months)
print("The number of missing values in months listed is = ",house_sales['months_listed'].isnull().sum()) # null = 0

# 6) in 'bedrooms' column Any positive values greater than or equal to zero Replace missing values with the mean number of bedrooms, rounded to the nearest integer.
# Calculate mean of 'bedrooms' column
mean_bedrooms = round(house_sales['bedrooms'].mean())
# Replace missing values with that mean
house_sales['bedrooms'] = house_sales['bedrooms'].fillna(mean_bedrooms)
# Keep only values >= 0 (positive or zero)
house_sales = house_sales[house_sales['bedrooms'] >= 0]
print("The number of missing values in bedrooms is = ",house_sales['bedrooms'].isnull().sum()) # null = 0

# 7) in 'house_type' column Replace missing values with the most common house type.
# Find the most common house type (mode) 
most_common_type = house_sales['house_type'].mode()[0]
# Replace missing values with that most common type
house_sales['house_type'] = house_sales['house_type'].fillna(most_common_type)
print("The number of missing values in house type is = ",house_sales['house_type'].isnull().sum()) # null = 0

# 8) in 'area' column rounded to one decimal place Replace missing values with the mean, to one decimal place
# Convert 'area' to numeric
house_sales['area'] = pd.to_numeric(house_sales['area'], errors='coerce')
# Calculate the mean (rounded to one decimal)
mean_area = round(house_sales['area'].mean(), 1)
# Replace missing values with the mean
house_sales['area'] = house_sales['area'].fillna(mean_area)
clean_data = pd.DataFrame(house_sales)

print('----------------------------------------------------------------------------------------------------')

'''
Task 3
The team at RealAgents have told you that they have always believed that the number of bedrooms is the biggest driver of house price.
Producing a table showing the difference in the average sale price by number of bedrooms along with the variance to investigate this question for the team.
You should start with the data in the file 'house_sales.csv'.
Your output should be a data frame named price_by_rooms.
It should include the three columns bedrooms, avg_price, var_price.
Your answers should be rounded to 1 decimal place.
'''
# Group by bedrooms and calculate mean and variance of sale_price
price_by_rooms = (house_sales.groupby('bedrooms')['sale_price'].agg(avg_price='mean', var_price='var').reset_index())
# Round results to 1 decimal place
price_by_rooms = price_by_rooms.round(1)
# Display the result
print(price_by_rooms)

print('----------------------------------------------------------------------------------------------------')

'''
Task 4
Fit a baseline model to predict the sale price of a house.
Fit your model using the data contained in “train.csv”
Use “validation.csv” to predict new values based on your model.
You must return a dataframe named base_result, that includes house_id and price.
The price column must be your predicted values.
'''
# 1) Fit baseline model: mean of sale_price in training data
baseline_price = train['sale_price'].mean()
# 2) Predict for validation set: assign baseline mean to all rows
validation['price'] = baseline_price
# 3) Create result dataframe with house_id and predicted price
base_result = validation[['house_id', 'price']]
# Round to 1 decimal place
base_result['price'] = base_result['price'].round(1)
# Display result
print(base_result.head())

print('----------------------------------------------------------------------------------------------------')

'''
Task 5
Fit a comparison model to predict the sale price of a house.
Fit your model using the data contained in “train.csv”
Use “validation.csv” to predict new values based on your model.
You must return a dataframe named compare_result, that includes house_id and price.
The price column must be your predicted values.
'''

# 1) Select features (independent variables) and target (dependent variable)
features = ["bedrooms", "area", "months_listed"]   # adjust if dataset has more useful predictors
X_train = train[features]
y_train = train["sale_price"]
X_val = validation[features]
# 2) Fit a Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)
# 3) Predict sale_price for validation set
validation["price"] = model.predict(X_val)
# 4) Round predictions to 1 decimal place
validation["price"] = validation["price"].round(1)
# 5) Create result dataframe with house_id and predicted price
compare_result = validation[["house_id", "price"]]
# Display result
print(compare_result.head())