# Convert 'area' to numeric
house_sales['area'] = pd.to_numeric(house_sales['area'], errors='coerce')
# Calculate the mean (rounded to one decimal)
mean_area = round(house_sales['area'].mean(), 1)
# Replace missing values with the mean
house_sales['area'] = house_sales['area'].fillna(mean_area)