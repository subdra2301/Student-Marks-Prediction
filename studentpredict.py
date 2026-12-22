
# 1. Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 2. Create dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Student_Marks': [35, 40, 50, 55, 60, 65, 70, 80, 85, 95]
}

# 3. Convert into DataFrame
df = pd.DataFrame(data)

print("Student Dataset:")
print(df)

# 4. Separate input and output
X = df[['Study_Hours']]
y = df['Student_Marks']

# 5. Create Linear Regression model
model = LinearRegression()

# 6. Train the model
model.fit(X, y)

# 7. Predict student marks
y_pred = model.predict(X)

# 8. Get user input
hours = float(input("Enter study hours: "))

# 9. Predict marks for given study hours
predicted_marks = model.predict([[hours]])

print("Predicted Student Marks:", predicted_marks[0])

# 10. Plot graph
plt.scatter(X, y, color='blue', label='Actual marks')

plt.plot(X, y_pred, color='red', label='Regression Line')

plt.xlabel("Study Hours")
plt.ylabel("Student Marks")
plt.title("Linear Regression - Study Hours vs Student Marks")

plt.legend()
plt.grid(True)
plt.show()
