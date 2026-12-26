# Supervised Learning
# 1. import python library to use
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 2. collect data
data = pd.read_excel('https://raw.githubusercontent.com/VincentYiiCodeGen/Python-for-Machine-Learning-Workshop/728297cfa40ae9ccfbebb47329f39735d156b77a/supervised_data_only.xlsx')
print(data.columns)

# 3. select features (X) and target (y)
# python list = [column name1, column name2, ....]
X = data[['mock_exam_score', 'final_score', 'study_hours', 'attendance_pct', 'assignment_completion_pct']]
y = data['pass']

# 4. split data into training data & testing data
# X_train / y_train = training features & training target
# X_test / y_test = testing features & testing target
# test_size = 0.2 -> take 20% data to do test, 80% data provide to machine to learn
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size = 0.2
)

# 5. train model - fit()
tree_model = DecisionTreeClassifier() # activate
tree_model.fit(X_train, y_train)
# let model to study 80% train data

# 6. make prediction - predict()
y_prediction = tree_model.predict(X_test)
print(y_prediction) # predicted
print(list(y_test)) # actual answer

# 7. check accuracy percentage
accuracy_pct = accuracy_score(y_test, y_prediction)
print(accuracy_pct)

# 8. predict new student
new_student = pd.DataFrame({
    'mock_exam_score': [80],
    'final_score': [60],
    'study_hours': [5],
    'attendance_pct': [65],
    'assignment_completion_pct': [80]
})

new_student_prediction = tree_model.predict(new_student)
print(new_student_prediction)
