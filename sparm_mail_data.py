# import libarys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# read the data set
df = pd.read_csv("spam_Emails_data.csv")

# print the first five rows
print(df.head())

# check missing value
print(df.isnull().sum())

# drop na data
df.dropna(inplace = True)

# check the na data
print(df.isnull().sum())

print(df.shape)

# label data convert to 0 and 1

df.loc[df["label"] == "Spam", "label",] = 0
df.loc[df["label"] == "Ham", "label",] = 1

print(df["label"])

# value count
print(df["label"].value_counts())

# define x and y

x = df["text"]
y = df["label"]

# print x and y
print(x)
print(y)

# split test and train
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 2)

# print x, x_train, x_test

print(x.shape, x_train.shape, x_test.shape)

feature_extraction = TfidfVectorizer(min_df = 1, stop_words = "english", lowercase = True)

# convert text to numeric
feature_extraction_train = feature_extraction.fit_transform(x_train)
feature_extraction_test = feature_extraction.transform(x_test)

# print feature extraction
print(feature_extraction_train)

# y_train and y_test convet to int
y_train = y_train.astype("int")
y_test = y_test.astype("int")

# check data type
print(y_train.dtype)
print(y_test.dtype)

# applay model
model = LogisticRegression()
model.fit(feature_extraction_train, y_train)
predict_train = model.predict(feature_extraction_train)
accuracy_train = accuracy_score(predict_train, y_train)
print(accuracy_train)

# check test data accuracy score

predict_test = model.predict(feature_extraction_test)

accuracy_test = accuracy_score(predict_test, y_test)
print(accuracy_test)

# input data

input_data = ("""Good Morning Sir/Mam,

I came across your LinkedIn post about the Junior Data Scientist Position. I am very interested in this opportunity and believe my skills match the role requirements.

I am a B.Com graduate with Data Science training and hands-on experience in:

Python, Pandas, NumPy, Scikit-learn

Excel, SQL, and Data Visualization

Projects in financial forecasting, consumer behavior analysis, and an AI Voice Assistant with AI Agent

These projects have strengthened my analytical, problem-solving, and practical implementation skills. I am confident that my knowledge and hands-on experience will help me contribute effectively to your team.

Please find my resume attached for your review. I would be grateful for the opportunity to discuss how my skills align with this position.

Best regards,
Arunkumar S
📞 +91-8838128508 | 📧 sarun70207@gmail.com

LinkedIn: linkedin.com/in/arunkumar70207
GitHub: github.com/arun70207""")

input_mail = feature_extraction.transform([input_data])

input_prediction = model.predict(input_mail)
print(input_prediction)

if input_prediction[0] == 1:
  print("Ham Mail")

else:
  print("Sparm Mail")

