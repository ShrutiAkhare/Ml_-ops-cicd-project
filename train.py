import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

df=pd.read_csv("data.csv")

x=df[['hours']]
y=df['marks']

model = LinearRegression()

model.fit(x,y)

# saves model --jevha ru kru apn tevha model.pkl file bannr ani tyat te add houn janr 
joblib.dump(model,"model.pkl")

print("Model trined Successfully!")