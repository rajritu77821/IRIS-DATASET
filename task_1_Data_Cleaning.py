# IRIS DATASET
import pandas as pd
file_path="iris.csv"
df=pd.read_csv(file_path)
print("initial data preview:\n",df.head())
print("\ninitial shape:",df.shape)
print("\nmissing values before:")
print(df.isnull().sum())
numeric_cols=['sepal_length','sepal_width','petal_length','petal_width']
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].mean())
df.dropna(subset=['species'],inplace=True)
print("\nmissing values after:")
print(df.isnull().sum())
df.drop_duplicates(inplace=True)
df['species']=df['species'].str.strip().str.lower()
df.to_excel("iriscleaned_data.xlsx", index=False, engine='openpyxl')
print("\ncleaned data saved as cleaned_data.csv")
print("final shape:",df.shape)