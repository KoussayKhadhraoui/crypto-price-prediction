import pandas as pd
df = pd.read_csv("data/raw/aapl.us.txt")
print(df.head())
print(df.columns.tolist())