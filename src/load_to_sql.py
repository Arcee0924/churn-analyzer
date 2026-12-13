import sqlite3
import pandas as pd

# Update the filename here if you renamed it to data/telco_churn.csv
df = pd.read_csv("data/telco_churn.csv")
print(df.shape)
print(df.head())

conn = sqlite3.connect("data/churn.db")
df.to_sql("customers", conn, if_exists="replace", index=False)
conn.close()
print("Saved to data/churn.db")

