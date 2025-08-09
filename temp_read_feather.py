import pandas as pd
df = pd.read_feather(r"C:/Users/ricky/Desktop/CFB_utils/20240916-CFB2脫硫劑優化改善.feather")
print(df.columns.tolist())