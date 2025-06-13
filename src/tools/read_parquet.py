import pandas as pd

# If your file is local
df = pd.read_parquet(r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\kpi_master.parquet")#
print(df.size)
#df_filtered = df.iloc[15372:]
#print(df_filtered.size)
#df_filtered.reset_index(drop=True, inplace=True)
#df_filtered.to_parquet(r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\kpi_master.parquet", index=True)

df.to_html(r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\kpi_master.html")
df.to_csv(r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\kpi_master.csv")

# If the file is on S3 or another remote store supported by fsspec
# df = pd.read_parquet("s3://bucket/key.parquet", storage_options={"anon": False})
