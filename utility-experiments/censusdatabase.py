import pyreadr
import os

res = pyreadr.read_r(os.path.join("data","census","CASCrefmicrodata.rda"))
name, df = next(iter(res.items()))
df.to_csv(os.path.join("data","census","census.csv"), index=False)