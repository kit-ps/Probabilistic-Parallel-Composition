import pyreadr
import os

res = pyreadr.read_r(os.path.join("data","CASCrefmicrodata.rda"))
name, df = next(iter(res.items()))
df.to_csv(os.pat.join("data","census.csv"), index=False)