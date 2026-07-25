import numpy as np
import pandas as pd
import time
from scipy.stats import norm
from multiprocessing import Pool

n=10000000

##generate an 2d array of x & y coordinates
#darts = np.random.uniform(-1, 1, (n,2))

##sum the squares of the x & y coordinates, and then find the total number of sums less than 1
#hits = (np.sum(np.square(darts), axis=1) < 1).sum()

#print(4*hits/n)

##https://deepnote.com/app/dans-projects/Monte-Carlo-Methods-in-Python-822b94ac-f94b-4104-b1c3-56a2834aa346

s=0

#generate all random values
start = time.time()
darts = np.random.uniform(-1, 1, (n,2))
end = time.time()
print(end-start)

start = time.time()
darts = np.random.uniform(-1, 1, (2))
end = time.time()
print(n*(end-start))

#confidence_lvl = 

#Run iteration one time
r=0
if darts[0][0]**2+darts[0][1]**2 <1:
	r=1

m = r

for i in range(1,n):
	r=0
	if darts[i][0]**2+darts[i][1]**2 <1:
		r=1

	delta = r - m
	m = m + (1/i)*delta
	s = s + ((i-1)/i)*delta**2


emp_variance=s/(n-1)

print(4*m)
print(2.56*16*emp_variance/np.sqrt(n))
