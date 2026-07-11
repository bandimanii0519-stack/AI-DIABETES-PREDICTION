from train import dF
import numpy as np
from pandas.plotting import scatter_matrix
import seaborn as sns
import matplotlib.pyplot as plt



# print(dF)

# a=dF.head()

# print(a)

# b=dF.columns

# print(b)

# c=dF.info()

# print(c)

# d=dF.describe()

# print(d)

# e=dF.isnull()

# print(e)

# print(dF.isnull().sum())


dF_copy=dF.copy(deep=True)
dF_copy[['Glucose','BloodPressure','BMI','SkinThickness','Insulin']]=dF_copy[['Glucose','BloodPressure','BMI','SkinThickness','Insulin']].replace(0,np.NaN)
print(dF_copy.isnull().sum())


# import matplotlib.pyplot as plt

# p=dF.hist(figsize=(20,20))

# print(p)

dF_copy['Glucose'].fillna(dF_copy['Glucose'].mean(),inplace=True)
dF_copy['BloodPressure'].fillna(dF_copy['BloodPressure'].mean(),inplace=True)
dF_copy['SkinThickness'].fillna(dF_copy['SkinThickness'].median(),inplace=True)
dF_copy['Insulin'].fillna(dF_copy['Insulin'].median(),inplace=True)
dF_copy['BMI'].fillna(dF_copy['BMI'].median(),inplace=True)

print(dF_copy.isnull().sum())


# w=dF_copy.hist(figsize=(20,20))

# print(w)

s=scatter_matrix(dF,figsize=(20,20))

print(s)


#HEAT MAP BEFORE DATA CLEANING

plt.figure(figsize=(12,10))
q=sns.heatmap(dF.corr(), annot=True,cmap='RdYlGn')

#HEAT MAP AFTER DATA CLEANING

plt.figure(figsize=(12,10))
q=sns.heatmap(dF.corr(), annot=True,cmap='RdYlGn')




