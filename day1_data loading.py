#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")


# In[3]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\heart (1).csv")


# In[4]:


print(df.head())


# In[5]:


df.shape


# In[6]:


df.head()


# In[7]:


df.info()


# In[8]:


df.describe()


# In[9]:


df.isnull().sum()


# In[11]:


sns.histplot(df["age"])


# In[15]:


sns.boxplot(x="target",y="thalach",data=df)


# In[16]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="target",y="thalach")

plt.title("Max heart rate vs disease")
plt.xlabel("Heart disease (0=no,1=yes)")
plt.ylabel("Max heart rate")
plt.show()


# In[17]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\archive\\HINDUNILVR.csv")


# In[18]:


print(df.head())


# In[19]:


df.describe


# In[20]:


df.shape


# In[21]:


df.head()


# In[22]:


df.info()


# In[23]:


df.isnull().sum()


# In[24]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# In[25]:


plt.figure(figsize=(8,5))
sns.boxplot(x="Open",y="Close",data=df)
plt.title("stock")
plt.xlabel("open")
plt.ylabel("close")
plt.show()


# In[26]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\archive (1)\\test_Y3wMUE5_7gLdaTN.csv")


# In[27]:


print(df.head())


# In[28]:


df.describe


# In[29]:


df.shape


# In[30]:


df.head()


# In[31]:


df.info()


# In[32]:


df.isnull().sum()


# In[33]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# In[34]:


plt.figure(figsize=(8,5))
sns.boxplot(x="Loan_ID",y="Loan_Amount_Term",data=df)
plt.title("loan")
plt.xlabel("Loan_ID")
plt.ylabel("Loan_Amount_Term")
plt.show()


# In[35]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="Loan_ID",y="Loan_Amount_Term")

plt.title("loan")
plt.xlabel("Loan_ID")
plt.ylabel("Loan_Amount_Term")
plt.show()


# In[37]:


sns.histplot(df["LoanAmount"])


# In[38]:


import matplotlib.pyplot as plt
import seaborn as sns

# Calculate missing values
missing = df.isnull().sum()

# Remove columns with zero missing values
missing = missing[missing > 0]

# Plot bar chart
plt.figure(figsize=(10, 5))

sns.barplot(x=missing.index, y=missing.values, palette='viridis')

plt.title('Missing Values in Loan Prediction Dataset')
plt.xlabel('Columns')
plt.ylabel('Number of Missing Values')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# In[39]:


import matplotlib.pyplot as plt
import seaborn as sns

# Calculate missing values
missing = df.isnull().sum()

# Remove columns with zero missing values
missing = missing[missing > 0]

# Plot bar chart
plt.figure(figsize=(10, 5))

sns.barplot(x=missing.index, y=missing.values, palette='viridis')

plt.title('Missing Values in Loan Prediction Dataset')
plt.xlabel('Columns')
plt.ylabel('Number of Missing Values')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# In[42]:


import matplotlib.pyplot as plt
import seaborn as sns

# Select numerical columns
plt.figure(figsize=(10, 6))

# Calculate correlation
corr = df.select_dtypes(include=['int64', 'float64']).corr()

# Create heatmap
sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm',
    linewidths=0.5,
    fmt='.2f'
)

plt.title('Correlation Heatmap of Loan Prediction Dataset')
plt.show()



# In[43]:


# Delete first 2 rows
df = df.drop(df.index[[0, 1]])

print(df)


# In[44]:


# Delete 2 columns
df = df.drop(['Loan_ID', 'Gender'], axis=1)

print(df)


# In[47]:





# In[48]:


df.shape


# In[ ]:




