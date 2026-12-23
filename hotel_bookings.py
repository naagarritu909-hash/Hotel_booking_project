#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# In[2]:


df = pd.read_csv("hotel_bookings.csv")


# In[3]:


df.head()


# In[4]:


df.shape


# In[5]:


df.columns


# In[6]:


df.info()


# In[7]:


df['children'].value_counts()


# In[8]:


df.isnull().sum()


# In[9]:


(df[['country', 'agent', 'company']].isnull().sum() / len(df)) * 100


# In[10]:


df['country'] = df['country'].fillna('Unknown')


# In[11]:


df['agent'] = df['agent'].fillna(-1)


# In[12]:


df.drop(columns=['company'],inplace=True)


# In[13]:


df['children'] = df['children'].fillna(0)


# In[14]:


df.isnull().sum()


# In[15]:


df.describe()


# In[16]:


df['is_canceled'].value_counts()


# In[17]:


sns.countplot(data = df, x = 'is_canceled')


# In[18]:


sns.histplot(data = df, x='lead_time',bins=15, kde=True)
plt.title("customer booking behavior")


# In[19]:


sns.barplot(data=df,x='hotel',y='adr', hue= 'is_canceled')

plt.title('Average Daily Rate by Hotel Type')
plt.xlabel('Hotel Type')
plt.ylabel('Average Daily Rate')
plt.show()


# In[20]:


plt.figure(figsize=(12, 5))
sns.countplot(data=df,
    x='arrival_date_month', hue = 'is_canceled')


# In[21]:


df.groupby('arrival_date_month')['is_canceled'].mean() * 100


# In[22]:


plt.figure(figsize=(12, 5))
sns.countplot(data=df,
    x='arrival_date_year', hue = 'is_canceled')


# In[23]:


df.groupby('hotel')['is_canceled'].mean() *100


# In[24]:


plt.figure(figsize=(12, 5))
sns.countplot(data=df,
    x='hotel', hue = 'is_canceled')


# In[25]:


sns.barplot(
    data=df,
    x='hotel',
    y='is_canceled',
    estimator='sum',)


# In[26]:


df.columns


# In[27]:


df.groupby('deposit_type')['is_canceled'].mean() * 100


# In[28]:


sns.barplot(data=df, x = 'deposit_type',
                     y = 'is_canceled')


# In[29]:


df['deposit_type'].value_counts()


# In[30]:


df['market_segment'].value_counts()


# In[31]:


sns.countplot(data=df, x = 'market_segment')
plt.xticks(rotation=45)


# In[69]:


sns.barplot(data=df, x = 'market_segment', y = 'is_canceled')
plt.xticks(rotation=45)
plt.title("cancellation rate by market segment")


# In[33]:


df_dummies = pd.get_dummies(df, drop_first=True, dtype=int)


# In[34]:


plt.figure(figsize=(15,8))
df_dummies.corr()['is_canceled'].sort_values(ascending = False).plot(kind='bar')


# In[35]:


df.head()


# In[36]:


df['meal'].value_counts()


# In[37]:


df.info()


# In[38]:


from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()


# In[39]:


cat_cols = ['meal','distribution_channel','reserved_room_type','assigned_room_type','customer_type','reservation_status','reservation_status']


# In[40]:


for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))


# In[41]:


df.drop('country', axis=1, inplace=True)


# In[42]:


df.drop('reservation_status_date', axis=1, inplace=True)


# In[43]:


df.info()


# In[44]:


import pandas as pd

df = pd.get_dummies(
    df,
    columns=['deposit_type', 'market_segment'],
    dtype=int
)


# In[45]:


df = pd.get_dummies(
    df,
    columns=['arrival_date_month'],
    dtype=int
)


# In[46]:


df = pd.get_dummies(
    df,
    columns=['hotel'],
    dtype=int
)


# In[47]:


df.info()


# In[48]:


plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(),cmap='coolwarm')
plt.title('Hotel Booking Correlation Heatmap')
plt.show()


# In[49]:


correlation = df.corr()
print(correlation['is_canceled'].sort_values(ascending=False))


# In[50]:


X = df.drop(['is_canceled','reservation_status'],axis =1)
y = df['is_canceled']


# In[51]:


X


# In[52]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)


# In[53]:


from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# In[54]:


from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train_scaled, y_train)


# In[55]:


y_pred = model.predict(X_test_scaled)
print(y_pred)


# In[56]:


from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("Accuracy:", accuracy_score(y_test, y_pred))

print(classification_report(y_test, y_pred))


# ###### decision tree

# In[57]:


from sklearn.tree import DecisionTreeClassifier
dt_model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_leaf=20,
    random_state=42
)
dt_model.fit(X_train, y_train)


# In[58]:


y_pred_dt = dt_model.predict(X_test)
print(y_pred_dt[:10])


# In[59]:


print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))


# random forest

# In[60]:


from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)


# In[61]:


y_pred_rf = rf.predict(X_test)


# In[62]:


print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))


# In[63]:


import pandas as pd

importance = pd.Series(
    rf.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

print(importance.head(10))


# knn

# In[64]:


from sklearn.neighbors import KNeighborsClassifier


# In[65]:


knn = KNeighborsClassifier(
    n_neighbors=5)
knn.fit(X_train_scaled, y_train)


# In[66]:


y_pred_knn = knn.predict(X_test_scaled)


# In[67]:


print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))
print(classification_report(y_test, y_pred_knn))


# In[68]:


import joblib

joblib.dump(rf, "hotel_booking_model.pkl")


# In[70]:


joblib.dump(X_train.columns.tolist(), "feature_columns.pkl")


# In[ ]:




