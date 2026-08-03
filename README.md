# Developing a Neural Network Classification Model

## AIM
To develop a neural network classification model for the given dataset.

## THEORY
An automobile company has plans to enter new markets with their existing products. After intensive market research, they’ve decided that the behavior of the new market is similar to their existing market.

In their existing market, the sales team has classified all customers into 4 segments (A, B, C, D ). Then, they performed segmented outreach and communication for a different segment of customers. This strategy has work exceptionally well for them. They plan to use the same strategy for the new markets.

You are required to help the manager to predict the right group of the new customers.

## Neural Network Model
Include the neural network model diagram.

## DESIGN STEPS

### STEP 1:

Import all the required libraries such as PyTorch, Pandas, NumPy, Matplotlib, Scikit-learn, and Seaborn.

### STEP 2:

Load the customer segmentation dataset from the CSV file and remove unnecessary columns such as the customer ID.

### STEP 3:

Handle missing values in the dataset by replacing them with suitable values. Fill missing work experience values with 0 and family size values with the median.

### STEP 4:

Convert all categorical features into numerical values using Label Encoding so that they can be processed by the neural network.

### STEP 5:

Encode the target column (Segmentation) into numerical classes and separate the dataset into input features (X) and target labels (Y).

### STEP 6:

Split the dataset into training and testing sets. Apply feature scaling using StandardScaler to normalize the input data.

### STEP 7:

Convert the training and testing data into PyTorch tensors and create TensorDatasets and DataLoaders for batch processing.

### STEP 8:

Define a feedforward neural network with four fully connected layers and ReLU activation functions.

### STEP 9:

Initialize the model, define the Cross Entropy Loss function, and configure the Adam optimizer.

### STEP 10:

Train the neural network for multiple epochs by performing forward propagation, loss calculation, backpropagation, and weight updates.

### STEP 11:

Use the trained model to predict the segmentation classes for the test dataset.

### STEP 12:

Evaluate the model using Accuracy Score, Confusion Matrix, and Classification Report.

### STEP 13:

Visualize the confusion matrix using a Seaborn heatmap to analyze the classification performance of the model.

## PROGRAM

### Name: NANDIKA S

### Register Number: 212224230175

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from torch.utils.data import TensorDataset,DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df=pd.read_csv("exp 02\customers.csv")
print(df.head())

df=df.drop(columns=["ID"])

df.fillna({"Work_Experience":0,
           "Family_Size":df["Family_Size"].median()},
          inplace=True)

cat_columns=['Gender','Ever_Married','Graduated','Profession',
             'Spending_Score','Var_1']

for col in cat_columns:
    df[col]=LabelEncoder().fit_transform(df[col])

lbe=LabelEncoder()
df["Segmentation"]=lbe.fit_transform(df["Segmentation"])

x=df.drop(columns="Segmentation")
y=df["Segmentation"].values

xt,xst,yt,yst=train_test_split(
    x,y,test_size=0.2,random_state=42
)

scaler=StandardScaler()
xt=scaler.fit_transform(xt)
xst=scaler.transform(xst)

xt=torch.FloatTensor(xt)
xst=torch.FloatTensor(xst)
yt=torch.FloatTensor(yt)
yst=torch.FloatTensor(yst)

tr=TensorDataset(xt,yt)
tst=TensorDataset(xst,yst)

trl=DataLoader(tr,batch_size=16,shuffle=True)
tstl=DataLoader(tst,batch_size=16)

class classifier1(nn.Module):
    def __init__(self,input_size):
        super().__init__()

        self.l1=nn.Linear(input_size,32)
        self.l2=nn.Linear(32,16)
        self.l3=nn.Linear(16,8)
        self.l4=nn.Linear(8,4)

    def forward(self,x):
        x=F.relu(self.l1(x))
        x=F.relu(self.l2(x))
        x=F.relu(self.l3(x))
        x=self.l4(x)
        return x

model=classifier1(input_size=xt.shape[1])

criterion=nn.CrossEntropyLoss()

# Optimizer (Changed Only Learning Rate)
op=optim.Adam(model.parameters(),lr=0.0005)

# Epochs (Changed Only)
epochs=300

for i in range(epochs):

    for a,b in trl:

        op.zero_grad()

        pred=model(a)

        loss=criterion(pred,b.long())

        loss.backward()

        op.step()

    if i%10==0:
        print(f"Epoch {i}/{epochs} Loss: {loss.item():.4f}")

pre=[]
act=[]

with torch.no_grad():

    output=model(xst)

    _,predicted=torch.max(output,1)

    pre.extend(predicted.numpy())

    act.extend(yst.numpy())

accuracy=accuracy_score(act,pre)

conf_matrix=confusion_matrix(act,pre)

cl_report=classification_report(
    act,
    pre,
    target_names=['A','B','C','D']
)

print("Accuracy:",accuracy)
print("Confusion Matrix:\n",conf_matrix)
print("Classification Report:\n",cl_report)

import seaborn as sns

xl=['A','B','C','D']

sns.heatmap(
    conf_matrix,
    annot=True,
    cmap='Blues',
    xticklabels=xl,
    yticklabels=xl,
    fmt='g'
)

plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.title("Confusion Matrix")
plt.show()

```

### Dataset Information
<img width="473" height="154" alt="image" src="https://github.com/user-attachments/assets/61b39e58-eb89-4789-9060-41ec731794a5" />

### OUTPUT

<img width="1637" height="564" alt="image" src="https://github.com/user-attachments/assets/f5fb381a-2b40-4df1-bca7-03dfa0a8568c" />

<img width="998" height="149" alt="image" src="https://github.com/user-attachments/assets/2ffb1ee6-8175-4698-b4d8-aa415544f108" />

<img width="1724" height="607" alt="image" src="https://github.com/user-attachments/assets/78268d99-ab8f-40b1-b80f-077a7789997b" />

<img width="1636" height="587" alt="image" src="https://github.com/user-attachments/assets/87617723-4d38-416c-a45b-da6d915e45dd" />

<img width="1608" height="604" alt="image" src="https://github.com/user-attachments/assets/bd574126-2ad3-4617-9b08-a7819b40a61b" />

<img width="395" height="718" alt="image" src="https://github.com/user-attachments/assets/8727a2c4-9ea4-4995-9c75-ecd8c42bb4f2" />

<img width="303" height="27" alt="image" src="https://github.com/user-attachments/assets/f55592ac-a40b-4f9e-9b7f-afaf4024c6fd" />

<img width="618" height="547" alt="image" src="https://github.com/user-attachments/assets/036e98f3-52bf-4992-a8d1-c6a245739e57" />

## Confusion Matrix
<img width="240" height="111" alt="image" src="https://github.com/user-attachments/assets/f2f84761-35a7-4027-b23a-d275a9e72f8e" />

## Classification Report
<img width="625" height="265" alt="image" src="https://github.com/user-attachments/assets/46048a86-1235-4a1d-8245-f95ef4661556" />

## RESULT
Therefore, a neural network classification model has been developed for the given dataset.
