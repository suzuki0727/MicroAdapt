"""
model: Model_NNClassifier (ver.1.0)
-------------------------

"""
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F


import logging
logger = logging.getLogger(__name__)
DBG = False


class Model_NNClassifier:
    """Model_NNClassifier

     Examples: 
     ----------
     ```

        from model_NNClassifier import Model_NNClassifier
        from sklearn.metrics import accuracy_score

        # create classifier (clf)
        clf = Model_NNClassifier(epoch=100, hidden_layer1=128, hidden_layer2=64, viz=True)

        # model fitting using X_train/y_train
        clf.fit(X_train, y_train)


        # model prediction using X_test
        y_test_pred = clf.predict(X_test)

        # accuracy score
        print('accuracy score: %f'%(accuracy_score(y_test, y_test_pred)))

     ```

    """

    def __init__(self, epoch=200, hidden_layer1=128, hidden_layer2=64, viz=False):
        self.epoch  =  epoch
        self.viz    =  viz
        self.hidden_layer1    =   hidden_layer1
        self.hidden_layer2    =   hidden_layer2

    def __getitem__(self, key):
        return self.__dict__[key]
    def __setitem__(self, key, value):
        self.__dict__[key] = value
    def __str__(self):
        return f'model_NNClassifier: hidden_layer1,2{self.hidden_layer1, self.hidden_layer2}'
    def __repr__(self):
        return f'model_NNClassifier: hidden_layer1,2={self.hidden_layer1, self.hidden_layer2}'

    def fit(self, X_train, y_train):
        _fit(self, X_train, y_train)

    def predict(self, X_test):
        return _predict(self, X_test)

    def predict_proba(self, X_test):
        return _predict_proba(self, X_test)

def _fit(self, X_train, y_train):
    # --- parameter settings
    viz = self.viz
    (_, input_features) =  np.shape(X_train)
    output_features     =  int(np.max(y_train) + 1)
    hidden_layer1       =  self.hidden_layer1
    hidden_layer2       =  self.hidden_layer2
    # --- input (numpy -> tensor)
    X_train = torch.from_numpy(X_train).float()
    y_train = torch.from_numpy(y_train).long()
    if(viz): print('x_train : ', X_train.shape)
    if(viz): print('y_train : ', y_train.shape)
    # --- create model
    model = NN_Model(input_features, hidden_layer1, hidden_layer2, output_features)
    # --- loss function, optim etc.
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters()) #, lr=0.01) # Adam (adaptive moment estimation): Momentum + RMSProp
    #optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    # --- start training
    num_epochs = self.epoch
    losses = np.zeros(num_epochs)
    for i in range(num_epochs):
        y_pred = model.forward(X_train)
        loss = criterion(y_pred, y_train)
        losses[i] = loss.item()
        if(viz): print(f'epoch: {i:2}  loss: {loss.item():10.8f}')
        #clear out the gradients from the last step loss.backward()
        optimizer.zero_grad()
        #backward propagation: calculate gradients
        loss.backward()
        #update the weights
        optimizer.step()
    # --- plot losses if required
    if(viz):
        plt.figure(figsize=(4,2))
        plt.plot(losses, label='train loss')
        plt.legend()
    # --- update variables
    self.model    =  model
    self.X_train  =  X_train
    self.y_train  =  y_train


def _predict(self, X_test):
    # --- X_test (numpy to tensor)
    X_test  =  torch.from_numpy(X_test).float()
    # --- model settings
    model   =  self.model
    # X_testprediction
    with torch.no_grad(): y_preds = torch.max(model.forward(X_test), 1)[1]
    self.X_test   =   X_test
    self.y_preds  =   y_preds
    # --- return predicted values as numpy
    return y_preds.numpy()


def _predict_proba(self, X_test):
    # --- X_test (numpy to tensor)
    X_test  =  torch.from_numpy(X_test).float()
    # --- model settings
    model   =  self.model
    # X_testprediction
    with torch.no_grad(): y_preds = torch.sigmoid(model.forward(X_test))
    self.X_test   =   X_test
    self.y_preds  =   y_preds
    # --- return predicted values as numpy
    return y_preds.numpy()


# --- model settings
class NN_Model(nn.Module):
    def __init__(self,input_features=4, hidden_layer1=128, hidden_layer2=64, output_features=3):
        super(NN_Model,self).__init__()
        self.input_layer    = nn.Linear(input_features,hidden_layer1)
        self.hidden_layer1  = nn.Linear(hidden_layer1,hidden_layer2)
        self.output_layer   = nn.Linear(hidden_layer2,output_features)

    def forward(self,x):
        out =  F.relu(self.input_layer(x))
        out =  F.relu(self.hidden_layer1(out))
        out =  self.output_layer(out)
        return out




    