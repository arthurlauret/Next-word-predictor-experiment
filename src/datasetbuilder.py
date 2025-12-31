"""
Dataset builder modul :
This modul implements the class DatasetBuilder that creates our dataset from the sequence of integers given by the 
Tokenizer. The idea is to, considering a window size, build sub sequences of indexes for X and build the same sub 
sequences for y but translated of one. This is the conventional way of training a sequential model. 
"""

import numpy as np
import torch
import random
from torch.utils.data import TensorDataset

class DatasetBuilder() :

    def __init__ (self, window_size) :
        "Constructor for the class DatasetBuilder"
        self.window_size = window_size
        self.X = []
        self.y = []
        self.X_train = None
        self.X_valid = None
        self.y_train = None
        self.y_valid = None 


    def build_data (self, sequence) :
        """"
        This method returns two lists X and y that are built by adding to them the sub sequences of indexes 
        from the sequence of integers that corresponds to the text.
        """
        number_of_couples = len(sequence) - self.window_size -1
        for i in range (number_of_couples) :
            self.X.append(sequence[i:i+self.window_size])
            self.y.append(sequence[i+1:i+1+self.window_size])
        return self.X, self.y
    
    def split_data (self, ratio=0.8) : 
        "This method split our dataset into a training and validation set given a ratio. It updates the arrays "
        "X_train, y_train, X_valid and y_valid that are attributes of the class"

        combined = list(zip(self.X, self.y))
        random.shuffle(combined)
        n = int(len(combined) * ratio)
        
        train_data = combined[0:n]
        valid_data = combined[n:]
        
        X_train, y_train = zip(*train_data)
        X_valid, y_valid = zip(*valid_data)

        self.X_train = np.array(X_train)
        self.y_train = np.array(y_train)
        self.X_valid = np.array(X_valid)
        self.y_valid = np.array(y_valid)
    
    def get_dataset(self) : 
        "Transform our data into tensors and return two TensorDataset object to feed our model"
        X_train_tensor = torch.from_numpy(self.X_train).long()
        y_train_tensor = torch.from_numpy(self.y_train).long()
        X_valid_tensor = torch.from_numpy(self.X_valid).long()
        y_valid_tensor = torch.from_numpy(self.y_valid).long()

        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        valid_dataset = TensorDataset(X_valid_tensor, y_valid_tensor)

        return train_dataset, valid_dataset


    def summary(self) :
        "Print some basic information about our dataset"
        print (f"The size of the window is {self.window_size}")
        print(f"The first training couple is : {self.X_train[0], self.y_train[0]}")
        print (f"The size of the training dataset is :{len(self.X_train)}")
        print (f"The size of the validation dataset is :{len(self.X_valid)}")
        

