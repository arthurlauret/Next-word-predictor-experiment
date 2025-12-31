"""
Trainer modul : 
This module implements the training and validation logic for the language model.
The optimization loop manages the standard PyTorch training cycle, including gradient resetting, 
backpropagation, and weight updates using the Adam optimizer.
The loss computation handles the flattening of 3D sequence logits to 2D for compatibility 
with CrossEntropyLoss at the token level.
The model checkpointing includes a validation routine to monitor generalization and 
automatically saves the model's state dictionary after the training process.
"""

import torch
import torch.nn as nn
import os
import numpy as np

class Trainer : 
    def __init__(self, model, train_loader, valid_loader, criterion, optimizer) : 
        "Constructor of the trainer"
        self.model = model 
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.criterion = criterion 
        self.optimizer = optimizer 

    def train_epoch(self, epoch) : 
        "Method that allows to train for one given epoch"
        self.model.train()
        total_loss = 0
        for step, (X_batch, Y_batch) in enumerate(self.train_loader):
            self.optimizer.zero_grad() # set the gradients to zero at the beginning of each batch
            predictions_3D = self.model(X_batch) # 3D_dimension = (batch_size, window_size, output_dimension)
            predictions_2D = predictions_3D.view(-1, predictions_3D.size(-1)) # 2D_dimension = (batch_size*window_size, output_dimension)
            loss = self.criterion(predictions_2D, Y_batch.view(-1)) # we flatten tensors to compute the loss
            loss.backward()
            self.optimizer.step()
            total_loss +=loss.item()
        avg_loss = total_loss/len(self.train_loader)
        print(f"Moyenne loss entrainement : {avg_loss}")

    def validate(self): 
        "Compute the average loss on the validation dataset for one epoch"
        self.model.eval()
        total_val_loss = 0

        with torch.no_grad() : #Desactivate the gradient computation and save time
            for data, target in self.valid_loader:
                output = self.model(data)
                loss = self.criterion(output.view(-1, output.size(-1)), target.view(-1))
                total_val_loss += loss.item()
        avg_val_loss = total_val_loss / len(self.valid_loader)
        print(f"Validation Loss: {avg_val_loss:.4f}")

    def fit(self, num_epochs):
        for epoch in range(1, num_epochs + 1):
            print(f"Epoch numéro : {epoch}")
            self.train_epoch(epoch)
            self.validate()
        torch.save(self.model.state_dict(), "./checkpoints/best_model.pth")
        



    


