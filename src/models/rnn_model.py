"""
This modul implements the structure of the model using PyTorch. I implemented a neural network with an embedding 
layer and a RNN layer which is the simplest architecture to deal with sequential data.
"""

import torch
import torch.nn as nn



class RNN_Model(nn.Module) :
    
    def __init__(self, vocab_size, embedding_dim, n_hidden, dropout_rate):

        super().__init__()
        ## creation of the model
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim) # Embedding layer
        self.drop = nn.Dropout(dropout_rate)
        self.rnn = nn.RNN(input_size=embedding_dim, hidden_size=n_hidden, nonlinearity='relu', batch_first=True)
        self.fc = nn.Linear(n_hidden, vocab_size)
    
    def forward (self, input_data) : 
        
        embedded = self.embedding(input_data) # we transform words (indexes) into there assiociated embedded vector
        embedded_dropped = self.drop(embedded)
        rnn_out, hn = self.rnn(embedded_dropped)
        logits = self.fc(rnn_out) # returns a 3D tensor 

        return logits




         
