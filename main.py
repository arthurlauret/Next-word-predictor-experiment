
## Imports

import torch.nn as nn
import torch.optim 
from torch.utils.data import DataLoader

import src.utils 
import src.tokenizer as tk
import src.datasetbuilder as db
import src.models.rnn_model as rnn
import src.models.lstm_model as lstm
import src.trainer as tr
import src.generation as gen



"""
If mode = "TRAIN" a new model will be trained and then saved
If mode = "GENERATE" a text will be generated using the model that has been saved 
"""

MODE = "GENERATE"

#Paths

TEXT_PATH = "data/les_miserables.txt"
MODEL_PATH = "checkpoints/RNN_model.pth"
TOKENIZER_PATH = "checkpoints/tokenizer.pkl"
DATALOADER_PATH = "checkpoints/dataloader.pkl"
EXPERIMENT_PATH = "outputs/rnn_model_output.plk"

## Parameters

BATCH_SIZE = 64
EPOCHS = 12

LEARNING_RATE = 0.005
EMBEDDING_DIM = 256 #200
N_HIDDEN = 256 #124
DROPOUT_RATE = 0.5
WINDOW_SIZE = 14 #8

TEMPERATURE = 1
NUM_WORDS = 200

START_TEXT = "La maison"


## Running functions

def run_training():

    print("Loading the text")
    with open(TEXT_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    print("Creation of the tokens")
    tokenizer = tk.Tokenizer() 
    tokenizer.process_data(text)
    tokenizer.build_tokens()
    tokenizer.build_tables()
    sequence = tokenizer.tokenizes() 
    
    src.utils.save_tokenizer(tokenizer, TOKENIZER_PATH)
    print("The tokenizer has been saved")

    print("Construction of the dataset")
    datasetbuilder = db.DatasetBuilder(WINDOW_SIZE)
    datasetbuilder.build_data(sequence)
    datasetbuilder.split_data()
    datasetbuilder.summary()
    train_dataset, valid_dataset = datasetbuilder.get_dataset() #To transform our data into tensors 
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=BATCH_SIZE)
    valid_loader = DataLoader(valid_dataset, shuffle=False, batch_size=BATCH_SIZE)

    model = rnn.RNN_Model(tokenizer.vocab_size, EMBEDDING_DIM, N_HIDDEN, DROPOUT_RATE)
    criterion = nn.CrossEntropyLoss() # the cross entropy loss include softmax
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    
    trainer_instance = tr.Trainer(model, train_loader, valid_loader, criterion, optimizer)
    trainer_instance.fit(EPOCHS)
    print("Training finished")

    torch.save(model.state_dict(), MODEL_PATH)
    print("The model has been saved")



def run_generation () :
    print("The generation has started:")
    tokenizer = src.utils.load_tokenizer(TOKENIZER_PATH)
    model = rnn.RNN_Model(tokenizer.vocab_size, EMBEDDING_DIM, N_HIDDEN, DROPOUT_RATE)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()
    generated_text = gen.generate_text(model, tokenizer, START_TEXT, NUM_WORDS, TEMPERATURE, WINDOW_SIZE)
    print(generated_text)
    print("The generation has finished")
    current_params = {"embedding_dim" : EMBEDDING_DIM, "n_hidden" : N_HIDDEN, "dropout_rate" : DROPOUT_RATE}
    src.utils.save_experiment(output=generated_text, start_text=START_TEXT, model_name="RNN", params=current_params, path=EXPERIMENT_PATH)
    print("The experiment has been saved")
    pass


## To switch mode 

if MODE =="TRAIN":
        run_training()
elif MODE =="GENERATE":
        run_generation()

# experiment = utils.load_experiment(EXPERIMENT_PATH)
# generated_text = experiment["output"]
# print(generated_text)