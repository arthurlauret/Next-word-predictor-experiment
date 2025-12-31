import pickle 

def save_tokenizer(tokenizer, path):
    "Saving the tokenizer with pickle"
    with open(path, "wb") as f : 
        pickle.dump(tokenizer, f)

def load_tokenizer(path): 
    "Loading the saved tokenizer"
    with open(path, 'rb') as f: 
        return pickle.load(f)
    
def save_dataloader(dataloader, path):
    "Saving the dataloader with pickle"
    with open(path, "wb") as f : 
        pickle.dump(dataloader, f)

def load_dataloader(path): 
    "Loading the dataloader tokenizer"
    with open(path, 'rb') as f: 
        return pickle.load(f)

def save_experiment(output, start_text, model_name, params, path, folder="outputs"):
    "Save the results and the metadata of an experiment"
    
    experiment_data = {"model_type": model_name,"parameters": params, "start_text": start_text, "output": output}
    
    with open(path, "wb") as f: 
        pickle.dump(experiment_data, f)

def load_experiment(path) :
    "Load an experiment to print the generated text and the metadata associated to the model"
    
    with open(path, "rb") as f : 
        data = pickle.load(f)
    
    return data
