"""
Text generation modul :
This modul implements an autoregressive decoding strategy. It uses temperature-controlled stochastic sampling 
to generate diverse text. First the use of temperature scaling adjust the logit distribution before Softmax 
to balance coherence (low T) and creativity (high T). Then Multinomial samples tokens based on their 
predicted probabilities rather than using a greedy approach, ensuring more natural and varied outputs. (I hope)
"""

import torch 

def generate_text (model, tokenizer, initial_words, num_words, temperature, window_size) :
    #Initialize the data 
    generated_text = initial_words
    init_words=initial_words.split()
    sequence=[tokenizer.word_to_index[w] for w in init_words]
    #loop to generate a word 
    model.eval()
    with torch.no_grad():
        for i in range(num_words) : 
            input_tensor = torch.tensor(sequence[-window_size:])
            input_tensor = input_tensor.unsqueeze(0) # to add the dimension of the batch (transform a unit into a batch of one unit)
            output = model(input_tensor) 
            last_logits = output[0, -1, :]
            probas = torch.softmax(last_logits/temperature, dim=0)
            next_word_index = torch.multinomial(probas, num_samples=1).item()
            sequence.append(next_word_index)
            next_word = tokenizer.index_to_word[next_word_index]
            generated_text += " "
            generated_text += next_word
    return generated_text
    