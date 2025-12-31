"""
Tokenizer module :
This modul implements the class Tokenizer that creates tokens by taking into account ponctuation. 
The Tokenizer associates also each token with an integer which is crucial to build our dataset because models only
deal with numerical data. 
"""

import re 

class Tokenizer : 

    def __init__(self) :
        """Constructor for the class Tokenizer
        Tokenizer has for attributes the processed text, the list of tokens, the dictionnaries and the vocab size
        """
        self.processed_text = ""
        self.list_of_tokens = []
        self.word_to_index = {}
        self.index_to_word = {}
        self.vocab_size = 0

    def process_data(self, text) :
        """
        This method allows us to do a semantic cleaning of the raw text to get a 
        processed text from which we can build our list of tokens
        """
        self.processed_text = re.sub(r'--+', ' ', text) #replace all the groups of "_" or "-" by ""
        self.processed_text = re.sub(r'[-_*#~^¨´`«»]', ' ', self.processed_text) #replace [-_*#~^¨´`«»] by ""
        self.processed_text = re.sub(r'\b[Cc]hapitre\s+[IVXLCDM0-9]+\b', ' ', self.processed_text) #replace the title at the beginning of each chapter by ""
        self.processed_text = re.sub(r'\s+', ' ', self.processed_text) # replace all groups of tab (tab, \n, etc.) by "" 
        
    def build_tokens(self): 
        """
        This method converts the process text into a list of string and build the list of tokens from which we will
        create our data taking into account all the ponctuation as tokens.
        """
        L = self.processed_text.split()  
        L_c = []
        for word in L : 
            if word[-1] == ";" : # so that "maison;" becomes "maison" + ";"
                if word[:-1]:
                    L_c.append(word[:-1]) 
                L_c.append(";")
            elif word[-1] == "," : # so that "maison," becomes "maison" + ","
                if word[:-1]:
                    L_c.append(word[:-1])
                L_c.append(",")
            elif word[-1] == ":" : # so that "maison:" becomes "maison" + ":"
                if word[:-1]:
                    L_c.append(word[:-1])
                L_c.append(":")
            elif word[-1] == "?" : # so that "maison?" becomes "maison" + "?"
                if word[:-1]:
                    L_c.append(word[:-1])
                L_c.append("?")
            elif word[-1] == "." : # so that "maison." becomes "maison" + "."
                if word[:-1]:
                    L_c.append(word[:-1])
                L_c.append(".")
            elif word[-1] == "'" : # so that "j'" becomes "j" + "'"
                if word[:-1]:   
                    L_c.append(word[:-1])
                L_c.append("'")
            else :  
                L_c.append(word)
        self.list_of_tokens = L_c
    
    def build_tables (self) : 
        "This method creates the dictionnaries that allow to go from the words to indexes and from indexes to word"
        d_word_to_index={}
        d_index_to_word={}

        i = 0
        for l in self.list_of_tokens :
            if l not in d_word_to_index : # if the word is a new word, we add it to the dictionnaries 
                d_word_to_index[l] = i 
                d_index_to_word[i] = l
                i += 1
        self.word_to_index = d_word_to_index
        self.index_to_word = d_index_to_word
        self.vocab_size = i
    
    def tokenizes (self) :
        "This method returns the sequence of integers that correponds to the text "
        sequence = []
        for l in self.list_of_tokens :
            sequence.append(self.word_to_index[l])
        return sequence
    




