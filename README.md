# Autoregressive Language Modeling Experiment

This repository features an experimental framework for Next Word Prediction, trained on the classic French corpus *Les misérables* by Victor Hugo. 
The project explores the comparative performance of various Recurrent Neural Network (RNN) architectures in capturing long-term linguistic dependencies.

## Installation 

Ensure you have Python 3.8+ installed. You can install the ,ecessary dependencies using:
``pip install -r requirements.txt``

## Usage 
This project is controlled via the ``main.py`` script. You can toogle between training and inference by modifying the ``MODE`` parameter.
Training mode (``MODE = "TRAIN"``) : Processes the corpus, builds the vocabulary, and trains the selected architecture.
Genration mode (``MODE = "GENERATE"``): Loads the latest saved model to perform autoregressive text generation starting from a custom ``START_TEXT``.

## Model Architecture 

### Preprocessing and Tokenization Pipeline

The ``Tokenizer`` class implements a robust cleaning and tokenization heuristic including :
A semantic cleaning by removing structural artifacts such as chapter titles and non-standard punctuation.
Then a punctuation-aware tokenization preventing the model from treating "maison" and "maison." as different entities, significantly reducing vocabulary sparsity and preventing overfitting.
Eventually a voacabulary mapping to integers through bidirectional dictionaries (``word_to_index`` and ``index_to_word``)

### Dataset engineering
The DatasetBuilder transforms the tokenized sequence into a supervised learning task using a sliding window approach. 
For a given ``WINDOW_SIZE`` the model learns to predict the next token based on the previous context. 
The data is then transformed into ``TensorDataset``.

### Neural Network Structure
The architecture consists of three main components: 
The model first contains an embedding layer. The embedding layer is not just a static mapping, It is a learnable lookup table. Through backpropagation, the model learns a latent semantic space where words with similar syntactic or semantic functions are represented by nearby vectors. The larger the vector, the better the model can create links between related words, but il also increase the risk of overfitting due to the increased number of trainable parameters.

The second is layer is a recurrent layer. 
I experimented severals model such as a simple RNN with ReLU activation, a LSTM units to mitigate the vanishing gradient problem, and GRU. 

The last layer is a linear decoder. It maps the hidden state back to the vocabulary size to produce logits for each possible next word.

## Text generation strategy
The generation module implements stochastic deconding to ensure linguistic variety.
A temperature parameter is used to sharpen or flatten the softmax probability distribution, balancing coherence and creativity.
Instead of a "gready search" (choosing the most likely word), the model samples from the distribution using torch.multionomial, producing more natural and less repetitive text.

## Results 
The following texts were generated after training for several epochs on Victor Hugo's *Les Misérables*. Both models used a ``WINDOW_SIZE`` of 14, an ``EMBEDDING_DIM`` of 256 and a hidden layer size of 256.

RNN generation :
"La maison n'avait pas des cinq ans attachés à des petits bras maigres avec un arrosoir de fer blanc peint en rose à la prose . Il n'avait rien à dire commis . Allons , vite! Il fut assez éloquent . On pourrait dire passer par toute petite le loisir de sa condamnation et les gens raisonnables ; locutions favorites de l'âge dans les profondeurs des associés trois fois , ni gendarmes et à Berlin . La mère qui était près d'une femme dans cette sainte sur coup elle ne semblaient rien à redouter , pourvu , a mérité les galères dans la chambre plus haut . Les trois hommes étaient plus expérimentées , plus insouciantes toutes ces particularités , et il dit en souriant , on travaille toujours , dégringolaient aux montagnes russes de misère . Quant jadis piqua des témoins , renvoyé à l'oeuvre . Elle était sans barreaux , donnait sur sa chaise et ferma orgueilleusement les deux choses , la greffe incompréhensible des amours successifs sur la tête . Du reste la vénèrent dans la rue . Quelle mains lui parut près de la Méduse qui trouve sa figure était une sorte d'inquiétude . Il se fit d'ajouter"

LSTM generation :
"La maison douce qui n'a point de limite . Le vieillard , trois avec une sorte d'aspiration vers tous : Blachevelle , tu as votre enfant quand elle peignait avec un respect profond . Une fête partout! Le rossignol est quelquefois que ces messieurs , reprit Favourite ; je veux bien ? N'a t elle ? Je suis rentré dans ma chambre , et j'entrai j'ai été chassé dans ma vie , dans cette obscure caverne , des routes suspectes ni de pain noir de laine bourrue , avec un air penché qu'elle devait être plus longtemps et en planches qui y avait tourné vers la porte du presbytère . Au fond le paralyse . Allez vous asseoir , nous n'avons qu'une robe en devant cette femme , c'est l'exception ; les enfants qui vont aux femmes pitié . Dans ce mémoire figuraient pour faire sauter le résultat je ne souhaite pas me continuellement quelque temps . Ce que je ne peux pas être secs depuis je ne sais quel sommeil qu'il n'eût point à pâlir . Jean Valjean fit le salut militaire . Monseigneur.. . Je passais votre pied . La soeur Simplice rougit légèrement ; nous tenons à ce trajet"

## Analysis 
The transition from a RNN to an LSTM architecture shows a significant leap in local syntactic consistency (LSTM mitigates,the vanishing gradient problem by introducing cell state).
While the RNN model respects basic French grammar in short sequences ("petit bras maigres") it suffers from semantic drift. The sentences are syntactically correct but logiccaly disjointed, it reflects a lack of long-range dependency tracking. 
Despite the LSTM's ability to remember context better than a RNN, the generated text suffers also from semantic drift. This sequence "Je suis rentré dans ma chambre, et j'entrai j'ai été chassé..." has captured the probabilistic transition between "room" and "entered" but it lacks a "global state".

A window of 14 tokens is a "mid-range" context. It is sufficient to maintain local grammatical agreement (gender, number) but insufficient to resolve long-range semantic dependencies (ex remembering the initial subject of a long metaphorical description).
This illustrates the probleme of saliency. LSTM must compress a sequence of inputs suchs as the 14 window used into a single fixed size hidden vector, which often causes the model to lose track of critical semantic anchors over time (such as pronouns). To resolve this, transformers use self attention mechanisms and prioritize salient information regardless of its distance within the context window.

## An ongoing project 
This repository represents the V1 implementation of the Next Word Predictor. While this version establishes the core pipeline, from custom tokenization to recurrent modeling, the project is part of an ongoing development cycle with the following objectives :
- Use of Gated Recurrent Unit (GRU) and attention based mechanism such as transformers.
- Expanding the corpus beyond *Les Misérables* to improve model's generalization.
- A comprehensive LaTex paper is forthcoming with a deeper analysis.
