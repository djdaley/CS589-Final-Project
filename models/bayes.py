import numpy as np
import random

import re
import pandas as pd
from nltk.corpus import stopwords
import nltk

class Bayes:
    def __init__(self, alpha=0, log=False):
        if not log and alpha!=0:
            raise ValueError('alpha must be 0 if log is false.')
        self.alpha = alpha
        self.log = log

    def prob_vector(self, lst2d): # Given 2d list of words, return a vector of probabilities that each word in the vocabulary appears.
        vocab_count = {w : 0 for w in self.vocab}
        word_cnt = 0
        for com in lst2d:
            for w in com:
                vocab_count[w] += 1
                word_cnt += 1
        # return list(vocab_count.keys()) == self.vocab # true, dict maintains order of list
        x = (np.array([int(i) for i in vocab_count.values()]) + self.alpha) / (word_cnt + self.alpha*len(self.vocab))
        return np.log(x) if self.log else x

    def count_words_2d(self, lst2d): # Given 2d list of words, return count (not unique)
        return sum(len(doc) for doc in lst2d)

    def fit(self, pos, neg, vocab):
        self.vocab = list(vocab)
        self.vocab_index = {word: index for index, word in enumerate(self.vocab)}

        p = len(pos)
        n = len(neg)
        if self.log:
            self.pos_prob = np.log(p / (p+n))
            self.neg_prob = np.log(n / (p+n))
        else:
            self.pos_prob = p/(p+n)
            self.neg_prob = n/(p+n)

        self.pos_prob_vector = self.prob_vector(pos)
        self.neg_prob_vector = self.prob_vector(neg)

        self.pos_laplace_denom = self.count_words_2d(pos) + self.alpha * len(self.vocab)
        self.neg_laplace_denom = self.count_words_2d(neg) + self.alpha * len(self.vocab)

        return self

    def bin_vector(self, doc): # takes list of words, returns binomial vector of length(|V|) representing doc
        doc_words = set(doc)
        return np.array([1 if w in doc_words else 0 for w in self.vocab])
    
    def bin_matrix(self, lst2d): # takes 2d list of words, returns multinomial 2d array representing words
        return np.array([self.bin_vector(l) for l in lst2d])

    def calc_probabilities(self, doc):
        word_indices = [
            self.vocab_index[word]
            for word in set(doc)
            if word in self.vocab_index
        ]

        unseen_word_cnt = len([w for w in set(doc) if w not in self.vocab_index])
        if self.log:
            pos_laplace_term = 0 if unseen_word_cnt == 0 else unseen_word_cnt * np.log(self.alpha / self.pos_laplace_denom)
            neg_laplace_term = 0 if unseen_word_cnt == 0 else unseen_word_cnt * np.log(self.alpha / self.neg_laplace_denom)
            pos = self.pos_prob + self.pos_prob_vector[word_indices].sum() + pos_laplace_term
            neg = self.neg_prob + self.neg_prob_vector[word_indices].sum() + neg_laplace_term
        else: # Laplace smoothing only used with log probabilities
            pos = self.pos_prob * product(self.pos_prob_vector[word_indices])
            neg = self.neg_prob * product(self.neg_prob_vector[word_indices])

        return pos, neg

    def predict_one(self, doc):
        pos, neg = self.calc_probabilities(doc)
        if (pos > neg):
            return 'positive'
        elif neg > pos:
            return 'negative'
        else: # tie
            print('Tie!')
            return 'positive' if (random.random() > 0.5) else 'negative'

    def predict(self, X):
        return np.array([self.predict_one(doc) for doc in X])

# Helpers
REPLACE_NO_SPACE = re.compile(r"[._;:!*`¦\'?,\"()\[\]]")
REPLACE_WITH_SPACE = re.compile(r"(<br\s*/><br\s*/>)|(\-)|(\/)")
nltk.download('stopwords')

def product(x):
    p = 1
    for i in x:
        p = p*i
    return p

def preprocess_text(text):
    stop_words = set(stopwords.words('english'))
    text = REPLACE_NO_SPACE.sub("", text)
    text = REPLACE_WITH_SPACE.sub(" ", text)
    text = re.sub(r'\d+', '', text)
    text = text.lower()
    words = text.split()
    return [w for w in words if w not in stop_words]

def load_training_set(percentage_positives, percentage_negatives):
    vocab = set()
    positive_instances = []
    negative_instances = []

    df = pd.read_csv('data\\train-positive.csv')
    for _, contents in df.iterrows():
        contents = contents['reviewText']
        if random.random() > percentage_positives:
            continue
        contents = preprocess_text(contents)
        positive_instances.append(contents)
        vocab = vocab.union(set(contents))

    df = pd.read_csv('data\\train-negative.csv')
    for _, contents in df.iterrows():
        contents = contents['reviewText']
        if random.random() > percentage_negatives:
            continue
        contents = preprocess_text(contents)
        negative_instances.append(contents)
        vocab = vocab.union(set(contents))

    return positive_instances, negative_instances, vocab


def load_test_set(percentage_positives, percentage_negatives):
    positive_instances = []
    negative_instances = []

    df = pd.read_csv('data\\test-positive.csv')
    for _, contents in df.iterrows():
        contents = contents['reviewText']
        if random.random() > percentage_positives:
            continue
        contents = preprocess_text(contents)
        positive_instances.append(contents)
    df = pd.read_csv('data\\test-negative.csv')
    
    for _, contents in df.iterrows():
        contents = contents['reviewText']
        if random.random() > percentage_negatives:
            continue
        contents = preprocess_text(contents)
        negative_instances.append(contents)

    return positive_instances, negative_instances