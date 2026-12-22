"""Tiny multinomial Naive Bayes router. Training data never includes case labels."""

import math
import re
from collections import Counter


def tokens(text):
    return re.findall(r"[a-z]+", text.lower())


def fit(training, languages):
    counts = {}
    priors = Counter()
    for lang in languages:
        for label, messages in training[lang].items():
            priors[label] += len(messages)
            counts.setdefault(label, Counter()).update(
                word for message in messages for word in tokens(message)
            )
    vocab = set().union(*counts.values())

    def predict(text):
        words = [word for word in tokens(text) if word in vocab]

        def score(label):
            counts_for_label = counts[label]
            denominator = counts_for_label.total() + len(vocab)
            log_prior = math.log(priors[label] / priors.total())
            return log_prior + sum(
                math.log((counts_for_label[word] + 1) / denominator)
                for word in words
            )

        # A tied score defaults to the earliest label in the training data.
        return max(counts, key=score)

    return predict
