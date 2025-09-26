"""
Bayesian Classifier Module
--------------------------
This module implements a simple Naive Bayesian classifier to classify
house prices into two categories based on the number of bedrooms:
    - Class 0: Price < 40,00,000
    - Class 1: Price >= 40,00,000
"""

def bayesian_classifier(price, bedroom_class_0, bedroom_class_1, given_bedrooms):
    """
    Classify house price based on number of bedrooms using Naive Bayes.

    Parameters:
        price (list): Encoded price list (0 = low, 1 = high).
        bedroom_class_0 (list): Bedrooms in houses priced < 40,00,000.
        bedroom_class_1 (list): Bedrooms in houses priced >= 40,00,000.
        given_bedrooms (int): Number of bedrooms for prediction.

    Returns:
        str: Classification result.
    """

    # Prior probabilities P(Class 0) and P(Class 1)
    prior = [price.count(0) / len(price), price.count(1) / len(price)]

    # Likelihoods P(X | Class)
    likelihoods = [
        bedroom_class_0.count(given_bedrooms) / len(bedroom_class_0),
        bedroom_class_1.count(given_bedrooms) / len(bedroom_class_1)
    ]

    # Evidence P(X)
    evidence = prior[0] * likelihoods[0] + prior[1] * likelihoods[1]

    # Posterior probabilities using Bayes' theorem
    prob_class_0 = (likelihoods[0] * prior[0]) / evidence
    prob_class_1 = (likelihoods[1] * prior[1]) / evidence

    print("Prior probabilities:", prior)
    print("Likelihoods:", likelihoods)
    print("Evidence:", evidence)
    print("Posterior Probabilities => Class 0:", prob_class_0, ", Class 1:", prob_class_1)

    # Classification decision
    if prob_class_0 > prob_class_1:
        return "Predicted: Price < 40,00,000"
    else:
        return "Predicted: Price >= 40,00,000"
