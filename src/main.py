"""
Main Script
-----------
This script loads the housing dataset, prepares the data,
and uses the Bayesian classifier to predict price categories.
"""

import pandas as pd
from src.bayesian_classifier import bayesian_classifier

if __name__ == '__main__':
    # Path to dataset (update if using a different location)
    path = "data/Housing.csv"

    # Load dataset
    file = pd.read_csv(path)

    # Extract relevant columns
    price = list(file["price"])
    bedrooms = list(file["bedrooms"])

    # Threshold price = 40,00,000
    threshold = 4 * (10 ** 6)

    # Split data into two classes
    bedrooms_class_0, bedrooms_class_1 = [], []
    for i in range(len(price)):
        if price[i] >= threshold:
            price[i] = 1
            bedrooms_class_1.append(bedrooms[i])
        else:
            price[i] = 0
            bedrooms_class_0.append(bedrooms[i])

    # Example prediction
    given_bedrooms = 3
    result = bayesian_classifier(price, bedrooms_class_0, bedrooms_class_1, given_bedrooms)
    print(result)
