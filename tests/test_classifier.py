"""
Unit tests for Bayesian Classifier
"""

import pytest
from src.bayesian_classifier import bayesian_classifier

def test_simple_case():
    price = [0, 0, 1, 1]
    class_0 = [2, 3]
    class_1 = [3, 4]
    result = bayesian_classifier(price, class_0, class_1, 3)
    assert "Predicted" in result
