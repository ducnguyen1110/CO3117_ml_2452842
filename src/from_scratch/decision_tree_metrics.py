import numpy as np


def entropy(y: np.ndarray) -> float:

    if len(y) == 0:
        return 0.0

    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)   #proba yes / no
    probabilities = np.clip(probabilities, 1e-15, 1.0) # make it in range
    res = -np.sum(probabilities*np.log2(probabilities)) #incase of log2(prob) = 0   
    return float(res)


def information_gain(y: np.ndarray, y_left: np.ndarray, y_right: np.ndarray):
    n = len(y)
    if n == 0 or len(y_left) + len(y_right) != n:
        return 0.0

    parent_entropy = entropy(y)
    left_entropy = entropy(y_left)
    right_entropy = entropy(y_right)
    weight_left = len(y_left)/n
    weight_right = len(y_right)/n

    ig = parent_entropy - (weight_left * left_entropy + weight_right * right_entropy)
    return ig

    
    
  
