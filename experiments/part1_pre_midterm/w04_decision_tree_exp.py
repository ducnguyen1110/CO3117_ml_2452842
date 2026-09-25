import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score

def run_pruning_experiment():
  
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=6,
        n_classes=2,
        flip_y=0.15, 
        random_state=42
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    
    full_tree = DecisionTreeClassifier(random_state=42)
    full_tree.fit(X_train, y_train)
    
    train_f1_full = f1_score(y_train, full_tree.predict(X_train), average='macro')
    val_f1_full = f1_score(y_val, full_tree.predict(X_val), average='macro')

    pruned_tree = DecisionTreeClassifier(
        max_depth=4, 
        min_samples_leaf=10, 
        random_state=42
    )
    pruned_tree.fit(X_train, y_train)
    
    train_f1_pruned = f1_score(y_train, pruned_tree.predict(X_train), average='macro')
    val_f1_pruned = f1_score(y_val, pruned_tree.predict(X_val), average='macro')

    print("=== DECISION TREE PRUNING COMPARISON ===")
    print(f"Full Tree (Overfitting):    Train F1 = {train_f1_full:.4f} | Val F1 = {val_f1_full:.4f}")
    print(f"Pruned Tree (Generalizing): Train F1 = {train_f1_pruned:.4f} | Val F1 = {val_f1_pruned:.4f}")

if __name__ == "__main__":
    run_pruning_experiment()