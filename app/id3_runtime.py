"""Pure-python scoring for the exported ID3 tree.

The tree built by bank_id3.ID3Classifier is nothing but nested dictionaries, so
it is exported as JSON rather than pickled. That keeps the deployed app free of
any dependency on the training code: this module needs only the standard
library, and the walk below is the same one the classifier performs.
"""
from __future__ import annotations


def predict_one(root, row):
    """Walk the tree for one mapping of feature name -> category string.

    Returns (probability_of_yes, used_fallback, path). A category never seen at
    a node stops the walk and backs off to that node's own training class
    frequencies, exactly as during training.
    """
    node = root
    path, fallback = [], False
    while node.get("feature") is not None:
        feature = node["feature"]
        value = str(row[feature])
        children = node["children"]
        if value not in children:
            fallback = True
            break
        path.append({"feature": feature, "value": value,
                     "rows": node["n"], "p_yes": node["p_yes"]})
        node = children[value]
    return float(node["p_yes"]), fallback, path


def predict_proba(root, frame):
    """Probability of yes for every row of a prepared feature frame."""
    return [predict_one(root, record)[0] for record in frame.to_dict("records")]
