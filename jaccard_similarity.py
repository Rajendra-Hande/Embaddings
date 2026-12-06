# Jaccard similarity is a measure of similarity between two sets, 
# defined as the size of the intersection divided by the size of the union 
# of the sets.

# J(A,B)= |A ∩ B| / |A ∪ B|

def jaccard_similarity(text1, text2):
    """
    Calculate the Jaccard similarity between two sets.

    Parameters:
    set1 (set): The first set.
    set2 (set): The second set.

    Returns:
    float: The Jaccard similarity between the two sets.
    """
    set1 = set(text1.lower().split())
    set2 = set(text2.lower().split())
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    
    if union == 0:
        return 0.0  # Avoid division by zero if both sets are empty
    
    return intersection / union



text1 = "I want to learn python programming"
text2 = "I want to learn java programming"
result = jaccard_similarity(text1, text2)
print(f"Jaccard Similarity: {result:.2f}")

