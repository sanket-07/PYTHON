def minimax(depth, nodeIndex, isMax, scores, maxDepth):

    if depth == maxDepth:
        return scores[nodeIndex]

    if isMax:
        return max(
            minimax(depth + 1, nodeIndex * 2, False, scores, maxDepth),
            minimax(depth + 1, nodeIndex * 2 + 1, False, scores, maxDepth)
        )
    else:
        return min(
            minimax(depth + 1, nodeIndex * 2, True, scores, maxDepth),
            minimax(depth + 1, nodeIndex * 2 + 1, True, scores, maxDepth)
        )

scores = [3, 5, 2, 9]
treeDepth = 2

print("The optimal value is:", minimax(0, 0, True, scores, treeDepth))
