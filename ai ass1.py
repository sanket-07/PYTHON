from collections import deque

def bfs(graph, start):
    visited = set()
    queue = deque([start])

    visited.add(start)

    while queue:
        node = queue.popleft()
        print(node, end=" ")

        for neighbor in graph[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

# Graph representation
graph = {
    'A': ['B', 'C'],
    'B': ['D', 'E'],
    'C': ['F'],
    'D': [],
    'E': [],
    'F': []
}

print("BFS Traversal:")
bfs(graph, 'A')


import networkx as nx
import matplotlib.pyplot as plt

G = nx.Graph()
edges = [('A','B'), ('A','C'), ('B','D'), ('B','E'), ('C','F')]
G.add_edges_from(edges)

pos = nx.spring_layout(G)
nx.draw(G, pos, with_labels=True)
plt.title("BFS Tree Graph")
plt.show()


bfs_edges = list(nx.bfs_edges(G, source='A'))
T = nx.Graph()
T.add_edges_from(bfs_edges)

nx.draw(T, pos, with_labels=True, node_color="lightblue")
plt.title("BFS Traversal Graph")
plt.show()

