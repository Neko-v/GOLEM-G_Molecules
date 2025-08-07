from golem.core.dag.linked_graph import LinkedGraph
from golem.core.dag.linked_graph_node import LinkedGraphNode
from copy import deepcopy

n1 = LinkedGraphNode(content={'name': 'a'})
n2 = LinkedGraphNode(content={'name': 'b'}, nodes_from=[n1])
g = LinkedGraph(n2)
print("\n1. Original Graph")
print("Deepth: ", g.depth)  # 2
print("Is acyclic: ", g.depth != -1)  # True

# Make a ring
g.connect_nodes(n2, n1)
print("\n2. After make a ring")
print("Deepth: ", g.depth)  # -1
print("Is acyclic: ", g.depth != -1)  # False

# Deepcopy & Hash
g2 = deepcopy(g)
print("\n3. Copy validation")
print("Hash equality: ", g == g2)
print("Object equality: ", g is g2)  # False
