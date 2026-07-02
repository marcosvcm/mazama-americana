from mip import Model, MAXIMIZE, BINARY, xsum


def calculate_profit(tour, distance_matrix, bonuses):
	"""
	Calculates the net profit of a given tour.
	
	Profit is defined as the sum of unique node bonuses visited minus 
	the total distance traveled.
	"""
	total_bonus = sum(bonuses[node] for node in set(tour))
	total_distance = sum(distance_matrix[tour[i]][tour[i+1]] for i in range(len(tour) - 1))
	return total_bonus - total_distance

def find_components(nodes, active_edges):
	"""
	Identifies connected components within the graph using Depth-First Search (DFS).
	
	Accepts a subset of nodes and actively selected edges to isolate disconnected 
	subgraphs or localized loops.
	"""
	adj = {i: [] for i in nodes}
	for u, v in active_edges:
		adj[u].append(v)
		adj[v].append(u)
		
	visited = set()
	components = []
	
	for node in nodes:
		if node not in visited:
			# Initialize depth-first traversal for a new connected component
			component = []
			stack = [node]
			while stack:
				curr = stack.pop()
				if curr not in visited:
					visited.add(curr)
					component.append(curr)
					for neighbor in adj[curr]:
						if neighbor not in visited:
							stack.append(neighbor)
			components.append(component)
	return components

def solve_ptp_branch_and_cut(ptp_data):
	"""
	Solves the Prize-Collecting Traveling Salesperson Problem (PTP) exactly 
	using a Mixed-Integer Linear Programming (MILP) Branch-and-Cut approach.
	
	Iteratively solves the linear relaxation and dynamically appends subtour 
	elimination constraints (cuts) until a single, continuous tour is verified.
	"""
	nodes = ptp_data["nodes"]
	distance_matrix = ptp_data["distance_matrix"]
	bonuses = ptp_data["bonuses"]
	depot = nodes[0]
	
	# Initialize the Mixed-Integer Linear Programming Model
	model = Model(name="PTP_Branch_and_Cut", sense=MAXIMIZE)
	model.verbose = 0          # Suppress detailed solver telemetry logs
	model.max_seconds = 300    # Set a 5-minute hard timeout optimization limit
	model.preprocess = 0
	
	# --- Decision Variables ---
	
	# y[i] = 1 if node i is selected in the tour, 0 otherwise
	y = {i: model.add_var(var_type=BINARY, name=f"y_{i}") for i in nodes}
	
	# x[i][j] = 1 if edge (i,j) is active. Enforced i < j for an undirected formulation.
	x = {}
	for i in nodes:
		for j in nodes:
			if i < j:
				x[(i, j)] = model.add_var(var_type=BINARY, name=f"x_{i}_{j}")

	# Boundary Condition: Enforce depot inclusion in the optimal subset
	model += y[depot] == 1
	
	# Formulation Objective: Maximize net yield (Visited Bonuses - Travel Costs)
	model.objective = (
		xsum(bonuses[i] * y[i] for i in nodes) - 
		xsum(distance_matrix[i][j] * x[(i, j)] for (i, j) in x)
	)

	# Degree Constraints: Every active node must possess a vertex degree of exactly 2
	for i in nodes:
		edges_connected_to_i = []
		for j in nodes:
			if i < j:
				edges_connected_to_i.append(x[(i, j)])
			elif i > j:
				edges_connected_to_i.append(x[(j, i)])
		model += xsum(edges_connected_to_i) == 2 * y[i]

	# --- Cut Generation Loop (Subtour Elimination) ---
	while True:
		model.optimize()
		
		# Extract operational edges based on the binary integer threshold
		active_edges = []
		for (i, j) in x:
			if x[(i, j)].x > 0.5:
				active_edges.append((i, j))
				
		# Resolve the graph into its disconnected components
		components = find_components(nodes, active_edges)
		
		# Filter components to include only nodes chosen by the optimizer
		visited_components = [c for c in components if any(y[node].x > 0.5 for node in c)]

		subtours_found = False
		for comp in visited_components:
			# If a component does not contain the depot, it represents an invalid subtour loop
			if depot not in comp:
				subtours_found = True
				
				# Establish a pivot node 'k' to linearize the subtour relaxation constraint
				k = comp[0]
				
				# Dynamic Cut: Limit internal edges to break structural cycles
				model += xsum(x[(i, j)] for i in comp for j in comp if i < j) <= xsum(y[i] for i in comp if i != k)
				
		# Terminate optimization if the solution contains no disconnected sub-tours
		if not subtours_found:
			break

	# --- Solution Reconstruction ---
	optimal_tour = [depot]
	current_node = depot
	visited_edges = set()
	
	# Sequentially traverse the active edge matrix to reconstruct the final ordered path
	while True:
		next_node = None
		for j in nodes:
			if current_node < j and x[(current_node, j)].x > 0.5 and (current_node, j) not in visited_edges:
				next_node = j
				visited_edges.add((current_node, j))
				break
			elif current_node > j and x[(j, current_node)].x > 0.5 and (j, current_node) not in visited_edges:
				next_node = j
				visited_edges.add((j, current_node))
				break
		
		if next_node is None or next_node == depot:
			optimal_tour.append(depot)
			break
		else:
			optimal_tour.append(next_node)
			current_node = next_node

	# Fallback default: If no intermediate nodes were visited, output a baseline depot loop
	if len(optimal_tour) == 1:
		optimal_tour = [depot, depot]

	exact_profit = model.objective_value
	return optimal_tour, exact_profit




