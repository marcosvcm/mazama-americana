import random


def calculate_profit(tour, distance_matrix, bonuses):
	"""
	Calculates the net profit of a given tour from scratch.
	
	Serves as the objective fitness function for evaluation. Profit is 
	defined as the sum of unique node bonuses visited minus the total 
	distance traveled.
	"""
	total_bonus = sum(bonuses[node] for node in set(tour))
	total_distance = sum(
		distance_matrix[tour[i]][tour[i+1]] 
		for i in range(len(tour) - 1)
	)
	return total_bonus - total_distance

def move_2opt(tour, best_profit, distance_matrix):
	"""
	Applies an internal routing optimization via 2-Opt edge inversion updates.
	
	Reverses a segment of the tour sequence if the alteration reduces the 
	overall travel cost. Returns an improvement flag, the modified path, 
	and the updated objective profit value.
	"""
	n = len(tour)
	if n <= 4: 
		return False, tour, best_profit
		
	for i in range(1, n - 2):
		for j in range(i + 1, n - 1):
			u, i_node = tour[i - 1], tour[i]
			j_node, v = tour[j], tour[j + 1]
			
			old_edges = distance_matrix[u][i_node] + distance_matrix[j_node][v]
			new_edges = distance_matrix[u][j_node] + distance_matrix[i_node][v]
			delta_profit = -(new_edges - old_edges)
			
			if delta_profit > 0:
				new_tour = tour[:i] + tour[i:j+1][::-1] + tour[j+1:]
				return True, new_tour, best_profit + delta_profit
	return False, tour, best_profit

def move_or_opt(tour, best_profit, distance_matrix):
	"""
	Applies localized routing shifts via Or-Opt single-node relocation.
	
	Dislodges an internal node from its current index and inserts it into a 
	more profitable position within the tour layout.
	"""
	n = len(tour)
	if n <= 3: 
		return False, tour, best_profit
	
	for i in range(1, n - 1):
		target = tour[i]
		u, v = tour[i - 1], tour[i + 1]
		
		rem_old = distance_matrix[u][target] + distance_matrix[target][v]
		rem_new = distance_matrix[u][v]
		
		for j in range(1, n):
			if j == i or j == i + 1: 
				continue
				
			j_prev, j_next = tour[j - 1], tour[j]
			ins_old = distance_matrix[j_prev][j_next]
			ins_new = distance_matrix[j_prev][target] + distance_matrix[target][j_next]
			
			delta_profit = -((rem_new - rem_old) + (ins_new - ins_old))
			if delta_profit > 0:
				new_tour = list(tour)
				node = new_tour.pop(i)
				if j > i:
					new_tour.insert(j - 1, node)
				else:
					new_tour.insert(j, node)
				return True, new_tour, best_profit + delta_profit
	return False, tour, best_profit

def move_int_ext_swap(tour, best_profit, distance_matrix, bonuses, all_nodes):
	"""
	Exchanges an active node within the tour with an unvisited external node.
	
	Evaluates whether substituting a currently visited location for an unvisited 
	one improves net yield through higher bonuses or reduced distance overhead.
	"""
	visited = set(tour)
	unvisited = [n for n in all_nodes if n not in visited]
	n = len(tour)
	if n <= 2 or not unvisited: 
		return False, tour, best_profit
	
	for i in range(1, n - 1):
		node_out = tour[i]
		u, v = tour[i - 1], tour[i + 1]
		old_edges = distance_matrix[u][node_out] + distance_matrix[node_out][v]
		
		for node_in in unvisited:
			new_edges = distance_matrix[u][node_in] + distance_matrix[node_in][v]
			delta_profit = (bonuses[node_in] - bonuses[node_out]) - (new_edges - old_edges)
			
			if delta_profit > 0:
				new_tour = list(tour)
				new_tour[i] = node_in
				return True, new_tour, best_profit + delta_profit
	return False, tour, best_profit

def move_deletion(tour, best_profit, distance_matrix, bonuses):
	"""
	Removes a node from the tour path to improve overall profitability.
	
	Evaluates whether removing a location saves more on travel distance costs 
	than it forfeits in prize collections.
	"""
	n = len(tour)
	if n <= 2: 
		return False, tour, best_profit
		
	for i in range(1, n - 1):
		u, target, v = tour[i - 1], tour[i], tour[i + 1]
		old_edges = distance_matrix[u][target] + distance_matrix[target][v]
		new_edge = distance_matrix[u][v]
		
		delta_profit = -bonuses[target] - (new_edge - old_edges)
		if delta_profit > 0:
			new_tour = tour[:i] + tour[i+1:]
			return True, new_tour, best_profit + delta_profit
	return False, tour, best_profit

def move_insertion(tour, best_profit, distance_matrix, bonuses, all_nodes):
	"""
	Inserts a previously unvisited node into the active tour routing context.
	
	Scans the external candidate pool to identify locations where the assigned 
	bonus outpaces the sequential edge insertion distance cost.
	"""
	visited = set(tour)
	unvisited = [n for n in all_nodes if n not in visited]
	n = len(tour)
	
	for node in unvisited:
		for i in range(1, n):
			u, v = tour[i - 1], tour[i]
			old_edge = distance_matrix[u][v]
			new_edges = distance_matrix[u][node] + distance_matrix[node][v]
			
			delta_profit = bonuses[node] - (new_edges - old_edge)
			if delta_profit > 0:
				new_tour = tour[:i] + [node] + tour[i:]
				return True, new_tour, best_profit + delta_profit
	return False, tour, best_profit

def local_search(tour, initial_profit, distance_matrix, bonuses, all_nodes):
	"""
	Manages the Variable Neighborhood Descent (VND) local search process.
	
	Coordinates multiple local neighborhoods sequentially in a prioritized 
	hierarchy. Restarts from the baseline neighborhood whenever any operator 
	yields a superior local configuration.
	"""
	current_tour = list(tour)
	best_profit = initial_profit
	
	while True:
		# Neighborhood Phase A: Node Deletion (Subset Contraction)
		improved, current_tour, best_profit = move_deletion(current_tour, best_profit, distance_matrix, bonuses)
		if improved: continue
		
		# Neighborhood Phase B: Node Insertion (Subset Expansion)
		improved, current_tour, best_profit = move_insertion(current_tour, best_profit, distance_matrix, bonuses, all_nodes)
		if improved: continue

		# Neighborhood Phase C: Internal/External Node Swap (Structural Alignment)
		improved, current_tour, best_profit = move_int_ext_swap(current_tour, best_profit, distance_matrix, bonuses, all_nodes)
		if improved: continue

		# Neighborhood Phase D: 2-Opt Edge Inversion (Sequence Routing)
		improved, current_tour, best_profit = move_2opt(current_tour, best_profit, distance_matrix)
		if improved: continue
		
		# Neighborhood Phase E: Or-Opt Segment Shifting (Localized Realignment)
		improved, current_tour, best_profit = move_or_opt(current_tour, best_profit, distance_matrix)
		if improved: continue
		
		break  # Terminate when a global local optimum across all neighborhood definitions is reached
		
	return current_tour, best_profit

def generate_random_tour(all_nodes, depot):
	"""
	Generates a randomized valid tour configuration for population initialization.
	
	Constructs a path starting and ending at the designated depot containing 
	a randomly sampled subset of available intermediary nodes.
	"""
	tour_length = random.randint(0, len(all_nodes) - 1)
	available_nodes = [n for n in all_nodes if n != depot]
	random_nodes = random.sample(available_nodes, tour_length)
	return [depot] + random_nodes + [depot]

def crossover(parent1, parent2):
	"""
	Executes a sequence-preserving crossover operator to produce a single offspring.
	
	Slices a continuous segment from the first parent and appends remaining 
	unvisited nodes from the second parent to maintain structural validity 
	without duplicating intermediate locations.
	"""
	depot = parent1[0]
	p1_inner = parent1[1:-1]
	p2_inner = parent2[1:-1]
	
	if not p1_inner or not p2_inner:
		return list(parent1) if random.random() > 0.5 else list(parent2)
		
	start = random.randint(0, len(p1_inner) - 1)
	end = random.randint(start + 1, len(p1_inner) + 1)
	child_inner = p1_inner[start:end]
	
	for node in p2_inner:
		if node not in child_inner:
			child_inner.append(node)
			
	return [depot] + child_inner + [depot]

def mutate(tour, current_profit, all_nodes, distance_matrix, bonuses, mutation_rate=0.2):
	"""
	Stochastically mutates a chromosome and calculates the objective value delta.
	
	Explores insertion, deletion, or swapping operators. Updates fitness 
	in O(1) time complexity by computing relative edge changes, avoiding 
	full-tour objective recomputations.
	"""
	if random.random() > mutation_rate:
		return list(tour), current_profit
		
	mutated = list(tour)
	depot = mutated[0]
	inner = mutated[1:-1]
	unvisited = [n for n in all_nodes if n not in inner and n != depot]
	
	if not inner:
		return mutated, current_profit

	mutation_type = random.choice(["insert", "delete", "swap"])
	delta_profit = 0
	
	if mutation_type == "insert" and unvisited:
		node = random.choice(unvisited)
		pos = random.randint(0, len(inner))
		u, v = mutated[pos], mutated[pos + 1]
		
		delta_dist = distance_matrix[u][node] + distance_matrix[node][v] - distance_matrix[u][v]
		delta_profit = bonuses[node] - delta_dist
		mutated.insert(pos + 1, node)
		
	elif mutation_type == "delete" and len(inner) > 1:
		node = random.choice(inner)
		idx = mutated.index(node)
		u, v = mutated[idx - 1], mutated[idx + 1]
		
		delta_dist = distance_matrix[u][v] - (distance_matrix[u][node] + distance_matrix[node][v])
		delta_profit = -bonuses[node] - delta_dist
		mutated.pop(idx)
		
	elif mutation_type == "swap" and len(inner) > 1:
		i, j = random.sample(range(1, len(mutated) - 1), 2)
		if i > j: 
			i, j = j, i
		
		old_edges = (distance_matrix[mutated[i-1]][mutated[i]] + distance_matrix[mutated[i]][mutated[i+1]] +
					 (0 if j == i+1 else (distance_matrix[mutated[j-1]][mutated[j]] + distance_matrix[mutated[j]][mutated[j+1]])))
		
		mutated[i], mutated[j] = mutated[j], mutated[i]
		
		new_edges = (distance_matrix[mutated[i-1]][mutated[i]] + distance_matrix[mutated[i]][mutated[i+1]] +
					 (0 if j == i+1 else (distance_matrix[mutated[j-1]][mutated[j]] + distance_matrix[mutated[j]][mutated[j+1]])))
		
		delta_profit = -(new_edges - old_edges)
		
	return mutated, current_profit + delta_profit

def solve_ptp_ma(ptp_data, pop_size=20, generations=30, mutation_rate=0.2):
	"""
	Solves the Prize-Collecting Traveling Salesperson Problem (PTP) using a 
	hybrid Memetic Algorithm (MA) framework.
	
	Combines population-based evolutionary search mechanics with localized 
	intensification via Variable Neighborhood Descent (VND).
	"""
	nodes = ptp_data["nodes"]
	distance_matrix = ptp_data["distance_matrix"]
	bonuses = ptp_data["bonuses"]
	depot = nodes[0]
	
	# Initialize baseline population tracking and seed local search adjustments
	population = []
	for _ in range(pop_size):
		raw_tour = generate_random_tour(nodes, depot)
		base_profit = calculate_profit(raw_tour, distance_matrix, bonuses)
		opt_tour, opt_profit = local_search(raw_tour, base_profit, distance_matrix, bonuses, nodes)
		population.append((opt_tour, opt_profit))

	best_member = max(population, key=lambda ind: ind[1])
	best_overall_tour, best_overall_profit = best_member[0], best_member[1]
	
	# Core Generational Evolution Loop
	for gen in range(generations):
		# Carry forward the highest-performing chromosome unchanged via elitism
		elite_individual = max(population, key=lambda ind: ind[1])
		new_population = [(list(elite_individual[0]), elite_individual[1])]
		
		while len(new_population) < pop_size:
			# Select first parent candidate via Tournament Selection (Size = 3)
			p1_candidate = max(random.sample(population, 3), key=lambda ind: ind[1])[0]
			
			# Filter mating pool to preserve phenotypic structural diversity
			distinct_pool = [ind for ind in population if ind[0] != p1_candidate]
			p2_pool = distinct_pool if distinct_pool else population
			p2_candidate = max(random.sample(p2_pool, min(3, len(p2_pool))), key=lambda ind: ind[1])[0]
			
			# Execute Recombination
			child = crossover(p1_candidate, p2_candidate)
			child_base_profit = calculate_profit(child, distance_matrix, bonuses)
			
			# Execute Mutation Phase
			mutated_child, _ = mutate(
				child, child_base_profit, nodes, distance_matrix, bonuses, mutation_rate
			)
			mutated_profit = calculate_profit(mutated_child, distance_matrix, bonuses)
			
			# Apply phenotypic improvement via localized optimization (Individual Education)
			optimized_tour, optimized_profit = local_search(
				mutated_child, mutated_profit, distance_matrix, bonuses, nodes
			)
			new_population.append((optimized_tour, optimized_profit))
			
			# Track absolute global optimum bounds discovered across all epochs
			if optimized_profit > best_overall_profit:
				best_overall_tour = optimized_tour
				best_overall_profit = optimized_profit
				
		population = new_population
		
	return best_overall_tour, best_overall_profit




