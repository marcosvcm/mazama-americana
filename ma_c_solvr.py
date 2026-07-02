import random


def calculate_profit(tour, distance_matrix, bonuses):
	"""
	Calculates the net profit of a given tour from scratch.
	
	Serves as the objective fitness function for the genetic algorithm. 
	Profit is defined as the sum of unique node bonuses visited minus 
	the total distance traveled.
	"""
	total_bonus = sum(bonuses[node] for node in set(tour))
	total_distance = sum(
		distance_matrix[tour[i]][tour[i+1]] 
		for i in range(len(tour) - 1)
	)
	return total_bonus - total_distance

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

def solve_ptp_ga(ptp_data, pop_size=20, generations=30, mutation_rate=0.2):
	"""
	Solves the Prize-Collecting Traveling Salesperson Problem (PTP) using a 
	canonical Genetic Algorithm (GA).
	
	Employs tournament selection with duplicate screening, single-child 
	crossover, dynamic localized mutations, and generational elitism.
	"""
	nodes = ptp_data["nodes"]
	distance_matrix = ptp_data["distance_matrix"]
	bonuses = ptp_data["bonuses"]
	depot = nodes[0]
	
	# Initialize candidate population and evaluate baseline fitness metrics
	population = []
	for _ in range(pop_size):
		raw_tour = generate_random_tour(nodes, depot)
		base_profit = calculate_profit(raw_tour, distance_matrix, bonuses)
		population.append((raw_tour, base_profit))

	best_member = max(population, key=lambda ind: ind[1])
	best_overall_tour, best_overall_profit = best_member[0], best_member[1]
	
	# Generational Evolution Loop
	for gen in range(generations):
		# Preserve the highest-performing chromosome unchanged via elitism
		elite_individual = max(population, key=lambda ind: ind[1])
		new_population = [(list(elite_individual[0]), elite_individual[1])]
		
		while len(new_population) < pop_size:
			# Select first parent via Tournament Selection (Size = 3)
			p1_candidate = max(random.sample(population, 3), key=lambda ind: ind[1])[0]
			
			# Enforce phenotypic diversity during selection to mitigate premature convergence
			distinct_pool = [ind for ind in population if ind[0] != p1_candidate]
			p2_pool = distinct_pool if distinct_pool else population
			p2_candidate = max(random.sample(p2_pool, min(3, len(p2_pool))), key=lambda ind: ind[1])[0]
			
			# Recombination Phase
			child = crossover(p1_candidate, p2_candidate)
			child_base_profit = calculate_profit(child, distance_matrix, bonuses)
			
			# Mutation Phase with discrete localized delta updates
			mutated_child, mutated_profit = mutate(
				child, child_base_profit, nodes, distance_matrix, bonuses, mutation_rate
			)
			
			new_population.append((mutated_child, mutated_profit))
			
			# Track the global optimal solution discovered across all generations
			if mutated_profit > best_overall_profit:
				best_overall_tour = mutated_child
				best_overall_profit = mutated_profit
				
		population = new_population
		
	return best_overall_tour, best_overall_profit




