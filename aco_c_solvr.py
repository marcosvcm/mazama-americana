import random


def calculate_profit(tour, distance_matrix, bonuses):
	"""
	Calculates the total net profit of a given tour.
	
	Profit is defined as the sum of unique node bonuses visited 
	minus the total distance traveled.
	"""
	total_bonus = sum(bonuses[node] for node in set(tour))
	total_distance = sum(
		distance_matrix[tour[i]][tour[i+1]] 
		for i in range(len(tour) - 1)
	)
	return total_bonus - total_distance

def solve_ptp_aco(ptp_data, num_ants=20, iterations=50, alpha=1.0, beta=2.0, 
				  evaporation_rate=0.1, Q=0.01, tau_0=1.0):
	"""
	Solves the Prize-Collecting Traveling Salesperson Problem (PTP) using a 
	Max-Min Ant System (MMAS) hybrid Ant Colony Optimization algorithm.

	Features a detour-based heuristic, elitist reinforcement, and dynamic 
	pheromone bounding. Local pheromone updates are omitted.
	"""
	nodes = ptp_data["nodes"]
	distance_matrix = ptp_data["distance_matrix"]
	bonuses = ptp_data["bonuses"]
	depot = nodes[0]
	n_nodes = len(nodes)
	
	num_elite = max(1, int(0.2 * num_ants))
	
	# Map nodes to indices to leverage contiguous 2D lists for 
	# pheromone tracking instead of nested dictionaries.
	node_to_idx = {node: idx for idx, node in enumerate(nodes)}
	tau = [[tau_0 for _ in range(n_nodes)] for _ in range(n_nodes)]
	
	best_overall_tour = [depot, depot]
	best_overall_profit = calculate_profit(best_overall_tour, distance_matrix, bonuses)
	
	# Core Evolution Loop
	for iteration in range(iterations):
		
		ant_tours = []
		ant_profits = []
		
		# Phase 1: Tour Construction
		for ant in range(num_ants):
			tour = [depot]
			
			# Maintain unvisited nodes in a set for O(1) lookups and removals
			unvisited = set(nodes)
			unvisited.remove(depot)
			
			current_node = depot
			current_profit = bonuses[depot] 
			
			while True:
				# Valid transitions include remaining unvisited nodes and the depot
				choices = list(unvisited)
				if current_node != depot:
					choices.append(depot)
				
				if not choices:
					if current_node != depot:
						delta_dist = distance_matrix[current_node][depot]
						current_profit -= delta_dist
						tour.append(depot)
					break
					
				probabilities = []
				for next_node in choices:
					u_idx = node_to_idx[current_node]
					v_idx = node_to_idx[next_node]
					pheromone = tau[u_idx][v_idx]
					
					if next_node == depot:
						delta_dist = distance_matrix[current_node][depot]
					else:
						delta_dist = (distance_matrix[current_node][next_node] + 
									  distance_matrix[next_node][depot] - 
									  distance_matrix[current_node][depot])
					
					# Apply smoothing to prevent division-by-zero singularities
					delta_dist = max(0.0, delta_dist)
					heuristic = bonuses[next_node] / (delta_dist + 1.0)
					
					prob = (pheromone ** alpha) * (heuristic ** beta)
					probabilities.append(prob)
				
				# Use C-optimized random.choices for weighted selection
				sum_probs = sum(probabilities)
				if sum_probs == 0:
					chosen_node = random.choice(choices)
				else:
					chosen_node = random.choices(choices, weights=probabilities, k=1)[0]
							
				step_dist = distance_matrix[current_node][chosen_node]
				step_bonus = bonuses[chosen_node] if chosen_node != depot else 0
				current_profit += (step_bonus - step_dist)
				
				tour.append(chosen_node)
				if chosen_node == depot:
					break 
				else:
					unvisited.remove(chosen_node)
					current_node = chosen_node
			
			ant_tours.append(tour)
			ant_profits.append(current_profit)
			
			if current_profit > best_overall_profit:
				best_overall_tour = list(tour)
				best_overall_profit = current_profit
				
		# Phase 2: Elitist Pheromone Reinforcement
		
		# Global Evaporation Step
		for u in range(n_nodes):
			for v in range(n_nodes):
				tau[u][v] *= (1.0 - evaporation_rate)
				
		# Sort and isolate top performing iterations (top 20%)
		iteration_results = list(zip(ant_tours, ant_profits))
		iteration_results.sort(key=lambda x: x[1], reverse=True)
		elite_tours = iteration_results[:num_elite]
		
		# Apply directed reinforcement from elite paths
		for tour, profit in elite_tours:
			if profit > 0:
				deposit_amount = Q * profit
				for i in range(len(tour) - 1):
					u_idx = node_to_idx[tour[i]]
					v_idx = node_to_idx[tour[i+1]]
					tau[u_idx][v_idx] += deposit_amount
				
		# Phase 3: Pheromone Boundary Enforcement (MMAS)
		if best_overall_profit > 0:
			# Analytical upper bound calculation based on geometric series limit
			tau_max = (num_elite * Q * best_overall_profit) / evaporation_rate
			tau_max = max(tau_max, tau_0)  # Safeguard against premature convergence
			tau_min = tau_max / (2.0 * n_nodes)
		else:
			tau_max = tau_0 * 10.0
			tau_min = tau_0 / 10.0

		# Enforce analytical min-max boundaries
		for u in range(n_nodes):
			for v in range(n_nodes):
				if tau[u][v] > tau_max:
					tau[u][v] = tau_max
				elif tau[u][v] < tau_min:
					tau[u][v] = tau_min
					
	return best_overall_tour, best_overall_profit




