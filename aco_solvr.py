import random
import math

def calculate_profit(tour, distance_matrix, bonuses):
	"""
	Calculates the net profit of a given tour.
	
	Profit is defined as the sum of unique node bonuses visited minus 
	the total distance traveled.
	"""
	total_bonus = sum(bonuses[node] for node in set(tour))
	total_distance = sum(
		distance_matrix[tour[i]][tour[i+1]] 
		for i in range(len(tour) - 1)
	)
	return total_bonus - total_distance

def apply_sa(tour, current_profit, distance_matrix, bonuses, all_nodes_set, 
			 initial_temp=50.0, cooling_rate=0.95, min_temp=0.1):
	"""
	Performs Simulated Annealing (SA) as a local search refinement step.
	
	Stochastically explores three neighborhood operators: Relocate, Drop, 
	and Insert, accepting deteriorating moves using the Metropolis criterion 
	to escape local optima.
	"""
	current_tour = list(tour)
	best_tour = list(tour)
	best_profit = current_profit
	
	T = initial_temp
	
	while T > min_temp:
		# Select neighborhood operator at random
		move_type = random.choice([1, 2, 3])
		new_tour = current_tour[:]
		valid_move = False
		
		# N1: Node Relocate - Shift an internal node to a new position
		if move_type == 1 and len(new_tour) > 3:
			i = random.randint(1, len(new_tour) - 2)
			node = new_tour.pop(i)
			# Ensure the depot remains the fixed start/end point
			j = random.randint(1, len(new_tour) - 1)
			new_tour.insert(j, node)
			valid_move = True
			
		# N2: Node Drop - Remove an internal node from the route
		elif move_type == 2 and len(new_tour) > 2:
			i = random.randint(1, len(new_tour) - 2)
			new_tour.pop(i)
			valid_move = True
			
		# N3: Node Insert - Integrate an unvisited node into the route
		elif move_type == 3:
			unvisited = list(all_nodes_set - set(current_tour))
			if unvisited:
				u_node = random.choice(unvisited)
				i = random.randint(1, len(new_tour) - 1)
				new_tour.insert(i, u_node)
				valid_move = True
				
		# Evaluate move validity and check acceptance criteria
		if valid_move:
			new_profit = calculate_profit(new_tour, distance_matrix, bonuses)
			delta_profit = new_profit - current_profit
			
			# Accept if performance improves or passes the Boltzmann probability threshold
			if delta_profit > 0 or random.random() < math.exp(delta_profit / T):
				current_tour = new_tour
				current_profit = new_profit
				
				# Track the best solution discovered during this local search execution
				if current_profit > best_profit:
					best_tour = list(current_tour)
					best_profit = current_profit
		
		# Apply geometric cooling schedule
		T *= cooling_rate
		
	return best_tour, best_profit

def solve_ptp_aco_sa(ptp_data, num_ants=20, iterations=50, alpha=1.0, beta=2.0, 
					 evaporation_rate=0.1, Q=0.01, tau_0=1.0,
					 sa_initial_temp=50.0, sa_cooling_rate=0.95, sa_min_temp=0.1):
	"""
	Solves the Prize-Collecting Traveling Salesperson Problem (PTP) using a 
	hybrid Memetic Ant Colony Optimization (ACO) and Simulated Annealing (SA) metaheuristic.

	Integrates a detour-based heuristic, elitist reinforcement, dynamic Max-Min 
	pheromone bounds, and localized stochastic neighborhood search.
	"""
	nodes = ptp_data["nodes"]
	distance_matrix = ptp_data["distance_matrix"]
	bonuses = ptp_data["bonuses"]
	depot = nodes[0]
	n_nodes = len(nodes)
	all_nodes_set = set(nodes)
	
	num_elite = max(1, int(0.2 * num_ants))
	node_to_idx = {node: idx for idx, node in enumerate(nodes)}
	tau = [[tau_0 for _ in range(n_nodes)] for _ in range(n_nodes)]
	
	best_overall_tour = [depot, depot]
	best_overall_profit = calculate_profit(best_overall_tour, distance_matrix, bonuses)
	
	# Core Metaheuristic Execution Loop
	for iteration in range(iterations):
		
		ant_tours = []
		ant_profits = []
		
		# Phase 1: Tour Construction
		for ant in range(num_ants):
			tour = [depot]
			unvisited = set(nodes)
			unvisited.remove(depot)
			
			current_node = depot
			current_profit = bonuses[depot] 
			
			while True:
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
					
					delta_dist = max(0.0, delta_dist)
					heuristic = bonuses[next_node] / (delta_dist + 1.0)
					
					prob = (pheromone ** alpha) * (heuristic ** beta)
					probabilities.append(prob)
				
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
				
		# Phase 2: Elitist Local Search & Pheromone Reinforcement
		
		# Apply global pheromone evaporation step
		for u in range(n_nodes):
			for v in range(n_nodes):
				tau[u][v] *= (1.0 - evaporation_rate)
				
		# Isolate top 20% best performing ant solutions
		iteration_results = list(zip(ant_tours, ant_profits))
		iteration_results.sort(key=lambda x: x[1], reverse=True)
		elite_tours = iteration_results[:num_elite]
		
		# Refine elite solutions via Simulated Annealing local search
		optimized_elite_tours = []
		for tour, profit in elite_tours:
			opt_tour, opt_profit = apply_sa(
				tour, profit, distance_matrix, bonuses, all_nodes_set,
				initial_temp=sa_initial_temp, cooling_rate=sa_cooling_rate, min_temp=sa_min_temp
			)
			optimized_elite_tours.append((opt_tour, opt_profit))
			
			# Keep track of the absolute best solution found globally
			if opt_profit > best_overall_profit:
				best_overall_tour = list(opt_tour)
				best_overall_profit = opt_profit
		
		# Deposit pheromones along arcs utilized in optimized elite routes
		for tour, profit in optimized_elite_tours:
			if profit > 0:
				deposit_amount = Q * profit
				for i in range(len(tour) - 1):
					u_idx = node_to_idx[tour[i]]
					v_idx = node_to_idx[tour[i+1]]
					tau[u_idx][v_idx] += deposit_amount
				
		# Phase 3: Max-Min Pheromone Bounds Enforcement
		if best_overall_profit > 0:
			# Analytical bound limits based on geometric progression properties
			tau_max = (num_elite * Q * best_overall_profit) / evaporation_rate
			tau_max = max(tau_max, tau_0)  # Safe fallback to safeguard diversity
			tau_min = tau_max / (2.0 * n_nodes)
		else:
			tau_max = tau_0 * 10.0
			tau_min = tau_0 / 10.0

		for u in range(n_nodes):
			for v in range(n_nodes):
				if tau[u][v] > tau_max:
					tau[u][v] = tau_max
				elif tau[u][v] < tau_min:
					tau[u][v] = tau_min
					
	return best_overall_tour, best_overall_profit




