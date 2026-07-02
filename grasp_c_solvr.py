import random
from collections import deque


def calculate_profit(tour, distance_matrix, bonuses):
	"""
	Calculates the net profit of a given tour from scratch.
	
	Profit is defined as the sum of unique node bonuses visited minus 
	the total distance traveled. Primarily used for baseline initialization 
	and evaluation.
	"""
	total_bonus = sum(bonuses[node] for node in set(tour))
	total_distance = sum(distance_matrix[tour[i]][tour[i+1]] for i in range(len(tour) - 1))
	return total_bonus - total_distance

def grasp_construct(ptp_data, alpha):
	"""
	Builds an initial candidate solution using a randomized greedy heuristic.
	
	Evaluates incremental insertion gains for unvisited nodes into the 
	current tour. Valid movements are filtered into a Restricted Candidate 
	List (RCL) based on the alpha threshold factor, from which a final choice 
	is stochastically sampled.
	"""
	nodes = ptp_data["nodes"]
	distance_matrix = ptp_data["distance_matrix"]
	bonuses = ptp_data["bonuses"]
	depot = nodes[0]
	
	tour = [depot, depot]
	current_profit = 0  
	unvisited = set(nodes) - {depot}
	
	while unvisited:
		candidates = []
		
		# Evaluate all edge insertion permutations for unvisited vertices
		for node in unvisited:
			for i in range(1, len(tour)):
				u = tour[i - 1]
				v = tour[i]
				
				delta_dist = (distance_matrix[u][node] + distance_matrix[node][v]) - distance_matrix[u][v]
				gain = bonuses[node] - delta_dist
				
				if gain > 0:
					candidates.append((node, i, gain))
					
		if not candidates:
			break  
			
		max_gain = max(c[2] for c in candidates)
		min_gain = min(c[2] for c in candidates)
		
		# Restrict the candidate selection space using the parameterized alpha threshold
		threshold = max_gain - alpha * (max_gain - min_gain)
		rcl = [c for c in candidates if c[2] >= threshold]
		
		chosen_node, position, gain = random.choice(rcl)
		tour.insert(position, chosen_node)
		current_profit += gain
		unvisited.remove(chosen_node)
		
	return tour, current_profit, unvisited

def solve_ptp_reactive_grasp(ptp_data, max_iterations=100, update_period=16):
	"""
	Solves the Prize-Collecting Traveling Salesperson Problem (PTP) using 
	a Reactive Greedy Randomized Adaptive Search Procedure (Reactive GRASP).

	Dynamically self-calibrates selection probabilities across a discrete spectrum 
	of alpha values. Feedback parameter updates are derived from moving averages 
	recorded within historical tracking buffers.
	"""
	nodes = ptp_data["nodes"]

	alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
	num_alphas = len(alphas)
	probabilities = [1.0 / num_alphas] * num_alphas
	
	# Maintain a sliding memory window via double-ended queues to track alpha efficacy
	alpha_profits = {a: deque(maxlen=32) for a in alphas}

	global_best_tour = [nodes[0], nodes[0]]
	global_best_profit = 0  

	for iteration in range(1, max_iterations + 1):
		chosen_alpha = random.choices(alphas, weights=probabilities, k=1)[0]
		
		# Solution Construction Phase
		current_tour, current_profit, _ = grasp_construct(ptp_data, chosen_alpha)
		
		# Record solution quality to influence adaptive reinforcement metrics
		alpha_profits[chosen_alpha].append(current_profit)
				
		# Update the global optimal tracking thresholds
		if current_profit > global_best_profit:
			global_best_tour = current_tour
			global_best_profit = current_profit
			
		# Periodic parameter feedback and selection weight re-calibration
		if iteration % update_period == 0:
			q = []
			active_deques = [min(p) for p in alpha_profits.values() if p]
			min_observed = min(active_deques) if active_deques else 0
			
			for a in alphas:
				if alpha_profits[a]:
					avg_p = sum(alpha_profits[a]) / len(alpha_profits[a])
					q.append((avg_p - min_observed) + 1e-5)
				else:
					q.append(1e-5)
					
			# Normalize calculated utilities into standard probability distributions
			sum_q = sum(q)
			probabilities = [qi / sum_q for qi in q]
			
	return global_best_tour, global_best_profit




