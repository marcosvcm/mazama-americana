import random
from collections import deque


def calculate_profit(tour, distance_matrix, bonuses):
	"""
	Calculates the net profit of a given tour from scratch.
	
	Profit is defined as the sum of unique node bonuses visited minus 
	the total distance traveled. Primarily used for evaluation.
	"""
	total_bonus = sum(bonuses[node] for node in set(tour))
	total_distance = sum(distance_matrix[tour[i]][tour[i+1]] for i in range(len(tour) - 1))
	return total_bonus - total_distance

def grasp_construct(ptp_data, alpha):
	"""
	Builds an initial candidate solution using a randomized greedy heuristic.
	
	Evaluates incremental insertion gains for unvisited nodes into the 
	current tour sequence. Valid candidate insertions are filtered into a 
	Restricted Candidate List (RCL) bound by the alpha threshold factor, 
	from which an element is stochastically sampled.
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
		
		# Restrict selection space using the alpha-bounded greedy threshold
		threshold = max_gain - alpha * (max_gain - min_gain)
		rcl = [c for c in candidates if c[2] >= threshold]
		
		chosen_node, position, gain = random.choice(rcl)
		tour.insert(position, chosen_node)
		current_profit += gain
		unvisited.remove(chosen_node)
		
	return tour, current_profit, unvisited

def _pr_swap_delta(tour, profit, i, j, distance_matrix):
	"""
	Computes an O(1) operational delta adjustment for two-node positional swaps.
	
	Optimizes performance during sequence alignment transitions inside the 
	path relinking framework by evaluating localized objective changes.
	"""
	u_i, node_i, v_i = tour[i-1], tour[i], tour[i+1]
	u_j, node_j, v_j = tour[j-1], tour[j], tour[j+1]
	
	if j == i + 1:  # Nodes are directly adjacent in the sequence
		old_dist = distance_matrix[u_i][node_i] + distance_matrix[node_i][node_j] + distance_matrix[node_j][v_j]
		new_dist = distance_matrix[u_i][node_j] + distance_matrix[node_j][node_i] + distance_matrix[node_i][v_j]
	else:           # Nodes are non-adjacent in the sequence
		old_dist = (distance_matrix[u_i][node_i] + distance_matrix[node_i][v_i] + 
					distance_matrix[u_j][node_j] + distance_matrix[node_j][v_j])
		new_dist = (distance_matrix[u_i][node_j] + distance_matrix[node_j][v_i] + 
					distance_matrix[u_j][node_i] + distance_matrix[node_i][v_j])
	return profit - (new_dist - old_dist)

def path_relinking(initiating_tour, initiating_profit, guiding_tour, distance_matrix, bonuses):
	"""
	Executes Path Relinking to bridge an initiating solution and a guiding solution.
	
	Systematically mutates the initiating tour toward the guiding layout using 
	incremental O(1) evaluations, exploring the neighborhood intermediate paths 
	for higher-quality objective values.
	"""
	best_path_tour = initiating_tour.copy()
	best_path_profit = initiating_profit
	
	current_tour = initiating_tour.copy()
	current_profit = initiating_profit
	
	# Phase A: Left-to-Right Prefix Alignment
	for i in range(1, len(guiding_tour) - 1):
		target_node = guiding_tour[i]
		
		if i >= len(current_tour) - 1 or current_tour[i] != target_node:
			if target_node in current_tour[i:-1]:
				j = current_tour.index(target_node, i)
				current_profit = _pr_swap_delta(current_tour, current_profit, i, j, distance_matrix)
				current_tour[i], current_tour[j] = current_tour[j], current_tour[i]
			else:
				u = current_tour[i-1]
				v = current_tour[i]
				delta_dist = (distance_matrix[u][target_node] + distance_matrix[target_node][v]) - distance_matrix[u][v]
				current_profit += bonuses[target_node] - delta_dist
				current_tour.insert(i, target_node)
				
			if current_profit > best_path_profit:
				best_path_profit = current_profit
				best_path_tour = current_tour.copy()
				
	# Phase B: Excess Tail Trimming
	while len(current_tour) > len(guiding_tour):
		idx = len(guiding_tour) - 1
		u = current_tour[idx-1]
		removed = current_tour[idx]
		v = current_tour[idx+1]
		
		delta_dist = distance_matrix[u][v] - (distance_matrix[u][removed] + distance_matrix[removed][v])
		current_profit += -bonuses[removed] - delta_dist
		del current_tour[idx]
		
		if current_profit > best_path_profit:
			best_path_profit = current_profit
			best_path_tour = current_tour.copy()
			
	return best_path_tour, best_path_profit

def update_elite_set(elite_set, candidate_tour, candidate_profit, max_size=5):
	"""
	Manages bounded solution diversity inside the elite reference set.
	
	Applies replacement logic if an incoming route exhibits identical node 
	coverage but yields a superior profit profile compared to an incumbent.
	"""
	candidate_set = set(candidate_tour[1:-1])
	
	for idx, (elite_tour, elite_profit) in enumerate(elite_set):
		if set(elite_tour[1:-1]) == candidate_set:
			if candidate_profit > elite_profit:
				elite_set[idx] = (candidate_tour.copy(), candidate_profit)
				elite_set.sort(key=lambda x: x[1], reverse=True)
			return  

	if len(elite_set) < max_size:
		elite_set.append((candidate_tour.copy(), candidate_profit))
		elite_set.sort(key=lambda x: x[1], reverse=True)
	elif candidate_profit > elite_set[-1][1]:
		elite_set.pop() 
		elite_set.append((candidate_tour.copy(), candidate_profit))
		elite_set.sort(key=lambda x: x[1], reverse=True)

def solve_ptp_reactive_grasp_pr(ptp_data, max_iterations=100, update_period=16):
	"""
	Solves the Prize-Collecting Traveling Salesperson Problem (PTP) via a 
	hybrid Reactive GRASP and Path Relinking metaheuristic framework.

	Maintains a rolling historical tracking buffer to update alpha selection 
	probabilities while executing evolutionary path relinking steps for 
	intensified trajectory exploration.
	"""
	nodes = ptp_data["nodes"]
	distance_matrix = ptp_data["distance_matrix"]
	bonuses = ptp_data["bonuses"]
	
	alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
	num_alphas = len(alphas)
	probabilities = [1.0 / num_alphas] * num_alphas
	
	alpha_profits = {a: deque(maxlen=32) for a in alphas}
	elite_set = []

	global_best_tour = [nodes[0], nodes[0]]
	global_best_profit = 0  

	# Core Metaheuristic Execution Loop
	for iteration in range(1, max_iterations + 1):
		chosen_alpha = random.choices(alphas, weights=probabilities, k=1)[0]
		
		# Solution Construction Phase
		current_tour, current_profit, unvisited = grasp_construct(ptp_data, chosen_alpha)
		
		# Track metric parameters to feed adaptive selection distributions
		alpha_profits[chosen_alpha].append(current_profit)
		
		# Local Intensification Phase via Path Relinking
		if elite_set:
			guide, guide_profit = random.choice(elite_set)
			pr_tour, pr_profit = path_relinking(current_tour, current_profit, guide, distance_matrix, bonuses)
			
			if pr_profit > current_profit:
				current_tour, current_profit = pr_tour, pr_profit
				
		# Maintain absolute global solution tracking bounds
		if current_profit > global_best_profit:
			global_best_tour = current_tour
			global_best_profit = current_profit
			
		update_elite_set(elite_set, current_tour, current_profit)
		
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




