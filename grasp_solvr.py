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

def local_search_2opt(tour, current_profit, distance_matrix, bonuses):
	"""
	Neighborhood 1: Internal routing optimization using 2-Opt Delta Evaluation.
	
	Optimizes the route sequence by testing edge inversions under the 
	assumption of a symmetric distance matrix.
	"""
	best_tour = tour.copy()
	best_profit = current_profit
	improved = False
	
	for i in range(1, len(tour) - 2):
		for j in range(i + 1, len(tour) - 1):
			u = tour[i - 1]
			i_node = tour[i]
			j_node = tour[j]
			v = tour[j + 1]
			
			old_edges = distance_matrix[u][i_node] + distance_matrix[j_node][v]
			new_edges = distance_matrix[u][j_node] + distance_matrix[i_node][v]
			
			delta_profit = -(new_edges - old_edges)
			new_profit = current_profit + delta_profit
			
			if new_profit > best_profit:
				best_tour = tour[:i] + tour[i:j+1][::-1] + tour[j+1:]
				best_profit = new_profit
				improved = True
				return best_tour, best_profit, improved
	return best_tour, best_profit, improved

def local_search_insert(tour, current_profit, unvisited, distance_matrix, bonuses):
	"""
	Neighborhood 2: Expansion optimization utilizing a persistent unvisited set.
	
	Iterates directly over the unvisited collection to identify profitable node 
	insertions, bypassing expensive runtime set conversions.
	"""
	best_tour = tour.copy()
	best_profit = current_profit
	improved = False
	inserted_node = None
	
	for node in unvisited:
		for i in range(1, len(tour)):
			u = tour[i - 1]
			v = tour[i]
			
			delta_dist = (distance_matrix[u][node] + distance_matrix[node][v]) - distance_matrix[u][v]
			delta_profit = bonuses[node] - delta_dist
			new_profit = current_profit + delta_profit
			
			if new_profit > best_profit:
				best_tour = tour[:i] + [node] + tour[i:]
				best_profit = new_profit
				improved = True
				inserted_node = node
				return best_tour, best_profit, inserted_node, improved
	return best_tour, best_profit, inserted_node, improved

def local_search_delete(tour, current_profit, distance_matrix, bonuses):
	"""
	Neighborhood 3: Contraction optimization via node trimming.
	
	Evaluates whether removing an internal node improves net profitability by 
	reducing the total travel distance more than the lost node bonus.
	"""
	best_tour = tour.copy()
	best_profit = current_profit
	improved = False
	deleted_node = None
	
	if len(tour) <= 3:
		return best_tour, best_profit, deleted_node, improved
		
	for i in range(1, len(tour) - 1):
		u = tour[i - 1]
		removed_node = tour[i]
		v = tour[i + 1]
		
		delta_dist = distance_matrix[u][v] - (distance_matrix[u][removed_node] + distance_matrix[removed_node][v])
		delta_profit = -bonuses[removed_node] - delta_dist
		new_profit = current_profit + delta_profit
		
		if new_profit > best_profit:
			best_tour = tour[:i] + tour[i+1:]
			best_profit = new_profit
			improved = True
			deleted_node = removed_node
			return best_tour, best_profit, deleted_node, improved
	return best_tour, best_profit, deleted_node, improved

def variable_neighborhood_descent(tour, initial_profit, unvisited, distance_matrix, bonuses):
	"""
	Executes a deterministic Variable Neighborhood Descent (VND) local search.
	
	Cycles through deletion, insertion, and 2-Opt neighborhoods sequentially, 
	updating the route configurations and tracking sets upon finding improvements.
	"""
	current_tour = tour.copy()
	current_profit = initial_profit
	k = 1
	max_k = 3
	while k <= max_k:
		if k == 1:
			while True:
				current_tour, new_profit, deleted_node, improved = local_search_delete(current_tour, current_profit, distance_matrix, bonuses)
				if improved:
					current_profit = new_profit
					unvisited.add(deleted_node)
					k = 1  
				else:
					k += 1
					break
		elif k == 2:
			while True:
				current_tour, new_profit, inserted_node, improved = local_search_insert(current_tour, current_profit, unvisited, distance_matrix, bonuses)
				if improved:
					current_profit = new_profit
					unvisited.remove(inserted_node)
					k = 1  
				else:
					k += 1
					break
		elif k == 3:
			while True:
				current_tour, new_profit, improved = local_search_2opt(current_tour, current_profit, distance_matrix, bonuses)
				if improved:
					current_profit = new_profit
					k = 1 
				else:
					k += 1
					break

	return current_tour, current_profit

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
	incremental O(1) evaluations, exploring intermediate path options 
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

def solve_ptp_reactive_grasp_vnd_pr(ptp_data, max_iterations=100, update_period=16):
	"""
	Solves the Prize-Collecting Traveling Salesperson Problem (PTP) via a hybrid 
	Reactive GRASP, Variable Neighborhood Descent, and Path Relinking framework.

	Maintains a rolling historical tracking buffer to update alpha selection 
	probabilities while routing unvisited pools and running evolutionary path 
	relinking steps for intensified trajectory exploration.
	"""
	nodes = ptp_data["nodes"]
	distance_matrix = ptp_data["distance_matrix"]
	bonuses = ptp_data["bonuses"]
	
	alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
	num_alphas = len(alphas)
	probabilities = [1.0 / num_alphas] * num_alphas
	
	# Maintain a sliding memory window via double-ended queues to track alpha efficacy
	alpha_profits = {a: deque(maxlen=32) for a in alphas}
	elite_set = []

	global_best_tour = [nodes[0], nodes[0]]
	global_best_profit = 0  

	# Core Metaheuristic Execution Loop
	for iteration in range(1, max_iterations + 1):
		chosen_alpha = random.choices(alphas, weights=probabilities, k=1)[0]
		
		# Solution Construction Phase
		init_tour, init_profit, unvisited = grasp_construct(ptp_data, chosen_alpha)
		
		# Local Search Phase via Neighborhood Selection
		vnd_tour, vnd_profit = variable_neighborhood_descent(init_tour, init_profit, unvisited, distance_matrix, bonuses)
		
		# Record solution quality to influence adaptive reinforcement metrics
		alpha_profits[chosen_alpha].append(vnd_profit)
		
		# Local Intensification Phase via Path Relinking
		if elite_set:
			guide, guide_profit = random.choice(elite_set)
			pr_tour, pr_profit = path_relinking(vnd_tour, vnd_profit, guide, distance_matrix, bonuses)
			
			if pr_profit > vnd_profit:
				vnd_tour, vnd_profit = pr_tour, pr_profit
				
		# Maintain absolute global solution tracking bounds
		if vnd_profit > global_best_profit:
			global_best_tour = vnd_tour
			global_best_profit = vnd_profit
			
		update_elite_set(elite_set, vnd_tour, vnd_profit)
		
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




