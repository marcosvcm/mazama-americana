import random
import math


def calculate_profit(tour, distance_matrix, bonuses):
	"""
	Calculates the net profit of a given tour configuration from scratch.
	
	Serves as the baseline objective evaluator. Profit is defined as the 
	sum of unique node bonuses visited minus the total distance traveled.
	"""
	total_bonus = sum(bonuses[node] for node in set(tour))
	total_distance = sum(distance_matrix[tour[i]][tour[i + 1]] for i in range(len(tour) - 1))
	return total_bonus - total_distance

def get_neighbor_with_delta(tour, unvisited_tuple, distance_matrix, bonuses):
	"""
	Stochastically samples a neighboring solution space using O(1) delta math.
	
	Evaluates neighborhood transitions (insertion, deletion, swap combinations, 
	or-opt, and 2-opt) by calculating objective adjustments on localized indices, 
	avoiding runtime object allocation or list mutations.
	"""
	inner_len = len(tour) - 2

	# Map neighborhood operators to an integer distribution based on structural availability
	choices = []
	if unvisited_tuple:
		choices.append(0)  # Insertion
	if inner_len > 0:
		choices.append(1)  # Deletion
	if inner_len > 0 and unvisited_tuple:
		choices.append(2)  # Inter-set Swap (Visited/Unvisited)
	if inner_len > 1:
		choices.extend([3, 4, 5])  # Intra-set Swap, Or-Opt, 2-Opt

	if not choices:
		return False, 0, None

	move_type = random.choice(choices)

	# Neighborhood Operator: Node Insertion
	if move_type == 0:
		node = random.choice(unvisited_tuple)
		pos = random.randint(1, len(tour) - 1)
		u, v = tour[pos - 1], tour[pos]
		delta_dist = distance_matrix[u][node] + distance_matrix[node][v] - distance_matrix[u][v]
		return True, bonuses[node] - delta_dist, ("insert", pos, node)

	# Neighborhood Operator: Node Deletion
	elif move_type == 1:
		idx = random.randint(1, inner_len)
		node = tour[idx]
		u, v = tour[idx - 1], tour[idx + 1]
		delta_dist = distance_matrix[u][v] - distance_matrix[u][node] - distance_matrix[node][v]
		return True, -bonuses[node] - delta_dist, ("delete", idx, node)

	# Neighborhood Operator: Inter-set Swap (Visited/Unvisited)
	elif move_type == 2:
		idx = random.randint(1, inner_len)
		node_rem = tour[idx]
		node_add = random.choice(unvisited_tuple)
		u, v = tour[idx - 1], tour[idx + 1]
		delta_dist = (distance_matrix[u][node_add] + distance_matrix[node_add][v]) - \
					 (distance_matrix[u][node_rem] + distance_matrix[node_rem][v])
		return True, bonuses[node_add] - bonuses[node_rem] - delta_dist, ("swap_v_uv", idx, node_add, node_rem)

	# Neighborhood Operator: Intra-set Positional Swap
	elif move_type == 3:
		idx1, idx2 = random.sample(range(1, len(tour) - 1), 2)
		if idx1 > idx2: idx1, idx2 = idx2, idx1
		u1, n1, v1 = tour[idx1 - 1], tour[idx1], tour[idx1 + 1]
		u2, n2, v2 = tour[idx2 - 1], tour[idx2], tour[idx2 + 1]
		if idx2 == idx1 + 1:
			delta_dist = (distance_matrix[u1][n2] + distance_matrix[n2][n1] + distance_matrix[n1][v2]) - \
						 (distance_matrix[u1][n1] + distance_matrix[n1][n2] + distance_matrix[n2][v2])
		else:
			delta_dist = (distance_matrix[u1][n2] + distance_matrix[n2][v1] + distance_matrix[u2][n1] + distance_matrix[n1][v2]) - \
						 (distance_matrix[u1][n1] + distance_matrix[n1][v1] + distance_matrix[u2][n2] + distance_matrix[n2][v2])
		return True, -delta_dist, ("swap", idx1, idx2)

	# Neighborhood Operator: Or-Opt Segment Relocation
	elif move_type == 4:
		i, j = random.randint(1, inner_len), random.randint(1, inner_len)
		if j == i or j == i - 1: return False, 0, None
		v = tour[i]
		prev_i, next_i = tour[i - 1], tour[i + 1]
		u, w = (tour[j], tour[j + 1]) if j > i else (tour[j - 1], tour[j])
		delta_dist = (distance_matrix[prev_i][next_i] + distance_matrix[u][v] + distance_matrix[v][w]) - \
					 (distance_matrix[prev_i][v] + distance_matrix[v][next_i] + distance_matrix[u][w])
		return True, -delta_dist, ("or_opt", i, j)

	# Neighborhood Operator: 2-Opt Edge Inversion
	elif move_type == 5:
		idx1, idx2 = random.sample(range(1, len(tour) - 1), 2)
		start_idx, end_idx = min(idx1, idx2), max(idx1, idx2)
		u, n1 = tour[start_idx - 1], tour[start_idx]
		n2, v = tour[end_idx], tour[end_idx + 1]
		delta_dist = (distance_matrix[u][n2] + distance_matrix[n1][v]) - (distance_matrix[u][n1] + distance_matrix[n2][v])
		return True, -delta_dist, ("2opt", start_idx, end_idx)

def run_vnd_phase(tour, initial_profit, distance_matrix, bonuses, all_nodes):
	"""
	Executes a deterministic Variable Neighborhood Descent (VND) local search.
	
	Systematically processes multiple distinct neighborhood operations to exhaustion. 
	Restarts from the baseline neighborhood tier whenever an improving solution 
	structure is identified.
	"""
	current_tour = list(tour)
	best_profit = initial_profit
	
	visited = set(current_tour)
	unvisited = set(all_nodes) - visited
	
	current_neighborhood = 0
	max_neighborhoods = 5
	
	while current_neighborhood < max_neighborhoods:
		improved = False
		
		# Neighborhood Phase 0: Node Deletion (Subset Contraction)
		if current_neighborhood == 0 and len(current_tour) > 2:
			for i in range(1, len(current_tour) - 1):
				u, removed_node, v = current_tour[i - 1], current_tour[i], current_tour[i + 1]
				old_edges = distance_matrix[u][removed_node] + distance_matrix[removed_node][v]
				delta_profit = -bonuses[removed_node] - (distance_matrix[u][v] - old_edges)
				
				if delta_profit > 0:
					best_profit += delta_profit
					current_tour.pop(i)
					visited.discard(removed_node)
					unvisited.add(removed_node)
					improved = True
					break

		# Neighborhood Phase 1: Node Insertion (Subset Expansion)
		elif current_neighborhood == 1:
			for node in list(unvisited):
				for i in range(1, len(current_tour)):
					u, v = current_tour[i - 1], current_tour[i]
					old_edge = distance_matrix[u][v]
					new_edges = distance_matrix[u][node] + distance_matrix[node][v]
					delta_profit = bonuses[node] - (new_edges - old_edge)
					
					if delta_profit > 0:
						best_profit += delta_profit
						current_tour.insert(i, node)
						visited.add(node)
						unvisited.discard(node)
						improved = True
						break
				if improved: break

		# Neighborhood Phase 2: Inter-set Element Exchange
		elif current_neighborhood == 2 and len(current_tour) > 3:
			for i in range(1, len(current_tour) - 2):
				for j in range(i + 1, len(current_tour) - 1):
					u1, v1, w1 = current_tour[i-1], current_tour[i], current_tour[i+1]
					u2, v2, w2 = current_tour[j-1], current_tour[j], current_tour[j+1]
					
					if j == i + 1:
						old_edges = distance_matrix[u1][v1] + distance_matrix[v1][v2] + distance_matrix[v2][w2]
						new_edges = distance_matrix[u1][v2] + distance_matrix[v2][v1] + distance_matrix[v1][w2]
					else:
						old_edges = distance_matrix[u1][v1] + distance_matrix[v1][w1] + distance_matrix[u2][v2] + distance_matrix[v2][w2]
						new_edges = distance_matrix[u1][v2] + distance_matrix[v2][w1] + distance_matrix[u2][v1] + distance_matrix[v1][w2]
						
					delta_profit = -(new_edges - old_edges)
					if delta_profit > 0:
						best_profit += delta_profit
						current_tour[i], current_tour[j] = current_tour[j], current_tour[i]
						improved = True
						break
				if improved: break

		# Neighborhood Phase 3: 2-Opt Edge Inversion (Sequence Routing)
		elif current_neighborhood == 3 and len(current_tour) > 4:
			for i in range(1, len(current_tour) - 2):
				for j in range(i + 1, len(current_tour) - 1):
					u, i_node, j_node, v = current_tour[i - 1], current_tour[i], current_tour[j], current_tour[j + 1]
					old_edges = distance_matrix[u][i_node] + distance_matrix[j_node][v]
					new_edges = distance_matrix[u][j_node] + distance_matrix[i_node][v]
					
					delta_profit = -(new_edges - old_edges)
					if delta_profit > 0:
						best_profit += delta_profit
						current_tour[i:j+1] = current_tour[i:j+1][::-1]
						improved = True
						break
				if improved: break

		# Neighborhood Phase 4: Or-Opt Segment Shifting (Localized Realignment)
		elif current_neighborhood == 4 and len(current_tour) > 3:
			for i in range(1, len(current_tour) - 1):
				for j in range(1, len(current_tour) - 1):
					if i == j or j == i - 1: continue
					v = current_tour[i]
					prev_i, next_i = current_tour[i-1], current_tour[i+1]
					
					if j == i + 1:
						w, next_j = current_tour[j], current_tour[j+1]
						old_edges = distance_matrix[prev_i][v] + distance_matrix[v][w] + distance_matrix[w][next_j]
						new_edges = distance_matrix[prev_i][w] + distance_matrix[w][v] + distance_matrix[v][next_j]
					else:
						u, next_u = current_tour[j], current_tour[j+1]
						old_edges = distance_matrix[prev_i][v] + distance_matrix[v][next_i] + distance_matrix[u][next_u]
						new_edges = distance_matrix[prev_i][next_i] + distance_matrix[u][v] + distance_matrix[v][next_u]
					
					delta_profit = -(new_edges - old_edges)
					if delta_profit > 0:
						best_profit += delta_profit
						node_to_move = current_tour.pop(i)
						current_tour.insert(j, node_to_move) if j > i else current_tour.insert(j + 1, node_to_move)
						improved = True
						break
				if improved: break

		if improved:
			current_neighborhood = 0
		else:
			current_neighborhood += 1

	return current_tour, best_profit

def solve_ptp_sa_vnd(
	ptp_data,
	initial_temp=200.0,
	cooling_rate=0.995,
	min_temp=0.01,
	max_stagnation=50,
	max_reheats=5,
):
	"""
	Solves the Prize-Collecting Traveling Salesperson Problem (PTP) via a hybrid 
	Simulated Annealing (SA) and Variable Neighborhood Descent (VND) metaheuristic.
	
	Combines stochastically driven global trajectory tracking with targeted local 
	search intensification. Triggers the embedded multi-neighborhood descent phase 
	whenever a new absolute best candidate solution is discovered.
	"""
	nodes = ptp_data["nodes"]
	distance_matrix = ptp_data["distance_matrix"]
	bonuses = ptp_data["bonuses"]
	depot = nodes[0]

	steps_per_temp = max(32, 4 * len(nodes))

	current_tour = [depot, depot]
	visited = {depot}
	unvisited = set(nodes) - visited
	unvisited_tuple = tuple(unvisited)

	current_profit = calculate_profit(current_tour, distance_matrix, bonuses)

	best_overall_tour = current_tour.copy()
	best_overall_profit = current_profit

	temp = initial_temp
	stagnation_counter = 0
	reheats_done = 0

	# Main Evolutionary Annealing Loop
	while temp > min_temp:
		improved_this_temp = False

		for _ in range(steps_per_temp):
			move_made, delta_profit, move_details = get_neighbor_with_delta(
				current_tour, unvisited_tuple, distance_matrix, bonuses
			)

			if not move_made:
				continue

			exponent = delta_profit / temp
			
			# Evaluate the standard Metropolis acceptance criterion
			if delta_profit > 0 or (exponent > -100 and random.random() < math.exp(exponent)):
				current_profit += delta_profit
				action = move_details[0]

				if action == "insert":
					pos, node = move_details[1], move_details[2]
					current_tour.insert(pos, node)
					visited.add(node)
					unvisited.discard(node)
					unvisited_tuple = tuple(unvisited)

				elif action == "delete":
					idx, node = move_details[1], move_details[2]
					current_tour.pop(idx)
					visited.discard(node)
					unvisited.add(node)
					unvisited_tuple = tuple(unvisited)

				elif action == "swap_v_uv":
					idx, node_add, node_rem = move_details[1], move_details[2], move_details[3]
					current_tour[idx] = node_add
					visited.add(node_add)
					unvisited.discard(node_add)
					visited.discard(node_rem)
					unvisited.add(node_rem)
					unvisited_tuple = tuple(unvisited)

				elif action == "swap":
					idx1, idx2 = move_details[1], move_details[2]
					current_tour[idx1], current_tour[idx2] = current_tour[idx2], current_tour[idx1]

				elif action == "or_opt":
					i, j = move_details[1], move_details[2]
					v = current_tour.pop(i)
					current_tour.insert(j, v)

				elif action == "2opt":
					start_idx, end_idx = move_details[1], move_details[2]
					current_tour[start_idx:end_idx + 1] = current_tour[start_idx:end_idx + 1][::-1]

				# Intensification Phase: Initiate localized descent upon tracking improvements
				if current_profit > best_overall_profit:
					current_tour, current_profit = run_vnd_phase(
						current_tour, current_profit, distance_matrix, bonuses, nodes
					)
					
					# Immediately re-synchronize underlying tracker states following structural alterations
					visited = set(current_tour)
					unvisited = set(nodes) - visited
					unvisited_tuple = tuple(unvisited)

					if current_profit > best_overall_profit:
						best_overall_tour = current_tour.copy()
						best_overall_profit = current_profit
						improved_this_temp = True

		# Stagnation Threshold and Reheating Routine
		if improved_this_temp:
			stagnation_counter = 0
		else:
			stagnation_counter += 1

		if stagnation_counter >= max_stagnation and reheats_done < max_reheats:
			temp = initial_temp / 2 
			current_tour = best_overall_tour.copy()
			current_profit = best_overall_profit
			
			visited = set(current_tour[1:-1]) | {depot}
			unvisited = set(nodes) - visited
			unvisited_tuple = tuple(unvisited)
			
			stagnation_counter = 0
			reheats_done += 1
		else:
			temp *= cooling_rate

	return best_overall_tour, best_overall_profit




