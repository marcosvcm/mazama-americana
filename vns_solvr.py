import random


def calculate_profit(tour, distance_matrix, bonuses):
    """
    Calculates the absolute net profit of a given tour configuration from scratch.
    
    Profit is defined as the sum of unique node bonuses visited minus the total 
    distance traveled.
    """
    total_bonus = sum(bonuses[node] for node in set(tour))
    total_distance = 0
    
    for i in range(len(tour) - 1):
        u = tour[i]
        v = tour[i+1]
        total_distance += distance_matrix[u][v]
        
    return total_bonus - total_distance

def local_search(tour, initial_profit, distance_matrix, bonuses, all_nodes):
    """
    Applies a Variable Neighborhood Descent (VND) local search process.
    
    Systematically intensifies solution structures across five distinct 
    neighborhood spaces using O(1) delta evaluations. Restarts search from the 
    baseline neighborhood tier immediately upon detecting any strict improvement.
    """
    current_tour = list(tour)
    best_profit = initial_profit
    
    # Maintain tracking states via hashed pools initialized exactly once
    visited = set(current_tour)
    unvisited = set(all_nodes) - visited
    
    # Map execution steps to specific behavioral neighborhoods:
    # 0: Deletion, 1: Insertion, 2: Exchange, 3: 2-Opt, 4: Or-Opt
    current_neighborhood = 0
    max_neighborhoods = 5
    
    while current_neighborhood < max_neighborhoods:
        improved = False
        
        # Neighborhood Phase: Deletion (Subset Contraction)
        if current_neighborhood == 0:
            if len(current_tour) > 2:
                for i in range(1, len(current_tour) - 1):
                    u = current_tour[i - 1]
                    removed_node = current_tour[i]
                    v = current_tour[i + 1]
                    
                    old_edges = distance_matrix[u][removed_node] + distance_matrix[removed_node][v]
                    new_edge = distance_matrix[u][v]
                    
                    delta_profit = -bonuses[removed_node] - (new_edge - old_edges)
                    
                    if best_profit + delta_profit > best_profit:
                        best_profit += delta_profit
                        
                        # Apply in-place alterations and update membership tracking
                        current_tour.pop(i)
                        visited.discard(removed_node)
                        unvisited.add(removed_node)
                        
                        improved = True
                        break

        # Neighborhood Phase: Insertion (Subset Expansion)
        elif current_neighborhood == 1:
            # Create a static copy to protect against collection tracking mutations during looping
            for node in list(unvisited):
                for i in range(1, len(current_tour)):
                    u = current_tour[i - 1]
                    v = current_tour[i]
                    
                    old_edge = distance_matrix[u][v]
                    new_edges = distance_matrix[u][node] + distance_matrix[node][v]
                    
                    delta_profit = bonuses[node] - (new_edges - old_edge)
                    
                    if best_profit + delta_profit > best_profit:
                        best_profit += delta_profit
                        
                        # Apply in-place alterations and update membership tracking
                        current_tour.insert(i, node)
                        visited.add(node)
                        unvisited.discard(node)
                        
                        improved = True
                        break
                if improved:
                    break

        # Neighborhood Phase: Exchange (Intra-set Positional Swap)
        elif current_neighborhood == 2:
            if len(current_tour) > 3:
                for i in range(1, len(current_tour) - 2):
                    for j in range(i + 1, len(current_tour) - 1):
                        u1, v1, w1 = current_tour[i-1], current_tour[i], current_tour[i+1]
                        u2, v2, w2 = current_tour[j-1], current_tour[j], current_tour[j+1]
                        
                        if j == i + 1:  # Process adjacent element indices
                            old_edges = distance_matrix[u1][v1] + distance_matrix[v1][v2] + distance_matrix[v2][w2]
                            new_edges = distance_matrix[u1][v2] + distance_matrix[v2][v1] + distance_matrix[v1][w2]
                        else:  # Process non-adjacent element indices
                            old_edges = distance_matrix[u1][v1] + distance_matrix[v1][w1] + distance_matrix[u2][v2] + distance_matrix[v2][w2]
                            new_edges = distance_matrix[u1][v2] + distance_matrix[v2][w1] + distance_matrix[u2][v1] + distance_matrix[v1][w2]
                            
                        delta_profit = -(new_edges - old_edges)
                        
                        if best_profit + delta_profit > best_profit:
                            best_profit += delta_profit
                            
                            # Swap matching nodes in-place without instantiation
                            current_tour[i], current_tour[j] = current_tour[j], current_tour[i]
                            
                            improved = True
                            break
                    if improved:
                        break

        # Neighborhood Phase: 2-Opt Edge Inversion (Sequence Routing)
        elif current_neighborhood == 3:
            if len(current_tour) > 4:
                for i in range(1, len(current_tour) - 2):
                    for j in range(i + 1, len(current_tour) - 1):
                        u = current_tour[i - 1]
                        i_node = current_tour[i]
                        j_node = current_tour[j]
                        v = current_tour[j + 1]
                        
                        old_edges = distance_matrix[u][i_node] + distance_matrix[j_node][v]
                        new_edges = distance_matrix[u][j_node] + distance_matrix[i_node][v]
                        
                        delta_profit = -(new_edges - old_edges)
                        
                        if best_profit + delta_profit > best_profit:
                            best_profit += delta_profit
                            
                            # Invert sequence slice contextually
                            current_tour[i:j+1] = current_tour[i:j+1][::-1]
                            
                            improved = True
                            break
                    if improved:
                        break

        # Neighborhood Phase: Or-Opt Segment Shifting (Localized Realignment)
        elif current_neighborhood == 4:
            if len(current_tour) > 3:
                for i in range(1, len(current_tour) - 1):
                    for j in range(1, len(current_tour) - 1):
                        if i == j or j == i - 1:
                            continue
                            
                        v = current_tour[i]
                        prev_i, next_i = current_tour[i-1], current_tour[i+1]
                        
                        if j == i + 1:
                            w = current_tour[j]
                            next_j = current_tour[j+1]
                            old_edges = distance_matrix[prev_i][v] + distance_matrix[v][w] + distance_matrix[w][next_j]
                            new_edges = distance_matrix[prev_i][w] + distance_matrix[w][v] + distance_matrix[v][next_j]
                        else:
                            u, next_u = current_tour[j], current_tour[j+1]
                            old_edges = distance_matrix[prev_i][v] + distance_matrix[v][next_i] + distance_matrix[u][next_u]
                            new_edges = distance_matrix[prev_i][next_i] + distance_matrix[u][v] + distance_matrix[v][next_u]
                        
                        delta_profit = -(new_edges - old_edges)
                        
                        if best_profit + delta_profit > best_profit:
                            best_profit += delta_profit
                            
                            # Reposition singular node sequence using in-place operations
                            node_to_move = current_tour.pop(i)
                            if j > i:
                                current_tour.insert(j, node_to_move)
                            else:
                                current_tour.insert(j + 1, node_to_move)
                                
                            improved = True
                            break
                    if improved:
                        break

        # Coordinate state machine flow logic of the VND supervisor loop
        if improved:
            current_neighborhood = 0  
        else:
            current_neighborhood += 1  

    return current_tour, best_profit

def shaking(tour, k, all_nodes):
    """
    Applies random perturbation to the tour configuration.
    
    Serves as an exploratory mechanism to prevent premature convergence on 
    local optimal solutions. Executes 'k' random insertion, deletion, or 
    exchange updates while updating associated subset references.
    """
    shaken_tour = list(tour)
    shaken_tour_set = set(shaken_tour)

    visited = shaken_tour[1:-1]
    unvisited = [n for n in all_nodes if n not in shaken_tour_set]

    for _ in range(k):
        valid_ops = []
        if unvisited: valid_ops.append('add')
        if visited: valid_ops.append('remove')
        if visited and unvisited: valid_ops.append('swap')
        
        if not valid_ops:
            break
            
        operation = random.choice(valid_ops)

        if operation == 'add':
            node_to_add = random.choice(unvisited)
            insert_pos = random.randint(1, len(shaken_tour) - 1)
            shaken_tour.insert(insert_pos, node_to_add)
            
            shaken_tour_set.add(node_to_add)
            visited.append(node_to_add)
            unvisited.remove(node_to_add)
            
        elif operation == 'remove':
            node_to_remove = random.choice(visited)
            shaken_tour.remove(node_to_remove)
            
            shaken_tour_set.remove(node_to_remove)
            visited.remove(node_to_remove)
            unvisited.append(node_to_remove)
            
        elif operation == 'swap':
            node_to_remove = random.choice(visited)
            node_to_add = random.choice(unvisited)
            
            idx = shaken_tour.index(node_to_remove)
            shaken_tour[idx] = node_to_add
            
            shaken_tour_set.remove(node_to_remove)
            shaken_tour_set.add(node_to_add)
            visited.remove(node_to_remove)
            visited.append(node_to_add)
            unvisited.remove(node_to_add)
            unvisited.append(node_to_remove)
            
    return shaken_tour

def solve_ptp_vns(ptp_data, max_iterations_without_improvement=32):
    """
    Solves the Profitable Tour Problem (PTP) using a Variable Neighborhood Search framework.
    
    Alternates between stochastic global exploration phases via variable shaking bounds 
    and systemic exploitation via multi-neighborhood local descent routines.
    """
    nodes = ptp_data["nodes"]
    distance_matrix = ptp_data["distance_matrix"]
    bonuses = ptp_data["bonuses"]
    depot = nodes[0]
    
    # Establish base initialization bounds containing only the target origin depot
    best_tour = [depot, depot]
    best_profit = calculate_profit(best_tour, distance_matrix, bonuses)
    
    iters_without_improvement = 0
    
    # Main Metaheuristic Execution Loop
    while iters_without_improvement < max_iterations_without_improvement:
        k = 1
        progressKM = iters_without_improvement / max_iterations_without_improvement
        k_max = min(4 + int(progressKM * 4), 8)

        while k <= k_max:
            # Recombination/Perturbation Phase
            shaken_tour = shaking(best_tour, k, nodes)
            shaken_profit = calculate_profit(shaken_tour, distance_matrix, bonuses)
            
            # Intensification Phase
            local_opt_tour, local_opt_profit = local_search(
                shaken_tour, shaken_profit, distance_matrix, bonuses, nodes
            )
            
            # Solution Evaluation and Acceptance Framework
            if local_opt_profit > best_profit:
                best_tour = local_opt_tour
                best_profit = local_opt_profit
                k = 1  
                iters_without_improvement = 0
            else:
                k += 1 
                
        iters_without_improvement += 1
        
    return best_tour, best_profit




