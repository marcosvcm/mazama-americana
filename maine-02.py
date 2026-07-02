import time
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

# Data generation and ingestion utilities
from data_gen import download_tsp_instance, generate_ptp_data

# Optimization Solver Subsystems
from vns_solvr import solve_ptp_vns
from ma_solvr import solve_ptp_ma
from aco_solvr import solve_ptp_aco_sa
from alns_solvr import solve_ptp_alns
from sa_solvr import solve_ptp_sa_vnd
from exato_solvr import solve_ptp_branch_and_cut
from exato_solvr2 import solve_ptp_exato
from grasp_pr_solvr import solve_ptp_reactive_grasp_pr


def solver_worker(solver_info, ptp_data):
	"""
	Executes a designated solver algorithm in an isolated multiprocessing context.
	
	Unpacks solver parameters, monitors lifecycle runtime duration, and 
	extracts structural tour routing properties for post-execution profiling.
	"""
	solver_func, name, kwargs = solver_info
	
	start_time = time.time()
	optimal_tour, optimal_profit = solver_func(ptp_data, **kwargs)
	execution_time = time.time() - start_time
	
	# Calculate structural routing metric properties
	distance_matrix = ptp_data["distance_matrix"]
	total_distance = sum(
		distance_matrix[optimal_tour[i]][optimal_tour[i+1]] 
		for i in range(len(optimal_tour) - 1)
	)

	return {
		"name": name,
		"tour": optimal_tour,
		"profit": optimal_profit,
		"distance": total_distance,
		"time": execution_time,
		"node_count": len(optimal_tour) - 1
	}


def print_dashboard(results_table, best_profit, best_solver, best_tour):
	"""
	Renders an ASCII performance monitoring interface onto the standard output.
	
	Clears current console lines cross-platform to preserve uniform grid tracking layouts 
	and outputs live metrics including status, yield, metrics, and compute times.
	"""
	os.system('cls' if os.name == 'nt' else 'clear')
	
	print("=" * 77)
	print(f"{'PTP PARALLEL EXECUTION BENCHMARK MATRIX':^77}")
	print("=" * 77)
	print(f"{'Solver Name':<15} | {'Status':<12} | {'Max Profit':<12} | {'Distance':<12} | {'Time (s)':<10} | {'Visited Nodes':<12}")
	print("-" * 77)

	for name, data in results_table.items():
		if data["running"]:
			print(f"{name:<15} | \033[93m{'Running...':<12}\033[0m | {'-':<12} | {'-':<12} | {'-':<10} | {'-':<12}")
		else:
			print(f"{name:<15} | \033[92m{'Completed':<12}\033[0m | {data['profit']:<12.2f} | {data['distance']:<12.2f} | {data['time']:<9.4f}  | {data['node_count']:<12}")

	print("=" * 77)
	if best_solver:
		print(f"\033[96mCURRENT LOGICAL LEADER:\033[91m {best_solver}\033[96m \nOptimal Target Sequence: \033[0m{best_tour}")
	else:
		print("Awaiting initialization and baseline evaluation returns...")
	print("=" * 77)


def main():
	"""
	Main orchestration entry point running asynchronous metaheuristic benchmarks.
	"""
	instance = "kroA100"

	print(f"Initializing evaluation framework. Fetching remote instance: {instance}...")
	file_path = download_tsp_instance(instance)
	if not file_path:
		print("Critical Error: Failed to resolve benchmark network file download.")
		return

	ptp_data = generate_ptp_data(file_path, min_bonus=100, max_bonus=10000, seed=32)

	# Dictionary registry mapping algorithm interfaces to targeted evaluation hyperparameter configurations
	solver_registry = [
		(solve_ptp_aco_sa, "ACO", {"num_ants": 54, "iterations": 256, "alpha": 1.4261, "beta": 2.7573, "evaporation_rate": 0.0738, "Q": 0.4248, "tau_0": 2.9006}),
		(solve_ptp_alns, "ALNS", {"iterations": 150, "max_removal": 4, "initial_temp": 100.0, "cooling_rate": 0.95}),
		(solve_ptp_reactive_grasp_pr, "GRASP", {"max_iterations": 200, "update_period": 56}),
		(solve_ptp_ma, "MA", {"pop_size": 54, "generations": 98, "mutation_rate": 0.0988}),
		(solve_ptp_sa_vnd, "SA", {"initial_temp": 243.8432, "cooling_rate": 0.9908, "min_temp": 0.0028, "max_stagnation": 407, "max_reheats": 9}),
		(solve_ptp_vns, "VNS", {"max_iterations_without_improvement": 108}),
		(solve_ptp_exato, "B & C", {})
	]

	# Initialize tracker records mapped to uniform diagnostic telemetry
	results_table = {info[1]: {"running": True, "profit": 0, "distance": 0, "time": 0, "node_count": 0} for info in solver_registry}

	global_best_profit = -float('inf')
	global_best_tour = None
	global_best_solver = None

	# Push baseline state matrix out to user console immediately
	print_dashboard(results_table, global_best_profit, global_best_solver, global_best_tour)

	# Deploy worker execution contexts asynchronously out across the processing pool
	futures = {}
	with ProcessPoolExecutor() as executor:
		for item in solver_registry:
			name = item[1]
			future = executor.submit(solver_worker, item, ptp_data)
			futures[future] = name
			
		# Asynchronous monitoring capture loop updating UI triggers dynamically on worker completion 
		for future in as_completed(futures):
			name = futures[future]
			try:
				result = future.result()
				
				# Update targeted sub-table record parameters
				results_table[name]["running"] = False
				results_table[name]["profit"] = result["profit"]
				results_table[name]["distance"] = result["distance"]
				results_table[name]["time"] = result["time"]
				results_table[name]["node_count"] = result["node_count"]
				
				# Evaluate incoming metrics against globally tracked upper optimal bounds
				if result["profit"] > global_best_profit:
					global_best_profit = result["profit"]
					global_best_tour = result["tour"]
					global_best_solver = name
					
				print_dashboard(results_table, global_best_profit, global_best_solver, global_best_tour)
				
			except Exception as e:
				print(f"\n[CRITICAL RUNTIME EXCEPTION] Solver subsystem {name} collapsed: {e}")
				results_table[name]["running"] = False

	print("\n\033[92m[ORCHESTRATION PIPELINE COMPLETED]\033[0m")
	print(f"Absolute global maximum profit verified via: \033[1m{global_best_solver}\033[0m")


if __name__ == "__main__":
	# Required safe multiprocess wrapper block targeting operational context generation anchors
	main()




