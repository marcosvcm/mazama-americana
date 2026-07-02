import random
from ConfigSpace import Configuration, ConfigurationSpace, Integer, Float
from smac import HyperparameterOptimizationFacade as HPOFacade
from smac import Scenario
from data_gen import download_tsp_instance, generate_ptp_data
from aco_solvr import solve_ptp_aco_sa


# 1. Pre-load data globally
# We do this outside the target function so we aren't generating/downloading 
# the graphs hundreds of times during the tuning process.
#INSTANCES = ["burma14", "att48", "kroA100", "ch150", "d198", "gil262", "pr299", "pcb442", "d493", "ali535"]
INSTANCES = ["burma14", "att48", "kroA100", "ch150", "d198", "gil262", "pr299", "pcb442", "d493"]
PTP_DATASETS = {}

print("Initializing datasets for SMAC...")
for instance_name in INSTANCES:
    file_path = download_tsp_instance(instance_name)
    if file_path:
        # Strictly use seed=42 so the graph topology and bonuses remain static
        PTP_DATASETS[instance_name] = generate_ptp_data(file_path, min_bonus=10, max_bonus=100, seed=42)

# 2. Define the Target Function
def evaluate_ma(config: Configuration, seed: int = 0) -> float:
    """
    The target function evaluated by SMAC.
    It takes a specific parameter configuration and a random seed, 
    and returns the 'cost' of that configuration (lower is better).
    """
    # Set the algorithmic seed provided by SMAC for reproducibility
    random.seed(seed)
    
    total_negative_profit = 0
    
    for instance, data in PTP_DATASETS.items():
        # Run the Memetic solver with the parameters SMAC wants to test
        _, best_profit = solve_ptp_aco_sa(
            data,
            num_ants=config["num_ants"],
            iterations=config["iterations"],
            alpha=config["alpha"],
            beta=config["beta"],
            evaporation_rate=config["evaporation_rate"],
            Q=config["Q"],
            tau_0=config["tau_0"],
            sa_initial_temp=config["sa_initial_temp"],
            sa_cooling_rate=config["sa_cooling_rate"],
            sa_min_temp=config["sa_min_temp"]
        )
        
        # Crucial: SMAC is designed to MINIMIZE a cost function. 
        # Because we want to MAXIMIZE profit, we make the profit negative.
        total_negative_profit -= best_profit
        
    # We return the average cost across all test instances
    return total_negative_profit / len(PTP_DATASETS)

def main():
    # 3. Define the Configuration Space (The Hyperparameters)
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        Integer("num_ants", bounds=(20, 100)),
        Integer("iterations", bounds=(64, 256)),
        Float("alpha", bounds=(0.8, 2.0)),
        Float("beta", bounds=(0.9, 3.0)),
        Float("evaporation_rate", bounds=(0.08, 0.50)),
        Float("Q", bounds=(0.1, 3.0)),
        Float("tau_0", bounds=(0.1, 3.0)),
        Integer("sa_initial_temp", bounds=(100, 500)),
        Float("sa_cooling_rate", bounds=(0.75, 0.99)),
        Float("sa_min_temp", bounds=(0.01, 2.0)),
    ])

    # 4. Define the Tuning Scenario
    scenario = Scenario(
        configspace=cs,
        deterministic=False, # Set to False because the Memetic Algorithm is stochastic
        n_trials=50,         # Maximum number of configurations SMAC will test
        name="ACO_SA_PTP_Tuning"
    )

    # 5. Create the SMAC Optimizer Facade
    smac = HPOFacade(
        scenario=scenario,
        target_function=evaluate_ma,
        overwrite=True
    )
 
    print("\nStarting SMAC optimization...")
    print(f"Testing up to {scenario.n_trials} configurations. This will take some time.\n")
    
    # 6. Run the Optimization
    incumbent = smac.optimize()

    # 7. Output the Best Found Parameters
    print("\n======================================")
    print("      SMAC OPTIMIZATION COMPLETE      ")
    print("======================================")
    print("Best Configuration Found:")
    print(f"  Number of ants: {incumbent['num_ants']}")
    print(f"  Iterations: {incumbent['iterations']}")
    print(f"  Alpha: {incumbent['alpha']:.4f}")
    print(f"  Beta: {incumbent['beta']:.4f}")
    print(f"  Evaporation Rate: {incumbent['evaporation_rate']:.4f}")
    print(f"  Q: {incumbent['Q']:.4f}")
    print(f"  tau_0: {incumbent['tau_0']:.4f}")
    print(f"  sa_initial_temp: {incumbent['sa_initial_temp']}")
    print(f"  sa_cooling_rate: {incumbent['sa_cooling_rate']:.4f}")
    print(f"  sa_min_temp: {incumbent['sa_min_temp']:.4f}")

if __name__ == "__main__":
    main()




