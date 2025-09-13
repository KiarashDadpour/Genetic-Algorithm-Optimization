import numpy as np

# ----------------- Define Benchmark Functions -----------------
def sphere(x):
    return np.sum(np.array(x) ** 2)

def quartic(x):
    x = np.array(x)
    n = len(x)
    return np.sum((np.arange(1, n+1) * x**4)) + np.random.rand()

def powell_sum(x):
    x = np.array(x)
    n = len(x)
    return np.sum(np.abs(x) ** (np.arange(1, n+1) + 1))

def schwefel_220(x):
    x = np.array(x)
    return np.sum(np.abs(x))

def schwefel_221(x):
    x = np.array(x)
    return np.max(np.abs(x))

def schwefel_222(x):
    x = np.array(x)
    return np.sum(np.abs(x)) + np.prod(np.abs(x))

def schwefel_223(x):
    x = np.array(x)
    return np.sum(x**10)

def brown_function(x):
    x = np.array(x)
    n = len(x)
    total = 0.0
    for i in range(n-1):
        total += (x[i]**2)**(x[i+1]**2 + 1) + (x[i+1]**2)**(x[i]**2 + 1)
    return total

def zakharov_function(x):
    x = np.array(x)
    n = len(x)
    sum1 = np.sum(x**2)
    sum2 = np.sum([0.5*(i+1)*x[i] for i in range(n)])
    return sum1 + sum2**2 + sum2**4

def xin_she_yang_n3(x, beta=15, m=5):
    x = np.array(x)
    term1 = np.exp(-np.sum((x / beta)**(2*m)))
    term2 = 2 * np.exp(-np.sum(x**2)) * np.prod(np.cos(x)**2)
    return term1 - term2

def three_hump_camel(x):
    x = np.array(x)
    if len(x) != 2:
        raise ValueError("Three-Hump Camel Function is 2-dimensional")
    x1, x2 = x
    return 2*x1**2 - 1.05*x1**4 + x1**6/6 + x1*x2 + x2**2

def booth_function(x):
    x = np.array(x)
    if len(x) != 2:
        raise ValueError("Booth Function is 2-dimensional")
    x1, x2 = x
    return (x1 + 2*x2 - 7)**2 + (2*x1 + x2 - 5)**2

def schaffer_n4(x):
    x = np.array(x)
    if len(x) != 2:
        raise ValueError("Schaffer N.4 Function is 2-dimensional")
    x1, x2 = x
    numerator = np.cos(np.sin(abs(x1**2 - x2**2)))**2 - 0.5
    denominator = (1 + 0.001*(x1**2 + x2**2))**2
    return 0.5 + numerator / denominator

def leon_function(x):
    x = np.array(x)
    if len(x) != 2:
        raise ValueError("Leon Function is 2-dimensional")
    x1, x2 = x
    return 100*(x2 - x1**3)**2 + (1 - x1)**2

# ----------------- New Benchmark Functions -----------------
def step_function(x):
    x = np.array(x)
    return np.sum(np.floor(x + 0.5)**2)

def stepint_function(x):
    x = np.array(x)
    return np.sum(np.floor(x)**2)

def schwefel_12(x):
    x = np.array(x)
    cum_sum = np.cumsum(x)
    return np.sum(cum_sum**2)

def dixon_price(x):
    x = np.array(x)
    n = len(x)
    term1 = (x[0] - 1)**2
    term2 = np.sum([i * (2*x[i]**2 - x[i-1])**2 for i in range(1, n)])
    return term1 + term2

def powell_singular(x):
    x = np.array(x)
    n = len(x)
    total = 0.0
    for i in range(n-3):
        total += (x[i] + 10*x[i+1])**2 + 5*(x[i+2] - x[i+3])**2 + (x[i+1] - 2*x[i+2])**4 + 10*(x[i] - x[i+3])**4
    return total

def beale_function(x):
    x = np.array(x)
    if len(x) != 2:
        raise ValueError("Beale Function is 2-dimensional")
    x1, x2 = x
    return (1.5 - x1 + x1*x2)**2 + (2.25 - x1 + x1*x2**2)**2 + (2.625 - x1 + x1*x2**3)**2

def brent_function(x):
    x = np.array(x)
    if len(x) != 2:
        raise ValueError("Brent Function is 2-dimensional")
    x1, x2 = x
    return (x1 + 10*x2)**2 + 5*(x1 - x2)**2 + (x2 - 2*x1)**4 + 10*(x1 - x2)**4

def matyas_function(x):
    x = np.array(x)
    if len(x) != 2:
        raise ValueError("Matyas Function is 2-dimensional")
    x1, x2 = x
    return 0.26*(x1**2 + x2**2) - 0.48*x1*x2

# ----------------- Function Settings Dictionary -----------------
function_settings = {
    1: {"name": "Sphere", "function": sphere, "dimension": 30, "lower_bound": -6, "upper_bound": 6, "target_fitness": 0.0001},
    2: {"name": "Quartic", "function": quartic, "dimension": 30, "lower_bound": -1.28, "upper_bound": 1.28, "target_fitness": 0.0001},
    3: {"name": "Powell Sum Function", "function": powell_sum, "dimension": 30, "lower_bound": -1, "upper_bound": 1, "target_fitness": 0.0001},
    4: {"name": "Schwefel 2.20 Function", "function": schwefel_220, "dimension": 30, "lower_bound": -100, "upper_bound": 100, "target_fitness": 0.0001},
    5: {"name": "Schwefel 2.21 Function", "function": schwefel_221, "dimension": 30, "lower_bound": -100, "upper_bound": 100, "target_fitness": 0.0001},
    6: {"name": "Schwefel 2.22 Function", "function": schwefel_222, "dimension": 30, "lower_bound": -1, "upper_bound": 1, "target_fitness": 0.0001},
    7: {"name": "Schwefel 2.23 Function", "function": schwefel_223, "dimension": 30, "lower_bound": -10, "upper_bound": 10, "target_fitness": 0.0001},
    8: {"name": "Brown Function", "function": brown_function, "dimension": 30, "lower_bound": -1, "upper_bound": 4, "target_fitness": 0.0001},
    9: {"name": "Zakharov Function", "function": zakharov_function, "dimension": 30, "lower_bound": -5, "upper_bound": 10, "target_fitness": 0.0001},
    10: {"name": "Xin-She Yang N.3 Function", "function": xin_she_yang_n3, "dimension": 30, "lower_bound": -2*np.pi, "upper_bound": 2*np.pi, "target_fitness": 0.0001},
    11: {"name": "Three-Hump Camel Function", "function": three_hump_camel, "dimension": 2, "lower_bound": -5, "upper_bound": 5, "target_fitness": 0.0001},
    12: {"name": "Booth Function", "function": booth_function, "dimension": 2, "lower_bound": -10, "upper_bound": 10, "target_fitness": 0.0001},
    13: {"name": "Schaffer N.4 Function", "function": schaffer_n4, "dimension": 2, "lower_bound": -100, "upper_bound": 100, "target_fitness": 0.0001},
    14: {"name": "Leon Function", "function": leon_function, "dimension": 2, "lower_bound": -1.2, "upper_bound": 1.2, "target_fitness": 0.0001},
    15: {"name": "Step Function", "function": step_function, "dimension": 30, "lower_bound": -100, "upper_bound": 100, "target_fitness": 0.0001},
    16: {"name": "Stepint Function", "function": stepint_function, "dimension": 30, "lower_bound": -5.12, "upper_bound": 5.12, "target_fitness": 0.0001},
    17: {"name": "Schwefel 1.2 Function", "function": schwefel_12, "dimension": 30, "lower_bound": -100, "upper_bound": 100, "target_fitness": 0.0001},
    18: {"name": "Dixon-Price Function", "function": dixon_price, "dimension": 30, "lower_bound": -10, "upper_bound": 10, "target_fitness": 0.0001},
    19: {"name": "Powell's Singular Function", "function": powell_singular, "dimension": 30, "lower_bound": -1, "upper_bound": 1, "target_fitness": 0.0001},
    20: {"name": "Beale Function", "function": beale_function, "dimension": 2, "lower_bound": -4.5, "upper_bound": 4.5, "target_fitness": 0.0001},
    21: {"name": "Brent Function", "function": brent_function, "dimension": 2, "lower_bound": -10, "upper_bound": 10, "target_fitness": 0.0001},
    22: {"name": "Matyas Function", "function": matyas_function, "dimension": 2, "lower_bound": -10, "upper_bound": 10, "target_fitness": 0.0001}
}

# ----------------- User Input -----------------
print("Select a function:")
for key, val in function_settings.items():
    print(f"{key}) {val['name']}")
user_choice = int(input("Enter the number of the function: ").strip())

if user_choice not in function_settings:
    raise ValueError("Invalid selection!")

# ----------------- Set Parameters Based on User Choice -----------------
settings = function_settings[user_choice]
fitness_function = settings["function"]
dimension = settings["dimension"]
lower_bound = settings["lower_bound"]
upper_bound = settings["upper_bound"]
target_fitness = settings["target_fitness"]
fitness_name = settings["name"]

# ----------------- PSO Hyperparameters -----------------
population_size = dimension
max_iterations = 40000
w = 0.74
c1 = 1.42
c2 = 1.42
stall_limit = 10000
epsilon = 1e-6

# ----------------- Run PSO 20 Times -----------------
n_runs = 20
best_fitness_list = []

for run in range(n_runs):
    positions = np.random.uniform(lower_bound, upper_bound, (population_size, dimension))
    velocities = np.random.uniform(-abs(upper_bound - lower_bound), abs(upper_bound - lower_bound), (population_size, dimension))
    
    personal_best_positions = positions.copy()
    personal_best_scores = np.array([fitness_function(p) for p in positions])
    
    global_best_idx = np.argmin(personal_best_scores)
    global_best_position = personal_best_positions[global_best_idx].copy()
    global_best_score = personal_best_scores[global_best_idx]
    
    stall_counter = 0
    
    for iteration in range(max_iterations):
        for i in range(population_size):
            r1, r2 = np.random.rand(dimension), np.random.rand(dimension)
            velocities[i] = w*velocities[i] + c1*r1*(personal_best_positions[i]-positions[i]) + c2*r2*(global_best_position-positions[i])
            positions[i] += velocities[i]
            positions[i] = np.clip(positions[i], lower_bound, upper_bound)
            
            score = fitness_function(positions[i])
            if score < personal_best_scores[i]:
                personal_best_scores[i] = score
                personal_best_positions[i] = positions[i].copy()
        
        min_idx = np.argmin(personal_best_scores)
        if personal_best_scores[min_idx] < global_best_score:
            previous_best = global_best_score
            global_best_score = personal_best_scores[min_idx]
            global_best_position = personal_best_positions[min_idx].copy()
        else:
            previous_best = global_best_score
        
        if abs(global_best_score - previous_best) < epsilon:
            stall_counter += 1
        else:
            stall_counter = 0
        
        if global_best_score <= target_fitness or stall_counter >= stall_limit:
            break
    
    best_fitness_list.append(global_best_score)
    print(f"Run {run+1}/{n_runs} - Best fitness: {global_best_score:.6f}")

# ----------------- Summary -----------------
mean_best = np.mean(best_fitness_list)
std_best = np.std(best_fitness_list)
print(f"\nFunction: {fitness_name}")
print(f"Best fitness over {n_runs} runs: {best_fitness_list}")
print(f"Mean of best fitness: {mean_best:.6f}")
print(f"Standard deviation of best fitness: {std_best:.6f}")
