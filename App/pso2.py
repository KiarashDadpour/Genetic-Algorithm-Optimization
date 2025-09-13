import numpy as np

# ----------------- Define Functions -----------------
def schwefel_226_function(x):
    x = np.array(x)
    return 418.9829*len(x) - np.sum(x * np.sin(np.sqrt(np.abs(x))))

def rastrigin_function(x):
    x = np.array(x)
    n = len(x)
    return 10*n + np.sum(x**2 - 10 * np.cos(2*np.pi*x))

def periodic_function(x):
    x = np.array(x)
    return 1 + np.sum(np.sin(x)**2) - 0.1 * np.exp(np.sum(x**2))

def qing_function(x):
    x = np.array(x)
    n = len(x)
    return np.sum((x**2 - np.arange(1, n+1))**2)

def alpine_n1_function(x):
    x = np.array(x)
    return np.sum(np.abs(x * np.sin(x) + 0.1 * x))

def xin_she_yang_n2_function(x):
    x = np.array(x)
    return np.sum(np.abs(x)) * np.exp(-np.sum(np.sin(x**2)))

def xin_she_yang_n4_function(x):
    x = np.array(x)
    term1 = np.sum(np.sin(x)**2) - np.exp(-np.sum(x**2))
    term2 = np.exp(-np.sum(np.sin(np.sqrt(np.abs(x)))**2))
    return term1 * term2

def styblinski_tank_function(x):
    x = np.array(x)
    return 0.5 * np.sum(x**4 - 16*x**2 + 5*x)

def salomon_function(x):
    x = np.array(x)
    norm = np.sqrt(np.sum(x**2))
    return 1 - np.cos(2 * np.pi * norm) + 0.1 * norm

def ackley_function(x, a=20, b=0.2, c=2*np.pi):
    x = np.array(x)
    n = len(x)
    sum_sq = np.sum(x**2)
    sum_cos = np.sum(np.cos(c * x))
    term1 = -a * np.exp(-b * np.sqrt(sum_sq / n))
    term2 = -np.exp(sum_cos / n)
    return term1 + term2 + a + np.e

def egg_crate_function(x):
    return x[0]**2 + x[1]**2 + 25*(np.sin(x[0])**2 + np.sin(x[1])**2)

def ackley_n3_function(x):
    return -200 * np.exp(-0.2 * np.sqrt(x[0]**2 + x[1]**2)) + 5 * np.exp(np.cos(3*x[0]) + np.sin(3*x[1]))

def adjiman_function(x):
    return np.cos(x[0]) * np.sin(x[1]) - x[0] / (x[1]**2 + 1)

def bird_function(x):
    x = np.array(x)
    return np.sin(x[0])*np.exp((1-np.cos(x[1]))**2) + np.cos(x[1])*np.exp((1-np.sin(x[0]))**2) + (x[0]-x[1])**2

def cross_in_tray_function(x):
    x = np.array(x)
    abs_term = np.abs(np.sin(x[0]) * np.sin(x[1]) * np.exp(np.abs(100 - np.sqrt(x[0]**2 + x[1]**2)/np.pi)))
    return -0.0001 * (abs_term + 1)**0.1

def bartels_conn_function(x):
    x = np.array(x)
    return np.abs(x[0]**2 + x[1]**2 + x[0]*x[1]) + np.abs(np.sin(x[0])) + np.abs(np.cos(x[1]))

# ----------------- New Functions -----------------
def griewank_function(x):
    x = np.array(x)
    sum_term = np.sum(x**2)/4000
    prod_term = np.prod(np.cos(x/np.sqrt(np.arange(1,len(x)+1))))
    return sum_term - prod_term + 1

def generalized_penalized_function(x):
    x = np.array(x)
    n = len(x)
    y = 1 + (x+1)/4
    term1 = (np.sin(np.pi*y[0]))**2
    term2 = np.sum((y[:-1]-1)**2*(1+10*(np.sin(np.pi*y[1:]))**2))
    term3 = ((y[-1]-1)**2)*(1+(np.sin(2*np.pi*y[-1]))**2)
    term4 = 10*np.sum(np.maximum(0, np.abs(x)-1))
    return term1 + term2 + term3 + term4

def six_hump_camel_back_function(x):
    x1, x2 = x
    return (4 - 2.1*x1**2 + (x1**4)/3)*x1**2 + x1*x2 + (-4 + 4*x2**2)*x2**2

def branin_rcos_function(x):
    a = 1
    b = 5.1/(4*np.pi**2)
    c = 5/np.pi
    r = 6
    s = 10
    t = 1/(8*np.pi)
    x1, x2 = x
    return a*(x2 - b*x1**2 + c*x1 - r)**2 + s*(1-t)*np.cos(x1) + s

def hartman1_function(x):
    alpha = np.array([1.0, 1.2, 3.0, 3.2])
    A = np.array([[3.0, 10, 30],
                  [0.1, 10, 35],
                  [3.0, 10, 30],
                  [0.1, 10, 35]])
    P = 1e-4 * np.array([[3689, 1170, 2673],
                         [4699, 4387, 7470],
                         [1091, 8732, 5547],
                         [381, 5743, 8828]])
    return -np.sum(alpha * np.exp(-np.sum(A*(x-P)**2, axis=1)))

def hartman2_function(x):
    alpha = np.array([1.0, 1.2, 3.0, 3.2])
    A = np.array([[10,3,17,3.5,1.7,8],
                  [0.05,10,17,0.1,8,14],
                  [3,3.5,1.7,10,17,8],
                  [17,8,0.05,10,0.1,14]])
    P = 1e-4 * np.array([[1312,1696,5569,124,8283,5886],
                         [2329,4135,8307,3736,1004,9991],
                         [2348,1451,3522,2883,3047,6650],
                         [4047,8828,8732,5743,1091,381]])
    return -np.sum(alpha * np.exp(-np.sum(A*(x-P)**2, axis=1)))

# ----------------- Function Settings Dictionary -----------------
function_settings = {
    23: {"name": "Schwefel's No.2.26", "function": schwefel_226_function, "dimension": 50, "lower_bound": -500, "upper_bound": 500},
    24: {"name": "Rastrigin Function", "function": rastrigin_function, "dimension": 50, "lower_bound": -5.12, "upper_bound": 5.12},
    25: {"name": "Periodic Function", "function": periodic_function, "dimension": 30, "lower_bound": -10, "upper_bound": 10},
    26: {"name": "Qing Function", "function": qing_function, "dimension": 30, "lower_bound": -500, "upper_bound": 500},
    27: {"name": "Alpine N.1 Function", "function": alpine_n1_function, "dimension": 30, "lower_bound": -10, "upper_bound": 10},
    28: {"name": "Xin-She Yang N.2 Function", "function": xin_she_yang_n2_function, "dimension": 30, "lower_bound": -2*np.pi, "upper_bound": 2*np.pi},
    29: {"name": "Xin-She Yang N.4 Function", "function": xin_she_yang_n4_function, "dimension": 30, "lower_bound": -10, "upper_bound": 10},
    30: {"name": "Styblinski-Tank Function", "function": styblinski_tank_function, "dimension": 30, "lower_bound": -5, "upper_bound": 5},
    31: {"name": "Salomon Function", "function": salomon_function, "dimension": 30, "lower_bound": -100, "upper_bound": 100},
    32: {"name": "Ackley Function", "function": ackley_function, "dimension": 30, "lower_bound": -32, "upper_bound": 32},
    33: {"name": "Egg Crate Function", "function": egg_crate_function, "dimension": 2, "lower_bound": -5, "upper_bound": 5},
    34: {"name": "Ackley N.3 Function", "function": ackley_n3_function, "dimension": 2, "lower_bound": -32, "upper_bound": 32},
    35: {"name": "Adjiman Function", "function": adjiman_function, "dimension": 2, "lower_bound": -1, "upper_bound": 2},
    36: {"name": "Bird Function", "function": bird_function, "dimension": 2, "lower_bound": -2*np.pi, "upper_bound": 2*np.pi},
    37: {"name": "Cross-in-Tray Function", "function": cross_in_tray_function, "dimension": 2, "lower_bound": -10, "upper_bound": 10},
    38: {"name": "Bartels Conn Function", "function": bartels_conn_function, "dimension": 2, "lower_bound": -500, "upper_bound": 500},
    39: {"name": "Griewank Function", "function": griewank_function, "dimension": 50, "lower_bound": -100, "upper_bound": 100},
    40: {"name": "Generalized Penalized Function", "function": generalized_penalized_function, "dimension": 50, "lower_bound": -50, "upper_bound": 50},
    41: {"name": "Six-Hump Camel-Back Function", "function": six_hump_camel_back_function, "dimension": 2, "lower_bound": -5, "upper_bound": 5},
    42: {"name": "Branin RCOS Function", "function": branin_rcos_function, "dimension": 2, "lower_bound": np.array([-5,0]), "upper_bound": np.array([10,15])},
    43: {"name": "Hartman Function No.1", "function": hartman1_function, "dimension": 3, "lower_bound": 0, "upper_bound": 1},
    44: {"name": "Hartman Function No.2", "function": hartman2_function, "dimension": 6, "lower_bound": 0, "upper_bound": 1}
}

# ----------------- PSO Parameters -----------------
max_iterations = 40000
w, c1, c2 = 0.74, 1.42, 1.42
stall_limit = 10000
epsilon = 1e-6
repeats = 20

# ----------------- PSO Algorithm -----------------
def run_pso(fitness_function, dimension, lower_bound, upper_bound, target_fitness=1e-6):
    population_size = dimension
    positions = np.random.uniform(0,1,(population_size,dimension))
    
    # Handle array bounds
    lower = np.array(lower_bound) if isinstance(lower_bound, (list,np.ndarray)) else lower_bound
    upper = np.array(upper_bound) if isinstance(upper_bound, (list,np.ndarray)) else upper_bound
    
    positions = lower + positions*(upper-lower)
    velocities = np.random.uniform(-abs(upper-lower), abs(upper-lower), (population_size, dimension))
    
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
            positions[i] = np.clip(positions[i], lower, upper)
            
            score = fitness_function(positions[i])
            if score < personal_best_scores[i]:
                personal_best_scores[i] = score
                personal_best_positions[i] = positions[i].copy()
        
        min_idx = np.argmin(personal_best_scores)
        previous_best = global_best_score
        if personal_best_scores[min_idx] < global_best_score:
            global_best_score = personal_best_scores[min_idx]
            global_best_position = personal_best_positions[min_idx].copy()
        
        if abs(global_best_score-previous_best) < epsilon:
            stall_counter += 1
        else:
            stall_counter = 0
        
        if global_best_score <= target_fitness or stall_counter >= stall_limit:
            break
    
    return global_best_score, global_best_position

# ----------------- Run Experiments -----------------
print("Select a function:")
for key, val in function_settings.items():
    print(f"{key}) {val['name']}")
user_choice = int(input("Enter the number of the function: ").strip())

if user_choice not in function_settings:
    raise ValueError("Invalid selection!")

settings = function_settings[user_choice]
fitness_function = settings["function"]
dimension = settings["dimension"]
lower_bound = settings["lower_bound"]
upper_bound = settings["upper_bound"]

results = []

for run in range(repeats):
    best_score, best_position = run_pso(fitness_function, dimension, lower_bound, upper_bound)
    results.append(best_score)
    print(f"Run {run+1}: Best fitness = {best_score:.6f}")

# ----------------- Summary -----------------
print("\n========== Summary ==========")
print(f"Function: {settings['name']}")
print(f"Best fitness over {repeats} runs: {np.min(results):.6f}")
print(f"Worst fitness over {repeats} runs: {np.max(results):.6f}")
print(f"Mean fitness: {np.mean(results):.6f}")
print(f"Std fitness: {np.std(results):.6f}")
