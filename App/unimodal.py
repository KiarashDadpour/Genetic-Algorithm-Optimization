import random
import numpy as np

np.set_printoptions(precision=6, suppress=True)

# ---------------- GA Parameters ----------------

max_generations = 40000
target_fitness = None  # براساس تابع انتخاب می‌شود
alfa = 0.5
elitism_count = 2
mutation_rate = 0.01
stall_limit = 5000  # نسل بدون تغییر برای توقف زودهنگام
display_interval = 200

# ----------------- Benchmark Functions -----------------
def sphere(x):
    return np.sum(x**2)

def quartic(x):
    return np.sum([(i+1) * (x[i]**4) for i in range(len(x))]) + np.random.rand()

def powell_sum(x):
    return np.sum([abs(x[i])**(i+1) for i in range(len(x))])

def schwefel_2_20(x):
    return np.sum([abs(x[i]) for i in range(len(x))])

def schwefel_2_21(x):
    return np.max(np.abs(x))

def step_function(x):
    return np.sum(np.floor(np.abs(x)))

def stepint_function(x):
    return 25 + np.sum(np.floor(x))

def schwefel_1_2(x):
    x = np.array(x)
    return np.sum([np.sum(x[:i+1])**2 for i in range(len(x))])

def schwefel_2_22(x):
    x = np.array(x)
    return np.sum(np.abs(x)) + np.prod(np.abs(x))

def schwefel_2_23(x):
    x = np.array(x)
    return np.sum(x**10)

def rosenbrock(x, a=1, b=100):
    x = np.array(x)
    return np.sum(b * (x[1:] - x[:-1]**2)**2 + (a - x[:-1])**2)

def brown(x):
    x = np.array(x)
    return np.sum((x[:-1]**2)**(x[1:]**2 + 1) + (x[1:]**2)**(x[:-1]**2 + 1))

def dixon_price(x):
    x = np.array(x)
    n = len(x)
    term1 = (x[0] - 1)**2
    term2 = np.sum([i * (2 * x[i]**2 - x[i-1])**2 for i in range(1, n)])
    return term1 + term2

def powell_singular(x):
    x = np.array(x)
    # فرض بر این است که طول x حداقل 4 باشد
    term1 = (x[0] + 10*x[1])**2
    term2 = 5 * (x[2] - x[3])**2
    term3 = (x[1] - 2*x[2])**4
    term4 = 10 * (x[0] - x[3])**4
    return term1 + term2 + term3 + term4

def zakharov(x):
    x = np.array(x)
    n = len(x)
    sum1 = np.sum(x**2)
    sum2 = np.sum(0.5 * np.arange(1, n+1) * x)
    return sum1 + sum2**2 + sum2**4

def xin_she_yang(x):
    x = np.array(x)
    n = len(x)
    epsilons = np.random.uniform(0, 1, n)  # ε_i ∈ [0,1)
    return np.sum(epsilons * np.abs(x)**(np.arange(1, n+1)))

def three_hump_camel_back(x):
    x1, x2 = x
    return 2*x1**2 - 1.05*x1**4 + (1/6)*x1**6 + x1*x2 + x2**2

def beale(x):
    x1, x2 = x
    return (1.5 - x1 + x1*x2)**2 + (2.25 - x1 + x1*x2**2)**2 + (2.625 - x1 + x1*x2**3)**2

def booth(x):
    x1, x2 = x
    return (x1 + 2*x2 - 7)**2 + (2*x1 + x2 - 5)**2

def brent(x):
    x1, x2 = x
    return (x1 + 10)**2 + (x2 + 10)**2 + np.exp(-x1**2 - x2**2)

def matyas(x):
    x1, x2 = x
    return 0.26 * (x1**2 + x2**2) - 0.48 * x1 * x2

def schaffer_n4(x):
    x1, x2 = x
    numerator = np.cos(np.sin(abs(x1**2 - x2**2)))**2 - 0.5
    denominator = (1 + 0.001 * (x1**2 + x2**2))**2
    return 0.5 + numerator / denominator

def leon(x):
    x1, x2 = x
    return 100*(x2 - x1**3)**2 + (1 - x1)**2




# ----------------- Function Selection -----------------
print("Select fitness function:")
print("1: Sphere (n=50, range [-6,6])")
print("2: Quartic (n=50, range [-1.28,1.28])")
print("3: Powell Sum (n=50, range [-1,1])")
print("4: Schwefel 2.20 (n=50, range [-100,100])")
print("5: Schwefel 2.21 (n=50, range [-100,100])")
print("6: Step Function (n=50, range [-100,100])")
print("7: Stepint Function (n=50, range [-5.12,5.12])")
print("8: Schwefel's Function No.1.2 (n=50, range [-100,100])")
print("9: Schwefel 2.22 Function (n=50, range [-100,100])")
print("10: Schwefel 2.23 Function (n=50, range [-10,10])")
print("11: Rosenbrock Function (n=50, range [-30,30])")
print("12: Brown Function (n=50, range [-1,4])")
print("13: Dixon-Price Function (n=50, range [-10,10])")
print("14: Powell’s Singular Function (n=50, range [-10,10])")
print("15: Zakharov Function (n=50, range [-5,10])")
print("16: Xin-She Yang Function (n=50, range [-20,20])")
print("17: Three-Hump Camel-Back Function (n=2, range [-5,5])")
print("18: Beale Function (n=2, range [-4.5,4.5])")
print("19: Booth Function (n=2, range [-10,10])")
print("20: Brent Function (n=2, range [-10,10])")
print("21: Matyas Function (n=2, range [-10,10])")
print("22: Schaffer N. 4 Function (n=2, range [-100,100])")
print("23: Leon Function (n=2, range [-1.2,1.2])")


choice = input("Enter n: ")

if choice == "1":
    fitness_name = "Sphere"
    dimension = 50
    lower_bound = -6
    upper_bound = 6
    population_size = dimension
    target_fitness = 0.001  # Sphere حداقل = 0
    def fitness_function(x):
        return -sphere(x)  # بیشینه‌سازی: منفی تابع
elif choice == "2":
    fitness_name = "Quartic"
    dimension = 50
    lower_bound = -1.28
    upper_bound = 1.28
    population_size = dimension
    target_fitness = 0.001  # Quartic حداقل ≈ 0
    def fitness_function(x):
        return -quartic(x)
elif choice == "3":
    fitness_name = "Powell Sum"
    dimension = 50
    lower_bound = -1
    upper_bound = 1
    population_size = dimension
    target_fitness = 0.001  # Powell Sum حداقل ≈ 0
    def fitness_function(x):
        return -powell_sum(x)

elif choice == "4":
    fitness_name = "Schwefel 2.20"
    dimension = 50
    lower_bound = -100
    upper_bound = 100
    population_size = dimension
    target_fitness = 0.001  # Schwefel 2.20 حداقل ≈ 0
    def fitness_function(x):
        return -schwefel_2_20(x)

elif choice == "5":
    fitness_name = "Schwefel 2.21"
    dimension = 50
    lower_bound = -100
    upper_bound = 100
    population_size = dimension
    target_fitness = 0.001  # Schwefel 2.21 حداقل ≈ 0
    def fitness_function(x):
        return -schwefel_2_21(x)

elif choice == "6":
    fitness_name = "Step Function"
    dimension = 50
    lower_bound = -100
    upper_bound = 100
    population_size = dimension
    target_fitness = 0.001  # Step Function حداقل ≈ 0
    def fitness_function(x):
        return -step_function(x)

elif choice == "7":
    fitness_name = "Stepint Function"
    dimension = 50
    lower_bound = -5.12
    upper_bound = 5.12
    population_size = dimension
    target_fitness = 0.001  # Stepint Function حداقل ≈ 0
    def fitness_function(x):
        return -stepint_function(x)

elif choice == "8":
    fitness_name = "Schwefel 1.2 Function"
    dimension = 50
    lower_bound = -500
    upper_bound = 500
    population_size = dimension
    target_fitness = 0.001  # Schwefel 1.2 Function حداقل ≈ 0
    def fitness_function(x):
        return -schwefel_1_2(x)

elif choice == "9":
    fitness_name = "Schwefel 2.22 Function"
    dimension = 50
    lower_bound = -100
    upper_bound = 100
    population_size = dimension
    target_fitness = 0.001  # حداقل ≈ 0
    def fitness_function(x):
        return -schwefel_2_22(x)

elif choice == "10":
    fitness_name = "Schwefel 2.23 Function"
    dimension = 50
    lower_bound = -10
    upper_bound = 10
    population_size = dimension
    target_fitness = 0.001  # حداقل ≈ 0
    def fitness_function(x):
        return -schwefel_2_23(x)

elif choice == "11":
    fitness_name = "Rosenbrock Function"
    dimension = 50
    lower_bound = -5
    upper_bound = 5
    population_size = dimension
    target_fitness = 0.001  # حداقل ≈ 0
    def fitness_function(x):
        return -rosenbrock(x)

elif choice == "12":
    fitness_name = "Brown Function"
    dimension = 50
    lower_bound = -1
    upper_bound = 4
    population_size = dimension
    target_fitness = 0.001  # حداقل تقریبی
    def fitness_function(x):
        return -brown(x)

elif choice == "13":
    fitness_name = "Dixon-Price Function"
    dimension = 50
    lower_bound = -10
    upper_bound = 10
    population_size = dimension
    target_fitness = 0.001  # حداقل تقریبی
    def fitness_function(x):
        return -dixon_price(x)

elif choice == "14":
    fitness_name = "Powell’s Singular Function"
    dimension = 50
    lower_bound = -10
    upper_bound = 10
    population_size = dimension
    target_fitness = 0.001  # حداقل تقریبی
    def fitness_function(x):
        return -powell_singular(x)

elif choice == "15":
    fitness_name = "Zakharov Function"
    dimension = 50
    lower_bound = -5
    upper_bound = 10
    population_size = dimension
    target_fitness = 0.001  # حداقل تقریبی
    def fitness_function(x):
        return -zakharov(x)

elif choice == "16":
    fitness_name = "Xin-She Yang"
    dimension = 50
    lower_bound = -20
    upper_bound = 20
    population_size = dimension
    target_fitness = 0.001  # حداقل تقریبی
    def fitness_function(x):
        return -xin_she_yang(x)

elif choice == "17":
    fitness_name = "Three-Hump Camel-Back"
    dimension = 2
    lower_bound = -5
    upper_bound = 5
    population_size = 50
    target_fitness = 0.001
    def fitness_function(x):
        return -three_hump_camel_back(x)

elif choice == "18":
    fitness_name = "Beale"
    dimension = 2
    lower_bound = -4.5
    upper_bound = 4.5
    population_size = 50
    target_fitness = 0.001
    def fitness_function(x):
        return -beale(x)

elif choice == "19":
    fitness_name = "Booth"
    dimension = 2
    lower_bound = -10
    upper_bound = 10
    population_size = 50
    target_fitness = 0.001
    def fitness_function(x):
        return -booth(x)

elif choice == "20":
    fitness_name = "Brent"
    dimension = 2
    lower_bound = -10
    upper_bound = 10
    population_size = 50
    target_fitness = 0.001
    def fitness_function(x):
        return -brent(x)

elif choice == "21":
    fitness_name = "Matyas"
    dimension = 2
    lower_bound = -10
    upper_bound = 10
    population_size = 50
    target_fitness = 0.001
    def fitness_function(x):
        return -matyas(x)

elif choice == "22":
    fitness_name = "Schaffer N. 4"
    dimension = 2
    lower_bound = -100
    upper_bound = 100
    population_size = 50
    target_fitness = 0.29257
    def fitness_function(x):
        return -schaffer_n4(x)

elif choice == "23":
    fitness_name = "Leon Function"
    dimension = 2
    lower_bound = -1.2
    upper_bound = 1.2
    population_size = 50
    target_fitness = 0.001
    def fitness_function(x):
        return -leon(x)


else:
    raise ValueError("Invalid selection")

# ----------------- GA Helper Functions -----------------
def create_chromosome():
    return np.random.uniform(lower_bound, upper_bound, dimension)

def initial_population():
    return [create_chromosome() for _ in range(population_size)]

def calculate_fitness(pop):
    return [fitness_function(ch) for ch in pop]

def random_selection(population):
    return random.choice(population)

def tournament_selection(population, t=3):
    selected = random.sample(population, t)
    fitness_values = calculate_fitness(selected)
    return selected[np.argmax(fitness_values)]

def truncation_selection(population, h=0.5):
    n = int(h * len(population))  # تعداد کروموزوم‌های برتر
    fitness_values = calculate_fitness(population)
    top_indices = np.argsort(fitness_values)[-n:]  # ایندکس n نفر برتر
    selected_index = np.random.choice(top_indices)
    return population[selected_index]


def proportional_selection(pop):
    fitness_values = calculate_fitness(pop)
    min_fit = min(fitness_values)
    adjusted = [f - min_fit + 1e-6 for f in fitness_values]  # جلوگیری از مقادیر منفی
    total = sum(adjusted)
    probabilities = [f / total for f in adjusted]
    idx = np.random.choice(len(pop), p=probabilities)
    return pop[idx]

def rank_based_selection(pop):
    fitness_values = calculate_fitness(pop)
    sorted_idx = np.argsort(fitness_values)
    ranks = np.arange(1, len(pop)+1)
    probs = ranks / ranks.sum()
    probs = probs[::-1]
    selected = np.random.choice(len(pop), p=probs)
    return pop[sorted_idx[selected]]

def simple_arithmetic_crossover(p1, p2, alfa=0.5):
    point = random.randint(0, len(p1)-1)
    child1 = p1.copy()
    child2 = p2.copy()
    child1[point] = alfa*p1[point] + (1-alfa)*p2[point]
    child2[point] = alfa*p2[point] + (1-alfa)*p1[point]
    return child1, child2

def whole_arithmetic_crossover(p1, p2, alfa=0.5):
    child1 = alfa*p1 + (1-alfa)*p2
    child2 = alfa*p2 + (1-alfa)*p1
    return child1, child2

def mutation(chrom):
    for i in range(len(chrom)):
        if random.random() < mutation_rate:
            chrom[i] = np.random.uniform(lower_bound, upper_bound)
    return chrom

def select_parent(population):
    if random.random() < 0.1:  # 10٪ Random
        return random_selection(population)
    else:  # 90٪ روش اصلی
        if random.random() < 0.5:
            return proportional_selection(population)
        else:
            return proportional_selection(population)

# ----------------- GA Main Function -----------------
def run_ga():
    population = initial_population()
    best_fitness = -np.inf
    stall_counter = 0

    for generation in range(max_generations):
        fitness_values = calculate_fitness(population)
        current_best_idx = np.argmax(fitness_values)
        current_best_fitness = fitness_values[current_best_idx]
        current_best_chrom = population[current_best_idx].copy()

        # نمایش هر display_interval نسل
        if generation % display_interval == 0:
            print(f"\nGeneration {generation}")
            print("Best chromosome:", current_best_chrom)
            print("Best value:", -current_best_fitness)  # تبدیل به مقدار واقعی تابع

        if target_fitness is not None:
            actual_value = -current_best_fitness  # چون تابع بیشینه‌سازی شده
            if actual_value <= target_fitness:
                print(f"\nReached target fitness ≈ {target_fitness:.6f} at generation {generation}.")
                break

        # شرط توقف زودهنگام
        if current_best_fitness <= best_fitness:
            stall_counter += 1
        else:
            stall_counter = 0
            best_fitness = current_best_fitness

        if stall_counter >= stall_limit:
            print(f"\nStopped due to no improvement in {stall_limit} generations.")
            break

        # Elitism
        elite_idx = np.argsort(fitness_values)[-elitism_count:]
        new_population = [population[i].copy() for i in elite_idx]

        # تولید فرزندان
        while len(new_population) < population_size:
            parent1 = select_parent(population)
            parent2 = select_parent(population)

            if random.random() < 0.75:
                if random.random() < 0.5:
                    child1, child2 = simple_arithmetic_crossover(parent1, parent2, alfa)
                else:
                    child1, child2 = whole_arithmetic_crossover(parent1, parent2, alfa)
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            child1 = mutation(child1)
            child2 = mutation(child2)
            new_population.extend([child1, child2])
            if len(new_population) > population_size:
                new_population = new_population[:population_size]

        population = new_population

    # Return best result
    final_fitness = calculate_fitness(population)
    best_idx = np.argmax(final_fitness)
    best_chrom = population[best_idx]
    best_value = -final_fitness[best_idx]
    return best_chrom, best_value

# ----------------- Run 20 Times -----------------
results = []
for i in range(3):
    print(f"\n--- Run {i+1} ---")
    best_chrom, best_value = run_ga()
    results.append(best_value)
    print(f"Run {i+1} Best Value: {best_value:.6f}")

results = np.array(results)
mean_val = results.mean()
std_val = results.std()
best_value  = results.min()
print(results)
print("\n=== Summary ===")
print("Best value:", f"{best_value:.6f}")
print(f"Mean of best values: {mean_val:.6f}")
print(f"Std of best values: {std_val:.6f}")
