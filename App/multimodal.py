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
def schwefel_226(x):
    return -np.sum([xi * np.sin(np.sqrt(abs(xi))) for xi in x])

def rastrigin(x):
    n = len(x)
    return 10*n + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

def periodic(x):
    x = np.array(x)
    return 1 + np.sum(np.sin(x)**2) - 0.1 * np.exp(np.sum(x**2))

def qing(x):
    x = np.array(x)
    return np.sum((x**2 - np.arange(1, len(x)+1))**2)

def alpine_n1(x):
    x = np.array(x)
    return np.sum(np.abs(x * np.sin(x) + 0.1 * x))

def ackley(x):
    x = np.array(x)
    d = len(x)
    sum_sq = np.sum(x**2)
    return -200 * np.exp(-0.2 * np.sqrt(sum_sq / d))


def salomon(x):
    x = np.array(x)
    sum_sq = np.sum(x**2)
    sqrt_sum = np.sqrt(sum_sq)
    return 1 - np.cos(2 * np.pi * sqrt_sum) + 0.1 * sqrt_sum

def styblinski_tang(x):
    x = np.array(x)
    return 0.5 * np.sum(x**4 - 16*x**2 + 5*x)

def griewank(x):
    x = np.array(x)
    sum_part = np.sum(x**2 / 4000)
    prod_part = np.prod(np.cos(x / np.sqrt(np.arange(1, len(x)+1))))
    return 1 + sum_part - prod_part

def xin_she_yang_n4(x):
    x = np.array(x)
    sum1 = np.sum(np.sin(x)**2)
    sum2 = np.sum(x**2)
    sum3 = np.sum(np.sin(np.sqrt(np.abs(x)))**2)
    return (sum1 - np.exp(-sum2)) * np.exp(-sum3)

def xin_she_yang_n2(x):
    x = np.array(x)
    sum_abs = np.sum(np.abs(x))
    sum_sin = np.sum(np.sin(x**2))
    return sum_abs * np.exp(-sum_sin)

def generalized_penalized(x):
    x = np.array(x)
    n = len(x)
    term1 = np.sin(3 * np.pi * x[0])**2
    term2 = np.sum((x[:-1] - 1)**2 * (1 + np.sin(3 * np.pi * x[1:])**2))
    # اگر تعریف کامل شامل ترم انتهایی باشد می‌توانیم اضافه کنیم:
    # term3 = (x[-1] - 1)**2 * (1 + np.sin(2 * np.pi * x[-1])**2)
    return 0.1 * (term1 + term2)

def egg_crate(x):
    return x[0]**2 + x[1]**2 + 25*(np.sin(x[0])**2 + np.sin(x[1])**2)

def ackley_n3(x):
    x1, x2 = x
    return -200 * np.exp(-0.2 * np.sqrt(x1**2 + x2**2)) + 5 * np.exp(np.cos(3*x1) + np.sin(3*x2))

def adjiman(x):
    x1, x2 = x
    return np.cos(x1) * np.sin(x2) - x1 / (x2**2 + 1)

def bird(x):
    x1, x2 = x
    return np.sin(x1)*np.exp((1-np.cos(x2))**2) + np.cos(x2)*np.exp((1-np.sin(x1))**2) + (x1-x2)**2

def six_hump_camel_back(x):
    x1, x2 = x
    return 4*x1**2 - 2.1*x1**4 + (1/3)*x1**6 + x1*x2 - 4*x2**2 + 4*x2**4

def branin_rcos(x):
    x1, x2 = x
    f1 = (x2 - 5.1/(4*np.pi**2)*x1**2 + 5/np.pi*x1 - 6)**2
    f2 = 10*(1 - 1/(8*np.pi))*np.cos(x1)
    f3 = 10
    e = 1e-6  # جلوگیری از تقسیم بر صفر
    return -1 / (f1 + f2 + f3 + e)

def hartman1(x):
    import numpy as np
    a = np.array([[3.0, 10, 30],
                  [0.1, 10, 35],
                  [3.0, 10, 30],
                  [0.1, 10, 35]])
    c = np.array([1.0, 1.2, 3.0, 3.2])
    p = np.array([[0.3689, 0.1170, 0.2673],
                  [0.4699, 0.4387, 0.7470],
                  [0.1091, 0.8732, 0.5547],
                  [0.03815, 0.5743, 0.8828]])

    total = 0
    for i in range(4):
        inner_sum = np.sum(a[i] * (x - p[i]) ** 2)
        total += c[i] * np.exp(-inner_sum)
    return -total


def hartman2(x):
    import numpy as np
    a = np.array([
        [10, 3, 17, 3.5, 1.7, 8],
        [0.05, 10, 17, 0.1, 8, 14],
        [3, 3.5, 1.7, 10, 17, 8],
        [17, 8, 0.05, 10, 0.1, 14]
    ])
    c = np.array([1.0, 1.2, 3.0, 3.2])
    p = np.array([
        [0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886],
        [0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991],
        [0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650],
        [0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381]
    ])

    total = 0
    for i in range(4):
        inner_sum = np.sum(a[i] * (x - p[i]) ** 2)
        total += c[i] * np.exp(-inner_sum)
    return -total

def cross_in_tray(x):
    import numpy as np
    x1, x2 = x
    exp_term = np.abs(100 - np.sqrt(x1**2 + x2**2) / np.pi)
    return -0.0001 * (np.abs(np.sin(x1) * np.sin(x2) * np.exp(exp_term)) + 1)**0.1

def bartels_conn(x):
    x1, x2 = x
    return np.abs(x1**2 + x2**2 + x1*x2) + np.abs(np.sin(x1)) + np.abs(np.cos(x2))


# ----------------- Function Selection -----------------
print("Select fitness function:")
print("24: Schwefel's No.2.26 (n=50, range [-500,500])")
print("25: Rastrigin Function (n=50, range [-5.12,5.12])")
print("26: Periodic Function (n=50, range [-10,10])")
print("27: Qing (n=50, range [-500,500])")
print("28: Alpine N.1 Function (n=50, range [-10,10])")
print("29: Ackley Function (n=50, range [-32,32])")
print("30: Salomon Function (n=50, range [-100,100])")
print("31: Styblinski-Tang Function (n=50, range [-5,5])")
print("32: Griewank Function (n=50, range [-100,100])")
print("33: Xin-She Yang Function N4 (n=50, range [-10,10])")
print("34: Xin-She Yang N.2 Function (n=50, range [-2π, 2π])")
print("35: Generalized Penalized Function (n=50, range [-50, 50])")
print("36: Egg Crate Function (n=2, range [-π, π])")
print("37: Ackley N.3 Function (n=2, range [-5, 5])")
print("38: Adjiman Function (n=2, range [-1, 2])")
print("39: Bird Function (n=2, range [-2*pi, 2*pi])")
print("40: Six-Hump Camel-Back Function (n=2, range [-5, 5])")
print("41: Branin's RCOS Function (n=2, range [-5, 10])")
print("42: Hartman's Function No.1 (n=3, range [0,1])")
print("43: Hartman's Function No.2 (n=6, range [0,1])")
print("44: Cross-in-Tray (n=2, range [-10,10])")
print("45: Bartels Conn (n=2, range [-500,500])")



choice = input("Enter n: ")

if choice == "24":
    fitness_name = "Schwefel's No.2.26"
    dimension = 50
    lower_bound = -500
    upper_bound = 500
    population_size = 50
    target_fitness = 0.001
    def fitness_function(x):
        return -schwefel_226(x)
 # بیشینه‌سازی: منفی تابع

elif choice == "25":
    fitness_name = "Rastrigin"
    dimension = 50
    lower_bound = -5.12
    upper_bound = 5.12
    population_size = 50
    target_fitness = 0.001
    def fitness_function(x):
        return -rastrigin(x)

elif choice == "26":
    fitness_name = "Periodic"
    dimension = 50
    lower_bound = -10
    upper_bound = 10
    population_size = 50
    target_fitness = 0.9
    def fitness_function(x):
        return -periodic(x)

elif choice == "27":
    fitness_name = "Qing"
    dimension = 50
    lower_bound = -500
    upper_bound = 500
    population_size = 50
    target_fitness = 0.001
    def fitness_function(x):
        return -qing(x)

elif choice == "28":
    fitness_name = "Alpine N.1"
    dimension = 50
    lower_bound = -10
    upper_bound = 10
    population_size = 50
    target_fitness = 0.001
    def fitness_function(x):
        return -alpine_n1(x)

elif choice == "29":
    fitness_name = "Ackley"
    dimension = 50
    lower_bound = -32
    upper_bound = 32
    population_size = 50
    target_fitness = 0.001
    def fitness_function(x):
        return -ackley(x)

elif choice == "30":
    fitness_name = "Salomon"
    dimension = 50
    lower_bound = -100
    upper_bound = 100
    population_size = 50
    target_fitness = 0.001
    def fitness_function(x):
        return -salomon(x)

elif choice == "31":
    fitness_name = "Styblinski-Tang"
    dimension = 50
    lower_bound = -5
    upper_bound = 5
    population_size = 50
    target_fitness = -39.16599 * dimension
    def fitness_function(x):
        return -styblinski_tang(x)

elif choice == "32":
    fitness_name = "Griewank"
    dimension = 50
    lower_bound = -100
    upper_bound = 100
    population_size = 50
    target_fitness = 0.001  # Griewank حداقل ≈ 0
    def fitness_function(x):
        return -griewank(x)

elif choice == "33":
    fitness_name = "Xin-She Yang N4"
    dimension = 50
    lower_bound = -10
    upper_bound = 10
    population_size = 50
    target_fitness = -1  # Xin-She Yang حداقل ≈ -1
    def fitness_function(x):
        return -xin_she_yang_n4(x)

elif choice == "34":
    fitness_name = "Xin-She Yang N.2"
    dimension = 50
    lower_bound = -2 * np.pi
    upper_bound = 2 * np.pi
    population_size = 50
    target_fitness = 0.001  # حداقل تابع تقریباً 0.001
    def fitness_function(x):
        return -xin_she_yang_n2(x)

elif choice == "35":
    fitness_name = "Generalized Penalized"
    dimension = 50
    lower_bound = -50
    upper_bound = 50
    population_size = 50
    target_fitness = 0.001  # حداقل تابع تقریباً 0
    def fitness_function(x):
        return -generalized_penalized(x)

elif choice == "36":
    fitness_name = "Egg Crate"
    dimension = 2
    lower_bound = -np.pi  # معمولا برای این تابع بازه [-π, π] یا [-5, 5] استفاده میشه
    upper_bound = np.pi
    population_size = 20
    target_fitness = 0.001
    def fitness_function(x):
        return -egg_crate(x)

elif choice == "37":
    fitness_name = "Ackley N.3"
    dimension = 2
    lower_bound = -5
    upper_bound = 5
    population_size = 20
    target_fitness = -195.629  # مقدار مینیمم سراسری
    def fitness_function(x):
        return -ackley_n3(x)

elif choice == "38":
    fitness_name = "Adjiman"
    dimension = 2
    lower_bound = -1
    upper_bound = 2
    population_size = 20
    target_fitness = -2.02181  # مقدار مینیمم سراسری
    def fitness_function(x):
        return -adjiman(x)

elif choice == "39":
    fitness_name = "Bird"
    dimension = 2
    lower_bound = -2*np.pi
    upper_bound = 2*np.pi
    population_size = 20
    target_fitness = -106.7645  # مقدار مینیمم سراسری
    def fitness_function(x):
        return -bird(x)

elif choice == "40":
    fitness_name = "Six-Hump Camel-Back"
    dimension = 2
    lower_bound = -5
    upper_bound = 5
    population_size = 20
    target_fitness = -1.0316  # مقدار مینیمم سراسری
    def fitness_function(x):
        return -six_hump_camel_back(x)

elif choice == "41":
    fitness_name = "Branin's RCOS"
    dimension = 2
    lower_bound = -5
    upper_bound = 10
    population_size = 20
    target_fitness = 0.39788  # مقدار مینیمم / بیشینه‌سازی
    def fitness_function(x):
        return -branin_rcos(x)

elif choice == "42":
    fitness_name = "Hartman's Function No.1"
    dimension = 3
    lower_bound = 0
    upper_bound = 1
    population_size = 30  # تعداد مناسب جمعیت برای 3 بعد
    target_fitness = -3.8627  # مقدار بهینه
    def fitness_function(x):
        return -hartman1(x)

elif choice == "43":
    fitness_name = "Hartman's Function No.2"
    dimension = 6
    lower_bound = 0
    upper_bound = 1
    population_size = 50  # جمعیت مناسب برای 6 بعد
    target_fitness = -3.3223  # مقدار بهینه
    def fitness_function(x):
        return -hartman2(x)

elif choice == "44":
    fitness_name = "Cross-in-Tray"
    dimension = 2
    lower_bound = -10
    upper_bound = 10
    population_size = 50
    target_fitness = -2.0626  # مقدار بهینه
    def fitness_function(x):
        return -cross_in_tray(x)

elif choice == "45":
    fitness_name = "Bartels Conn"
    dimension = 2
    lower_bound = -500
    upper_bound = 500
    population_size = 50
    target_fitness = 1  # مقدار بهینه
    def fitness_function(x):
        return -bartels_conn(x)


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
