import random
import numpy as np

np.set_printoptions(precision=15, suppress=False)

chromosome_length = 10
lower_bound = 0
upper_bound = 10

population_size = 10


def fitness_function(x):
    return 1 / (1 + np.sum(np.square(x)))


def create_chromosome():
    return np.random.uniform(lower_bound, upper_bound, chromosome_length)

chromosome = create_chromosome()
fitness = fitness_function(chromosome)

# print(chromosome)
# print(fitness)

def initial_population():
    population = []
    for _ in range(population_size):
        chromosome = create_chromosome()
        population.append(chromosome)
    return population

def calculate_fitness(population):
    res = []
    for i in range(population_size):
        res.append(fitness_function(population[i]))
    return res

population = initial_population()

# print(population)

def random_selection(population):
    return random.choice(population)

def proportional_selection(population):
    fitness_values = calculate_fitness(population)
    total_fitness = sum(fitness_values)
    P_i = []
    for i in range(population_size):
        P_i.append(fitness_values[i] / total_fitness)

    # selected_index = np.random.choice(len(population), p=P_i)

    w = 0
    roulette_wheel = []
    for i in range(population_size):
        w += P_i[i]
        roulette_wheel.append(w)

    r = np.random.uniform(0, 1)
    for i, p in enumerate(roulette_wheel):
        if r <= p:
            return population[i]

def find_min(lst):
    my_min = float('inf')
    index = -1
    for i, v in enumerate(lst):
        if v is None:
            continue
        if float(v) < my_min:
            my_min = float(v)
            index = i
    lst[index] = None
    return index

def rank_based_selection(population):
    fitness_values = calculate_fitness(population)

    sorted_fit = []
    for _ in range(population_size):
        sorted_fit.append(find_min(fitness_values)) # listi az index ha

    sum_rank = 0
    for i in range(population_size):
        sum_rank += i + 1

    P = []
    for i in sorted_fit:
        p = (i + 1) / (sum_rank)
        P.append(p)

    w = 0
    roulette_wheel = []
    for i in range(population_size):
        w += P[i]
        roulette_wheel.append(w)

    r = np.random.uniform(0, 1)
    for i, p in enumerate(roulette_wheel):
        if r <= p:
            return population[sorted_fit[i]]

def tournament_selection(population, t):
    selected = random.sample(population, t)
    fitness_values = []
    for i in selected:
        fitness_values.append(fitness_function(i))
    best_chromosome = selected[fitness_values.index(max(fitness_values))]
    return best_chromosome

def find_max(lst):
    my_max = float('-inf')
    index = -1
    for i, v in enumerate(lst):
        if v is None:
            continue
        if float(v) > my_max:
            my_max = float(v)
            index = i
    if index != -1:
        lst[index] = None
    return index

def truncation_selection(population, h):
    n = int(h * population_size)
    fitness_values = calculate_fitness(population)
    selected = []
    for i in range(n):
        temp = find_max(fitness_values)
        selected.append(temp)
    selected_chromosome = np.random.choice(selected)
    return selected_chromosome



# print(population)
# print(calculate_fitness(population))

parent_1 = random_selection(population)
parent_2 = rank_based_selection(population)


def digits_to_np_float_array(digits):
    """
    Converts a list of digits (e.g., [1, 2, 4]) into a NumPy array with a single float [0.124].
    """
    as_str = '0.' + ''.join(map(str, digits))
    as_float = float(as_str)
    return np.array([as_float])

def simple_cross_over(parent_1, parent_2, alfa):

    p1 = [int(d) for d in str(parent_1[0])[2:]]
    p2 = [int(d) for d in str(parent_2[0])[2:]]

    point = random.randint(1, len(p1))
    child_1 = p1[:point]
    child_2 = p2[:point]
    ch1 = p1[point:]
    ch2 = p2[point:]
    for i in range(len(ch1)):
        x = (ch1[i] * alfa)
        child_1.append(int(x))
    for j in range(len(ch2)):
        x = (ch2[j] * (1 - alfa))
        child_2.append(int(x))

    child_1 = digits_to_np_float_array(child_1)
    child_2 = digits_to_np_float_array(child_2)
    return child_1, child_2

def simple_arithmetic_cross_over(parent_1, parent_2, alfa):
    child_1 = [int(d) for d in str(parent_1[0])[2:]]
    child_2 = [int(d) for d in str(parent_2[0])[2:]]

    point = random.randint(1, len(child_1))
    x = child_1[point] * alfa
    child_1[point] = int(x)

    y = child_2[point] * (1 - alfa)
    child_2[point] = int(y)

    child_1 = digits_to_np_float_array(child_1)
    child_2 = digits_to_np_float_array(child_2)
    return child_1, child_2

def whole_arithmetic_cross_over(parent_1, parent_2, alfa):
    child_1 = [int(d) for d in str(parent_1[0])[2:]]
    child_2 = [int(d) for d in str(parent_2[0])[2:]]


    for i in range(len(child_1)):
        child_1[i] = int(child_1[i] * alfa)

    for j in range(len(child_2)):
        child_2[j] = int(child_2[j] * (1 - alfa))

    child_1 = digits_to_np_float_array(child_1)
    child_2 = digits_to_np_float_array(child_2)
    return child_1, child_2

max_generations = 100
target_fitness = 0.999999
alfa = 0.5
generation = 0
best_fitness = 0

#--------------------------------------------------------------
best_fitness_history = []
population_fitness_history = []
#-------------------------------------------------------------------

while generation < max_generations and best_fitness < target_fitness:
    #-----------------------------------------
    fitness_values = calculate_fitness(population)
    best_fitness = max(fitness_values)
    best_fitness_history.append(best_fitness)
    population_fitness_history.append(fitness_values.copy())
    #-------------------------------
    print(f"\nGeneration {generation}")

    fitness_values = calculate_fitness(population)
    best_fitness = max(fitness_values)

    print(f"Best Fitness: {best_fitness:.10f}")

    parent_1 = proportional_selection(population)
    parent_2 = rank_based_selection(population)

    # child_1, child_2 = whole_arithmetic_cross_over(parent_1, parent_2, alfa) # very fast
    child_1, child_2 = simple_cross_over(parent_1, parent_2, alfa)

    population = sorted(population, key=fitness_function)  # از بد به خوب
    population[0] = child_1
    population[1] = child_2

    generation += 1
