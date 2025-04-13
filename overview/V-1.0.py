import random

import numpy as np

chromosome_length = 1
lower_bound = 0
upper_bound = 1

population_size = 7


def fitness_function(x):
    return 1 / (1 + np.sum(np.square(x)))
    # return x -1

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



print(population)

print(calculate_fitness(population))
print(truncation_selection(population, 0.5))
