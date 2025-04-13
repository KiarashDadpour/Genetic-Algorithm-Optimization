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
