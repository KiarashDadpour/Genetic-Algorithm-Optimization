def tournament_selection(population, t):
    selected = random.sample(population, t)
    fitness_values = []
    for i in selected:
        fitness_values.append(fitness_function(i))
    best_chromosome = selected[fitness_values.index(max(fitness_values))]
    return best_chromosome
