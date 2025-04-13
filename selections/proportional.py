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
