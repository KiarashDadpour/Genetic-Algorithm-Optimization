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
