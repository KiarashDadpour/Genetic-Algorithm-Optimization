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
