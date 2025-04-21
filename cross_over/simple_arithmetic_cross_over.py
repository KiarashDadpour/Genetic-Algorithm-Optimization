def simple_arithmetic_cross_over(parent_1, parent_2, alfa):
    neg1 = parent_1[0] < 0
    neg2 = parent_2[0] < 0

    str1 = format(abs(parent_1[0]), '.20f')
    str2 = format(abs(parent_2[0]), '.20f')

    child_1 = [int(d) for d in str1.split('.')[1]]
    child_2 = [int(d) for d in str2.split('.')[1]]

    point = random.randint(1, min(len(child_1), len(child_2)) - 2)

    x = child_1[point] * alfa
    child_1[point] = int(x)

    y = child_2[point] * (1 - alfa)
    child_2[point] = int(y)

    if neg1:
        child_1 = ['-'] + child_1
    if neg2:
        child_2 = ['-'] + child_2

    child_1 = digits_to_np_float_array(child_1)
    child_2 = digits_to_np_float_array(child_2)

    return child_1, child_2
