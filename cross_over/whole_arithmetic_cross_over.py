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
