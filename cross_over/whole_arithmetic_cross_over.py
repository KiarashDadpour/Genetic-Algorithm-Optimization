def whole_arithmetic_cross_over(parent_1, parent_2, alfa):
    neg1 = parent_1[0] < 0
    neg2 = parent_2[0] < 0
    str1 = format(abs(parent_1[0]), '.20f')
    str2 = format(abs(parent_2[0]), '.20f')

    child_1 = [int(d) for d in str1.split('.')[1]]
    child_2 = [int(d) for d in str2.split('.')[1]]


    for i in range(len(child_1)):
        child_1[i] = int(child_1[i] * alfa)

    for j in range(len(child_2)):
        child_2[j] = int(child_2[j] * (1 - alfa))

    if neg1:
        child_1 = ['-'] + child_1
    if neg2:
        child_2 = ['-'] + child_2

    child_1 = digits_to_np_float_array(child_1)
    child_2 = digits_to_np_float_array(child_2)
    return child_1, child_2
