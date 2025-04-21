def digits_to_np_float_array(digits):
    is_negative = digits[0] == '-'
    if is_negative:
        digits = digits[1:]

    as_str = '0.' + ''.join(map(str, digits))
    as_float = float(as_str)
    if is_negative:
        as_float *= -1
    return np.array([as_float])

def simple_cross_over(parent_1, parent_2, alfa):
    neg1 = parent_1[0] < 0
    neg2 = parent_2[0] < 0
    str1 = format(abs(parent_1[0]), '.20f')
    str2 = format(abs(parent_2[0]), '.20f')

    p1 = [int(d) for d in str1.split('.')[1]]
    p2 = [int(d) for d in str2.split('.')[1]]

    point = random.randint(1, min(len(p1), len(p2)-2))
    child_1 = p1[:point]
    child_2 = p2[:point]
    ch1 = p1[point:]
    ch2 = p2[point:]
    for i in ch1:
        x = i * alfa
        child_1.append(int(x))
    for j in ch2:
        x = (j * (1 - alfa))
        child_2.append(int(x))

    if neg1:
        child_1 = ['-'] + child_1
    if neg2:
        child_2 = ['-'] + child_2

    child_1 = digits_to_np_float_array(child_1)
    child_2 = digits_to_np_float_array(child_2)

    return child_1, child_2
