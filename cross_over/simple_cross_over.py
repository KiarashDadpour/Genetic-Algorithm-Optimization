def digits_to_np_float_array(digits):
    """
    Converts a list of digits (e.g., [1, 2, 4]) into a NumPy array with a single float [0.124].
    """
    as_str = '0.' + ''.join(map(str, digits))
    as_float = float(as_str)
    return np.array([as_float])

def simple_cross_over(parent_1, parent_2, alfa):

    p1 = [int(d) for d in str(parent_1[0])[2:]]
    p2 = [int(d) for d in str(parent_2[0])[2:]]

    point = random.randint(1, len(p1))
    print(point)
    child_1 = p1[:point]
    child_2 = p2[:point]
    ch1 = p1[point:]
    ch2 = p2[point:]
    for i in range(len(ch1)):
        x = (ch1[i] * alfa)
        child_1.append(int(x))
    for j in range(len(ch2)):
        x = (ch2[j] * (1 - alfa))
        child_2.append(int(x))

    child_1 = digits_to_np_float_array(child_1)
    child_2 = digits_to_np_float_array(child_2)
    return child_1, child_2
