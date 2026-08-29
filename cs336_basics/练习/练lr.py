import math

def L_R_S(t, a_max, a_min, T_w, T_c):
    if t < T_w:
        a_t = t / T_w * a_max
    if t >= T_w and t <= T_c:
        a_t = a_min + 0.5 * (1 + math.cos((t - T_w) / (T_c - T_w) * math.pi)) * (a_max - a_min)
    if t > T_c:
        a_t = a_min

    return a_t
    
