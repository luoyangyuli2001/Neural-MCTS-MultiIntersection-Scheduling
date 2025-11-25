import numpy as np
from scipy.optimize import minimize,least_squares,differential_evolution
import time

def equations(vars, v0, v3, D, T):
    t1, t2, t3, a1, a2, a3, v1, v2 = vars

    eq1 =v0*t1+0.5*a1*t1**2+ v1*t2+0.5*a2*t2**2 + v2*t3+0.5*a3*t3**2 - D
    eq2 = v0+a1*t1+a2*t2+a3*t3-v3
    eq3 = t1 + t2 + t3 - T

    return np.array([eq1, eq2,eq3])

def cost_function(vars, v0, v3, D, T, alpha):
    t1, t2, t3, a1, a2, a3, v1, v2 = vars

    eq1 = v0*t1 + 0.5*a1*t1**2 + v1*t2 + 0.5*a2*t2**2 + v2*t3 + 0.5*a3*t3**2 - D
    eq2 = v0 + a1*t1 + a2*t2 + a3*t3 - v3
    eq3 = t1 + t2 + t3 - T

    cost = np.sum(np.array([eq1, eq2, eq3])**2)
    lasso_penalty = alpha * np.sum(np.abs(vars))

    return cost + lasso_penalty

def solve_equations_minimize(v0, v3, D, T, alpha=0.1):
    solutions = []
    vars_guess = [T/3, T/3, T/3, 0, 0, 0, 0.01, 0.01]  # Initial guess for the variables
    bounds = [(0, T), (0, T), (0, T), (-7.5, 5), (-7.5, 5), (-7.5, 5), (0.01, 10), (0.01, 10)]  # Correct format for bounds
    start = float(time.time())  
    methods = [ 'L-BFGS-B', 'TNC', 'SLSQP']
    solution = minimize(cost_function, vars_guess, args=(v0, v3, D, T, alpha), bounds=bounds,tol=1e-9,method = methods[2])
    print('minimize',float(time.time())-start)     
    if solution.success:
        t1, t2, t3, a1, a2, a3, v1, v2  = solution.x
        print("solution found with minimize.")
        solutions.append([t1, t2, t3, a1, a2, a3, v1, v2 ])

        eq1 =(v0*t1+0.5*a1*t1**2+ v1*t2+0.5*a2*t2**2 + v2*t3+0.5*a3*t3**2 - D)<5e-3
        eq2 = (v0+a1*t1+a2*t2+a3*t3-v3)<5e-3
        eq3 = (t1 + t2 + t3 - T)<5e-3
        print(f'condition check:{eq1,eq2,eq3}')
    else:
        raise Exception('No solution found')
    return t1, t2, t3, a1, a2, a3, v1, v2 
    

    
def solve_equations_LS(v0, v3, D, T):
    solutions = []
    vars_guess = [T/4, T/3, T/4,0,0,0, 0.01, 0.01]  # Initial guess for the variables
    bounds = ([0, 0,0,-7.5,-7.5,-7.5,0.01,0.01],(T,T,T,5,5,5,10,10))
    start = float(time.time())
    vars_solution = least_squares(equations, vars_guess, bounds=bounds,args=(v0, v3, D, T))
    print('least_squares',float(time.time())-start)     
    
    if vars_solution.success:
        t1, t2, t3, a1, a2, a3, v1, v2  = vars_solution.x
        print("solution found with least_squares.")
        solutions.append([t1, t2, t3, a1, a2, a3, v1, v2 ])

        eq1 =(v0*t1+0.5*a1*t1**2+ v1*t2+0.5*a2*t2**2 + v2*t3+0.5*a3*t3**2 - D)<5e-3
        eq2 = (v0+a1*t1+a2*t2+a3*t3-v3)<5e-3
        eq3 = (t1 + t2 + t3 - T)<5e-3
        print(f'condition check:{eq1,eq2,eq3}')

    else:
        raise Exception('No solution found')
    
    return t1, t2, t3, a1, a2, a3, v1, v2 

if __name__ == '__main__':
    v0 = 5
    v3 = 5
    D = 5
    T = 5

    t1, t2, t3, a1, a2, a3, v1, v2  = solve_equations_minimize(v0, v3, D, T)
    print(f"Minimize: t1: {t1}, t2: {t2}, t3: {t3},a1: {a1}, a2: {a2}, a3: {a3}, v0: {v0}, v1: {v1},v2: {v2}, v3: {v3}")

    t1, t2, t3, a1, a2, a3, v1, v2  = solve_equations_LS(v0, v3, D, T)
    print(f"LS: t1: {t1}, t2: {t2}, t3: {t3},a1: {a1}, a2: {a2}, a3: {a3}, v0: {v0}, v1: {v1},v2: {v2}, v3: {v3}")