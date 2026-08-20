import newton
import numpy as n
# chin!!!!
def first_derivative(f, x, epsilon=1e-5):
    """calculate the first derivative of the function f"""
    return (f(x+epsilon)-f(x))/epsilon

def second_derivative(f, x, epsilon=1e-5):
    """calculate the second derivative"""
    return (first_derivative(f, x+epsilon, epsilon)-first_derivative(f, x, epsilon))/epsilon

def optimize(start, fun, tol=1e-6, max_iter=100):
    """calculate the newton method"""
    x = start

    for i in range(max_iter):
        first = first_derivative(fun, x)
        second = second_derivative(fun, x)

        x_new = x - first / second

        if abs(x_new - x) < tol:
            return x_new

        x = x_new

    return x