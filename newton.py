import newton
import numpy as n

def first_derivative(f, x, epsilon=1e-5):
    return (f(x+epsilon)-f(x))/epsilon

def second_derivative(f, x, epsilon=1e-5):
    return (first_derivative(f, x+epsilon, epsilon)-first_derivative(f, x, epsilon))/epsilon

def optimize(start, um.