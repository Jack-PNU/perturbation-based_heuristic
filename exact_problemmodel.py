# -*- coding: utf-8 -*-
"""
Created on Mon Dec 26 07:39:20 2024

@author: 82106
"""

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import matplotlib.pyplot as plt

# Input data
n = 15  # Number of demand points
r = 1   # Radius of the disks
#np.random.seed(42)
x_coords = np.random.uniform(0, 10, n)  # x-coordinates of demand points
y_coords = np.random.uniform(0, 10, n)  # y-coordinates of demand points
"""
# Define problem data
n = 10  # Number of demand points
r = 2.0  # Radius of each disk
x_coords = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # x-coordinates of demand points
y_coords = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # y-coordinates of demand points
"""
# Model
model = gp.Model("Disk_Cover")

# Decision variables
Z = model.addVars(n, n, vtype=GRB.BINARY, name="Z")  # Coverage variable
y = model.addVars(n, vtype=GRB.BINARY, name="y")     # Disk activation variable
u = model.addVars(n, vtype=GRB.CONTINUOUS, lb=0, ub=10, name="u") # Disk center x-coordinate
v = model.addVars(n, vtype=GRB.CONTINUOUS, lb=0, ub=10, name="v") # Disk center y-coordinate
#u = model.addVars(n, vtype=GRB.CONTINUOUS, name="u") # Disk center x-coordinate
#v = model.addVars(n, vtype=GRB.CONTINUOUS, name="v") # Disk center y-coordinate

# Objective: Minimize the number of disks
model.setObjective(gp.quicksum(y[j] for j in range(n)), GRB.MINIMIZE)

# Constraints
# Each demand point must be covered by at least one disk
for i in range(n):
    model.addConstr(gp.quicksum(Z[i, j] for j in range(n)) >= 1, name=f"Cover_{i}")

# If a disk is not activated, it cannot cover any points
for i in range(n):
    for j in range(n):
        model.addConstr(Z[i, j] <= y[j], name=f"Activation_{i}_{j}")

# Coverage constraint: Only points within radius r can be covered
for i in range(n):
    for j in range(n):
        model.addConstr((x_coords[i] - u[j])**2 + (y_coords[i] - v[j])**2 <= r**2 + (1 - Z[i, j]) * 1e3, name=f"Distance_{i}_{j}")

# Solve the model
model.optimize()

# Extract the solution
if model.status == GRB.OPTIMAL:
    print(f"Optimal number of disks: {int(round(model.objVal))}")

    # Extract active disks and their centers
    active_disks = []
    centers = []
    for j in range(n):
        if y[j].X > 0.5:  # Disk is active
            active_disks.append(j)
            centers.append((u[j].X, v[j].X))

    print("Active disk centers:")
    for center in centers:
        print(f"{center}")

    # Plot the results
    plt.figure(figsize=(10, 10))
    plt.scatter(x_coords, y_coords, color='blue', label='Demand Points')

    for center in centers:
        circle = plt.Circle(center, r, color='black', fill=False, linestyle='-')
        plt.gca().add_patch(circle)

    plt.scatter(*zip(*centers), color='red', label='Disk Centers')
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.title("Disk Cover Solution")
    #plt.grid()
    plt.axis('equal')
    plt.show()
else:
    print("No optimal solution found.")
