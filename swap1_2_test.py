# -*- coding: utf-8 -*-
"""
Created on Fri Nov 24 15:45:35 2023

@author: GAO
"""

import random
import math
import numpy as np
import pandas as pd
from time import time
from scipy.spatial import distance
import matplotlib.pyplot as plt

EPSILON = 1e-9 # 设定一个小的值作为误差范围


def is_approx_equal(sub_array, flat_array):
    return len(sub_array) == len(flat_array) and np.allclose(sub_array, flat_array, atol=1e-3)


class ProjectorStack:
    """
    Stack of points that are shifted / projected to put first one at origin.
    """

    def __init__(self, vec):
        self.vs = np.array(vec)

    def push(self, v):
        if len(self.vs) == 0:
            self.vs = np.array([v])
        else:
            self.vs = np.append(self.vs, [v], axis=0)
        return self

    def pop(self):
        if len(self.vs) > 0:
            ret, self.vs = self.vs[-1], self.vs[:-1]
            return ret

    def __mul__(self, v):
        s = np.zeros(len(v))
        for vi in self.vs:
            s = s + vi * np.dot(vi, v)
        return s


class GaertnerBoundary:
    """
        GärtnerBoundary

    See the passage regarding M_B in Section 4 of Gärtner's paper.
    """

    def __init__(self, pts):
        self.projector = ProjectorStack([])
        self.centers, self.square_radii = np.array([]), np.array([])
        self.empty_center = np.array([np.NaN for _ in pts[0]])


def push_if_stable(bound, pt):
    if len(bound.centers) == 0:
        bound.square_radii = np.append(bound.square_radii, 0.0)
        bound.centers = np.array([pt])
        return True
    q0, center = bound.centers[0], bound.centers[-1]
    C, r2 = center - q0, bound.square_radii[-1]
    Qm, M = pt - q0, bound.projector
    Qm_bar = M * Qm
    residue, e = Qm - Qm_bar, sqdist(Qm, C) - r2
    z, tol = 2 * sqnorm(residue), np.finfo(float).eps * max(r2, 1.0)
    isstable = np.abs(z) > tol
    if isstable:
        center_new = center + (e / z) * residue
        r2new = r2 + (e * e) / (2 * z)
        bound.projector.push(residue / np.linalg.norm(residue))
        bound.centers = np.append(
            bound.centers, np.array([center_new]), axis=0)
        bound.square_radii = np.append(bound.square_radii, r2new)
    return isstable


def pop(bound):
    n = len(bound.centers)
    bound.centers = bound.centers[:-1]
    bound.square_radii = bound.square_radii[:-1]
    if n >= 2:
        bound.projector.pop()
    return bound


class NSphere:
    def __init__(self, c, sqr):
        self.center = np.array(c)
        self.sqradius = sqr


def isinside(pt, nsphere, atol=1e-6, rtol=0.0):
    r2, R2 = sqdist(pt, nsphere.center), nsphere.sqradius
    return r2 <= R2 or np.isclose(r2, R2, atol=atol**2, rtol=rtol**2)


def allinside(pts, nsphere, atol=1e-6, rtol=0.0):
    for p in pts:
        if not isinside(p, nsphere, atol, rtol):
            return False
    return True


def move_to_front(pts, i):
    pt = pts[i]
    for j in range(len(pts)):
        pts[j], pt = pt, np.array(pts[j])
        if j == i:
            break
    return pts


def dist(p1, p2):
    return np.linalg.norm(p1 - p2)


def sqdist(p1, p2):
    return sqnorm(p1 - p2)


def sqnorm(p):
    return np.sum(np.array([x * x for x in p]))


def ismaxlength(bound):
    len(bound.centers) == len(bound.empty_center) + 1


def makeNSphere(bound):
    if len(bound.centers) == 0:
        return NSphere(bound.empty_center, 0.0)
    return NSphere(bound.centers[-1], bound.square_radii[-1])


def _welzl(pts, pos, bdry):
    support_count, nsphere = 0, makeNSphere(bdry)
    if ismaxlength(bdry):
        return nsphere, 0
    for i in range(pos):
        if not isinside(pts[i], nsphere):
            isstable = push_if_stable(bdry, pts[i])
            if isstable:
                nsphere, s = _welzl(pts, i, bdry)
                pop(bdry)
                move_to_front(pts, i)
                support_count = s + 1
    return nsphere, support_count


def find_max_excess(nsphere, pts, k1):
    err_max, k_max = -np.Inf, k1 - 1
    for (k, pt) in enumerate(pts[k_max:]):
        err = sqdist(pt, nsphere.center) - nsphere.sqradius
        if err > err_max:
            err_max, k_max = err, k + k1
    return err_max, k_max - 1

# 最小圆的圆心在平面的任意位置


def welzl(points, maxiterations=2000):
    pts, eps = np.array(points, copy=True), np.finfo(float).eps
    bdry, t = GaertnerBoundary(pts), 1
    nsphere, s = _welzl(pts, t, bdry)
    for i in range(maxiterations):
        e, k = find_max_excess(nsphere, pts, t + 1)
        if e <= eps:
            break
        pt = pts[k]
        push_if_stable(bdry, pt)
        nsphere_new, s_new = _welzl(pts, s, bdry)
        pop(bdry)
        move_to_front(pts, k)
        nsphere = nsphere_new
        t, s = s + 1, s_new + 1
    return nsphere


def remove_elements_within_radius(data, center, R):
    # 计算每个点到圆心的距离
    distances = np.linalg.norm(data - center, axis=1)
    # 筛选出距离大于半径的点
    filtered_data = data[distances > R]
    return filtered_data


def initialize_centers(data, R):
    # 随机选择第一个中心
    center_index = np.random.randint(data.shape[0])
    #center_index = [next_center]
    centers = [data[center_index]]
    data = remove_elements_within_radius(data, data[center_index], R)
    while len(data) != 0:

        # 计算每个数据点到最近中心的距离 distances
        #distances = np.min(np.linalg.norm(data - centers[:, np.newaxis], axis=2), axis=0)
        distances_matrix = distance.cdist(data, centers)
        distances = np.min(distances_matrix, axis=1)
        # 选择下一个中心，如果距离最大的点的距离大于radius
        center_index = np.argmax(distances)
        centers.append(data[center_index])
        data = remove_elements_within_radius(data, data[center_index], R)
        # if distances[center_index] > R:
        # if len(data) != 0:
        # centers.append(data[center_index])
        # else:
        # break
    return centers


def init_upperbound(data, R, num_populations):

    # 第一次初始中心作为upperbound
    best_centers = initialize_centers(data, R)
    upperbound_k = len(best_centers)

    # 在重复初始值选择最佳的一个
    for i in range(num_populations-1):
        centers = initialize_centers(data, R)
        k = len(centers)

        if k < upperbound_k:
            best_centers = centers
            upperbound_k = k

    # Calculate distances between each data point and all centers
    #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
    distances_matrix = distance.cdist(data, best_centers)
    distances = np.min(distances_matrix, axis=1)
    # Find the index of the center to which each data point is assigned
    data_indices = np.argmin(distances_matrix, axis=1)

    return upperbound_k, data_indices, distances  # max(distances)


def circumcircle(p_1, p_2, p_3):
    """
    :return:  x0 and y0 is center of a circle, r is radius of a circle
    """
    x1, y1 = p_1
    x2, y2 = p_2
    x3, y3 = p_3
    x0 = 1/2*((x1**2+y1**2)*(y3-y2)+(x2**2+y2**2)*(y1-y3) +
              (x3**2+y3**2)*(y2-y1))/(x1*(y3-y2)+x2*(y1-y3)+x3*(y2-y1))
    y0 = 1/2*((x1**2+y1**2)*(x3-x2)+(x2**2+y2**2)*(x1-x3) +
              (x3**2+y3**2)*(x2-x1))/(y1*(x3-x2)+y2*(x1-x3)+y3*(x2-x1))
    center = np.array([x0, y0])
    radius = distance.euclidean(center, p_1)
    return center, radius


def get_minimum_enclosing_circle(points):
    # Step 1
    distances = distance.cdist(points, points)
    max_distance_idx = np.unravel_index(np.argmax(distances), distances.shape)
    p1 = points[max_distance_idx[0]]
    p2 = points[max_distance_idx[1]]
    radius = distance.euclidean(p1, p2) / 2
    center = (p1 + p2) / 2

    # Check if all points are covered
    if np.all(np.round(distance.cdist([center], points), 5) <= np.round(radius, 5)):
        return center

    # Step 2 and Step 3
    else:
        center_distances = distance.cdist([center], points)
        max_cendis_idx = np.unravel_index(
            np.argmax(center_distances), center_distances.shape)
        p3 = points[max_cendis_idx[1]]
        center, radius = circumcircle(p1, p2, p3)

        # Check if all points are covered
        #print(distance.cdist([center], points),radius)
        if np.all(np.round(distance.cdist([center], points), 5) <= np.round(radius, 5)):
            return center

        else:
            center_distances = distance.cdist([center], points)
            max_cendis_idx = np.unravel_index(
                np.argmax(center_distances), center_distances.shape)
            p4 = points[max_cendis_idx[1]]

            # print(p1,p2,p3,p4)
            # Step 4
            d1 = distance.euclidean(p1, p3)
            d2 = distance.euclidean(p1, p4)
            d3 = distance.euclidean(p2, p3)
            d4 = distance.euclidean(p2, p4)

            # Choose the appropriate point to omit
            if min(d1, d2, d3, d4) == d1 or min(d1, d2, d3, d4) == d2:
                center, radius = circumcircle(p2, p3, p4)
                return center
            else:
                center, radius = circumcircle(p1, p3, p4)
                return center


def update_centers(data, num_clusters, cluster_index):

    #cluster_index = np.argmin(np.linalg.norm(data[:, np.newaxis] - circle_center, axis=2), axis=1)
    cluster_centers = []
    for idx in range(num_clusters):
        clust_idx = np.where(cluster_index == idx)[0]
        if len(clust_idx) == 0:
            continue
        elif len(clust_idx) == 1:
            center = data[clust_idx][0]
        elif len(clust_idx) == 2:
            #center, radius = two_point_circle(data[clust_idx])
            center = (data[clust_idx][0]+data[clust_idx][1])/2
        else:
            one_cluster_data = data[clust_idx]
            # 一个最小圆的圆心
            #nsphere = welzl(one_cluster_data)
            #center = nsphere.center
            center = get_minimum_enclosing_circle(one_cluster_data)
        cluster_centers.append(center)

    return np.array(cluster_centers)

# 这个是移除一个中心的函数，在这里没有用到


def remove_center(data, centers, R, removal_strategy):
    if removal_strategy == 'random':
        # 随机删除一个中心
        # 计算每个数据点到最近中心的距离
        #distances = np.min(np.linalg.norm(data - centers[:, np.newaxis], axis=2), axis=0)
        distances = np.min(distance.cdist(data, centers), axis=1)

        # 选择下一个中心，如果距离最大的点的距离大于 R
        if max(distances) <= R:
            removed_center = np.random.choice(len(centers))

    elif removal_strategy == 'D':
        # 删除 D 所在的中心
        # distances that each data point to all centers
        #distances_matrix = np.linalg.norm(data[:, np.newaxis] - centers, axis=2)
        distances_matrix = distance.cdist(data, centers)
        distances = np.min(distances_matrix, axis=1)

        # 选择离最近中心的最远距离的数据点的索引 [0.3 0.7  0.36055513 0.72801099]
        bigdisc_data = np.argmax(distances)

        # 将每个数据点分配给最近中心的索引 [0 0 1 1]
        assigned_indices = np.argmin(distances, axis=1)

        removed_center = assigned_indices[bigdisc_data]  # 删除中心的index

    elif removal_strategy == 'S':
        # 删除 S 所在的中心
        #distances = np.max(np.linalg.norm(data - np.array(centers)[:, np.newaxis], axis=2), axis=0)
        # Calculate distances between each data point and all centers
        distances = distance.cdist(data, centers)
        # Find the index of the center to which each data point is assigned
        assigned_indices = np.argmin(distances, axis=1)

        # Find the maximum distance from each center to the data points assigned to it
        max_distances = np.array(
            [np.max(distances[assigned_indices == i, i]) for i in range(len(centers))])
        # Find the minimum of the maximum distances
        removed_center = np.argmin(max_distances)  # 删除中心的index

    else:
        raise ValueError("Invalid removal strategy")

    # 删除中心
    del centers[removed_center]

    return centers


def DR_dist(data, R, num_populations, removal_strategy):

    K, data_indices, distances = init_upperbound(data, R, num_populations)
    radii = distances
    itera = 0

    while True:
        centers = update_centers(data, K, data_indices)

        # distances that each data point to all centers
        #distances_matrix = np.linalg.norm(data[:, np.newaxis] - centers, axis=2)
        distances_matrix = distance.cdist(data, centers)
        distances = np.min(distances_matrix, axis=1)
        if max(distances) <= R:
            if removal_strategy == 'random':
                removed_center = np.random.choice(len(centers))

            elif removal_strategy == 'max_circle':
                # 选择离最近中心的最远距离的数据点的索引 [0.3 0.7  0.36055513 0.72801099]
                bigdisc_data = np.argmax(distances)  # 3
                # 将每个数据点分配给最近中心的索引 [0 0 1 1]
                assigned_indices = np.argmin(distances_matrix, axis=1)
                removed_center = assigned_indices[bigdisc_data]  # 删除中心的index

            elif removal_strategy == 'min_circle':
                # Find the index of the center to which each data point is assigned
                assigned_indices = np.argmin(distances_matrix, axis=1)

                # Find the maximum distance from each center to the data points assigned to it
                max_distances = np.array(
                    [np.max(distances_matrix[assigned_indices == i, i]) for i in range(len(centers))])
                # Find the minimum of the maximum distances
                removed_center = np.argmin(max_distances)  # 删除中心的index

            else:
                raise ValueError("Invalid removal strategy")

            # 删除中心 del centers[removed_center]
            best_centers = centers
            centers = np.delete(centers, removed_center, axis=0)
            # 最大距离必须大于给定的半径
            best_K = K
            K -= 1
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)

        else:
            print(distances, max(distances))
            # if max(distances) == max_distance:
            # np.allclose(radii, distances, rtol=1e-01, atol=1e-03): #(radii == distances).all():
            if np.array_equal(radii, distances):
                return best_K, best_centers
            else:
                #max_distance = max(distances)
                # diff_elements = np.setdiff1d(radii, distances) #检测两个数组中不同的元素
                # print(len(diff_elements))
                itera += 1
                if itera % 2 == 0:
                    radii = distances
                data_indices = np.argmin(distances_matrix, axis=1)

# 用需求点到最近中心的最远距离比较


def DR_mix(data, R, num_populations, removal_strategy):

    K, data_indices, distances = init_upperbound(data, R, num_populations)
    max_distance = max(distances)
    k_radii = []

    while True:
        centers = update_centers(data, K, data_indices)

        # distances that each data point to all centers
        #distances_matrix = np.linalg.norm(data[:, np.newaxis] - centers, axis=2)
        distances_matrix = distance.cdist(data, centers)
        distances = np.min(distances_matrix, axis=1)
        if max(distances) <= R:
            if removal_strategy == 'random':
                removed_center = np.random.choice(len(centers))

            elif removal_strategy == 'max_circle':
                # 选择离最近中心的最远距离的数据点的索引 [0.3 0.7  0.36055513 0.72801099]
                bigdisc_data = np.argmax(distances)  # 3
                # 将每个数据点分配给最近中心的索引 [0 0 1 1]
                assigned_indices = np.argmin(distances_matrix, axis=1)
                removed_center = assigned_indices[bigdisc_data]  # 删除中心的index

            elif removal_strategy == 'min_circle':
                # Find the index of the center to which each data point is assigned
                assigned_indices = np.argmin(distances_matrix, axis=1)

                # Find the maximum distance from each center to the data points assigned to it
                max_distances = np.array(
                    [np.max(distances_matrix[assigned_indices == i, i]) for i in range(len(centers))])
                # Find the minimum of the maximum distances
                removed_center = np.argmin(max_distances)  # 删除中心的index

            else:
                raise ValueError("Invalid removal strategy")

            # 删除中心 del centers[removed_center]
            best_centers = centers
            centers = np.delete(centers, removed_center, axis=0)
            # 最大距离必须大于给定的半径
            best_K = K
            K -= 1
            mark = 0
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)

        else:
            #print(distances, max(distances))
            if mark == 0:
                if max(distances) == max_distance:
                    k_radii.append(distances)
                    data_indices = np.argmin(distances_matrix, axis=1)
                    mark = 1

                else:
                    max_distance = max(distances)
                    data_indices = np.argmin(distances_matrix, axis=1)

            elif mark == 1:
                # if any(np.array_equal(distances, arr) for arr in k_radii):
                if any(is_approx_equal(arr, distances) for arr in k_radii):
                    return best_K, best_centers
                else:
                    k_radii.append(distances)
                    data_indices = np.argmin(distances_matrix, axis=1)


def DR(data, R, num_populations, removal_strategy):

    K, data_indices, distances = init_upperbound(data, R, num_populations)
    #max_distance = max(distances)
    k_radii = []
    while True:
        centers = update_centers(data, K, data_indices)

        # distances that each data point to all centers
        #distances_matrix = np.linalg.norm(data[:, np.newaxis] - centers, axis=2)
        distances_matrix = distance.cdist(data, centers)
        distances = np.min(distances_matrix, axis=1)
        if max(distances) <= R:
            if removal_strategy == 'random':
                removed_center = np.random.choice(len(centers))

            elif removal_strategy == 'max_circle':
                # 选择离最近中心的最远距离的数据点的索引 [0.3 0.7  0.36055513 0.72801099]
                bigdisc_data = np.argmax(distances)  # 3
                # 将每个数据点分配给最近中心的索引 [0 0 1 1]
                assigned_indices = np.argmin(distances_matrix, axis=1)
                removed_center = assigned_indices[bigdisc_data]  # 删除中心的index

            elif removal_strategy == 'min_circle':
                # Find the index of the center to which each data point is assigned
                assigned_indices = np.argmin(distances_matrix, axis=1)

                # Find the maximum distance from each center to the data points assigned to it
                max_distances = np.array(
                    [np.max(distances_matrix[assigned_indices == i, i]) for i in range(len(centers))])
                # Find the minimum of the maximum distances
                removed_center = np.argmin(max_distances)  # 删除中心的index

            else:
                raise ValueError("Invalid removal strategy")

            # 删除中心 del centers[removed_center]
            best_centers = centers
            centers = np.delete(centers, removed_center, axis=0)
            # 最大距离必须大于给定的半径
            best_K = K
            K -= 1
            k_radii = []
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)

        else:
            #print(distances, max(distances))
            if any(np.array_equal(distances, arr) for arr in k_radii):
                # if any(is_approx_equal(arr, distances) for arr in k_radii):
                return best_K, best_centers
            else:
                k_radii.append(distances)
                data_indices = np.argmin(distances_matrix, axis=1)


def init_upperbound_1(data, R, num_populations):

    # 第一次初始中心作为upperbound
    best_centers = initialize_centers(data, R)
    upperbound_k = len(best_centers)

    # 在重复初始值选择最佳的一个
    for i in range(num_populations-1):
        centers = initialize_centers(data, R)
        k = len(centers)

        if k < upperbound_k:
            best_centers = centers
            upperbound_k = k

    # Calculate distances between each data point and all centers
    #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
    distances_matrix = distance.cdist(data, best_centers)
    #distances = np.min(distances_matrix, axis=1)
    # Find the index of the center to which each data point is assigned
    data_indices = np.argmin(distances_matrix, axis=1)

    return upperbound_k, data_indices  # distances#max(distances)

            
def get_minimum_enclosing_circle_1(points):
    # Step 1
    distances = distance.cdist(points, points)
    max_distance_idx = np.unravel_index(np.argmax(distances), distances.shape)
    p1 = points[max_distance_idx[0]]
    p2 = points[max_distance_idx[1]]
    radius = distance.euclidean(p1, p2) / 2
    center = (p1 + p2) / 2
    # Check if all points are covered
    #if np.all(np.round(distance.cdist([center], points),2) <= np.round(radius,2)):
    distances_1 = np.linalg.norm(points - center, axis=1)
    if max(distances_1) <= radius * (1 + EPSILON):
        return center, radius

    # Step 2 and Step 3
    else:
        center_distances = distance.cdist([center], points)
        max_cendis_idx = np.unravel_index(np.argmax(center_distances), center_distances.shape)
        p3 = points[max_cendis_idx[1]]
        center, radius = circumcircle(p1, p2, p3)

        # Check if all points are covered
        #print(distance.cdist([center], points),radius)
        #if np.all(np.round(distance.cdist([center], points),2) <= np.round(radius,2)):
        distances_2 = np.linalg.norm(points - center, axis=1)
        if max(distances_2) <= radius * (1 + EPSILON):
            return center, radius
        
        else:
            center_distances = distance.cdist([center], points)
            max_cendis_idx = np.unravel_index(np.argmax(center_distances), center_distances.shape)
            p4 = points[max_cendis_idx[1]]
            # Step 4
            d1 = distance.euclidean(p1, p3)
            d2 = distance.euclidean(p1, p4)
            d3 = distance.euclidean(p2, p3)
            d4 = distance.euclidean(p2, p4)
            
            # Choose the appropriate point to omit
            if min(d1, d2, d3, d4) == d1 or min(d1, d2, d3, d4) == d2:
                center, radius = circumcircle(p2, p3, p4)
                return center, radius
            else:
                center, radius = circumcircle(p1, p3, p4)
                return center, radius
            


_MULTIPLICATIVE_EPSILON = 1 + 1e-14
# Data conventions: A point is a pair of floats (x, y). A circle is a triple of floats (center x, center y, radius).

# Returns the smallest circle that encloses all the given points. Runs in expected O(n) time, randomized.
# Input: A sequence of pairs of floats or ints, e.g. [(0,5), (3.1,-2.7)].
# Output: A triple of floats representing a circle.
# Note: If 0 points are given, None is returned. If 1 point is given, a circle of radius 0 is returned.
# 
# Initially: No boundary points known
def make_circle(points):
	# Convert to float and randomize order
	shuffled = [(float(x), float(y)) for (x, y) in points]
	random.shuffle(shuffled)
	
	# Progressively add points to circle or recompute circle
	c = None
	for (i, p) in enumerate(shuffled):
		if c is None or not is_in_circle(c, p):
			c = _make_circle_one_point(shuffled[ : i + 1], p)
	return c

# One boundary point known
def _make_circle_one_point(points, p):
	c = (p[0], p[1], 0.0)
	for (i, q) in enumerate(points):
		if not is_in_circle(c, q):
			if c[2] == 0.0:
				c = make_diameter(p, q)
			else:
				c = _make_circle_two_points(points[ : i + 1], p, q)
	return c
# Two boundary points known
def _make_circle_two_points(points, p, q):
	circ = make_diameter(p, q)
	left  = None
	right = None
	px, py = p
	qx, qy = q
	
	# For each point not in the two-point circle
	for r in points:
		if is_in_circle(circ, r):
			continue
		
		# Form a circumcircle and classify it on left or right side
		cross = _cross_product(px, py, qx, qy, r[0], r[1])
		c = make_circumcircle(p, q, r)
		if c is None:
			continue
		elif cross > 0.0 and (left is None or _cross_product(px, py, qx, qy, c[0], c[1]) > _cross_product(px, py, qx, qy, left[0], left[1])):
			left = c
		elif cross < 0.0 and (right is None or _cross_product(px, py, qx, qy, c[0], c[1]) < _cross_product(px, py, qx, qy, right[0], right[1])):
			right = c
	
	# Select which circle to return
	if left is None and right is None:
		return circ
	elif left is None:
		return right
	elif right is None:
		return left
	else:
		return left if (left[2] <= right[2]) else right

def make_diameter(a, b):
	cx = (a[0] + b[0]) / 2
	cy = (a[1] + b[1]) / 2
	r0 = math.hypot(cx - a[0], cy - a[1])
	r1 = math.hypot(cx - b[0], cy - b[1])
	return (cx, cy, max(r0, r1))


def make_circumcircle(a, b, c):
	# Mathematical algorithm from Wikipedia: Circumscribed circle
	ox = (min(a[0], b[0], c[0]) + max(a[0], b[0], c[0])) / 2
	oy = (min(a[1], b[1], c[1]) + max(a[1], b[1], c[1])) / 2
	ax = a[0] - ox;  ay = a[1] - oy
	bx = b[0] - ox;  by = b[1] - oy
	cx = c[0] - ox;  cy = c[1] - oy
	d = (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by)) * 2.0
	if d == 0.0:
		return None
	x = ox + ((ax*ax + ay*ay) * (by - cy) + (bx*bx + by*by) * (cy - ay) + (cx*cx + cy*cy) * (ay - by)) / d
	y = oy + ((ax*ax + ay*ay) * (cx - bx) + (bx*bx + by*by) * (ax - cx) + (cx*cx + cy*cy) * (bx - ax)) / d
	ra = math.hypot(x - a[0], y - a[1])
	rb = math.hypot(x - b[0], y - b[1])
	rc = math.hypot(x - c[0], y - c[1])
	return (x, y, max(ra, rb, rc))


def is_in_circle(c, p):
	return c is not None and math.hypot(p[0] - c[0], p[1] - c[1]) <= c[2] * _MULTIPLICATIVE_EPSILON

# Returns twice the signed area of the triangle defined by (x0, y0), (x1, y1), (x2, y2).
def _cross_product(x0, y0, x1, y1, x2, y2):
	return (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)

def update_centers_1(data, num_clusters, cluster_index):

    #cluster_index = np.argmin(np.linalg.norm(data[:, np.newaxis] - circle_center, axis=2), axis=1)
    cluster_centers = []
    radii = []
    for idx in range(num_clusters):
        clust_idx = np.where(cluster_index == idx)[0]
        if len(clust_idx) == 0:
            continue
        elif len(clust_idx) == 1:
            center = data[clust_idx][0]
            radius = 0
        elif len(clust_idx) == 2:
            center = (data[clust_idx][0] + data[clust_idx][1])/2
            radius = distance.euclidean(center, data[clust_idx][0])
        else:
            one_cluster_data = data[clust_idx]
            # 一个最小圆的圆心
            #nsphere = welzl(one_cluster_data)
            #center = nsphere.center
            center, radius = get_minimum_enclosing_circle_1(one_cluster_data)
            #(x, y, radius) = make_circle(one_cluster_data)
            #center = np.array([x, y])
        cluster_centers.append(center)
        radii.append(radius)
    return np.array(cluster_centers), np.array(radii)

# 用簇形成的最大圆的半径


def DR_dist_1(data, R, num_populations):
    mark = 1
    K, data_indices = init_upperbound_1(data, R, num_populations)
    """
    if K < 10:
        removal_strategy = 'max_circle'
    elif K>=10 and K<15:
        removal_strategy = 'random'
    else:
        removal_strategy = 'min_circle'
    """
    max_distance = float('inf')
    k_radii = []
    while True:
        centers, radii = update_centers_1(data, K, data_indices)
        # distances that each data point to all centers
        #distances_matrix = distance.cdist(data, centers)
        #distances = np.min(distances_matrix, axis=1)
        if max(radii) <= R:
            if K > 13:
                removed_center = np.argmin(radii)

            elif K > 7 and K < 14:
                removed_center = np.random.choice(len(centers))  # 删除中心的index

            elif K < 8:
                removed_center = np.argmax(radii)  # 删除中心的index

            else:
                raise ValueError("Invalid removal strategy")

            # 删除中心 del centers[removed_center]
            best_centers = centers
            centers = np.delete(centers, removed_center, axis=0)
            # 最大距离必须大于给定的半径
            best_K = K
            K -= 1
            mark = 0
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)

        else:
            #print(radii, max(radii))
            if mark == 0:
                if max(radii) == max_distance:
                    k_radii.append(radii)
                    distances_matrix = distance.cdist(data, centers)
                    data_indices = np.argmin(distances_matrix, axis=1)
                    mark = 1

                else:
                    max_distance = max(radii)
                    distances_matrix = distance.cdist(data, centers)
                    data_indices = np.argmin(distances_matrix, axis=1)

            elif mark == 1:
                # if any(np.array_equal(radii, arr) for arr in k_radii):
                print(any(is_approx_equal(arr, radii) for arr in k_radii))
                if any(is_approx_equal(arr, radii) for arr in k_radii):
                    return best_K, best_centers
                else:
                    k_radii.append(radii)
                    distances_matrix = distance.cdist(data, centers)
                    data_indices = np.argmin(distances_matrix, axis=1)


def calculate_column_difference(arr):
    # 将二维数组转换为NumPy数组
    #arr = np.array(matrix)
    # 计算每一列的最大值和最小值
    max_values = np.amax(arr, axis=0)
    min_values = np.amin(arr, axis=0)
    # 计算差值
    differences = max_values - min_values
    return differences


def remove_multi_centers(centers, remove_number, radii):
    # 随机选择第一个中心
    #center_index = np.random.randint(centers.shape[0])
    center_index = np.argmin(radii)
    remove_index = [center_index]
    remove_centers = [centers[center_index]]
    for i in range(remove_number-1):
        # 计算每个数据点到最近中心的距离 distances
        #distances = np.min(np.linalg.norm(data - centers[:, np.newaxis], axis=2), axis=0)
        distances_matrix = distance.cdist(centers, remove_centers)
        distances = np.min(distances_matrix, axis=1)
        # 选择下一个中心，如果距离最大的点的距离大于radius
        center_index = np.argmax(distances)
        remove_index.append(center_index)
        remove_centers.append(centers[center_index])
        
        # if distances[center_index] > R:
        # if len(data) != 0:
        # centers.append(data[center_index])
        # else:
        # break
    return center_index

# 半径越大，基因被变异的概率越大
def perturbation(data, centers, radii, column_diffs):
    # 计算每一列最大值和最小值的差值

    # 1.最大圆的索引
    max_idx = np.argmax(radii)

    #dimensions = data.shape[1]
    pertur_number = random.randint(0, 1)
    pertur_amount = np.random.uniform(-0.1, 0.1)
    pertur_amount *= column_diffs[pertur_number]

    centers[max_idx][pertur_number] += pertur_amount

    distances_matrix = distance.cdist(data, centers)
    data_indices = np.argmin(distances_matrix, axis=1)

    return data_indices

#以下为DR+drop+swap1
def DR_1_swap1(data, R, num_populations, column_diffs):

    K, data_indices = init_upperbound_1(data, R, num_populations)
    #reduce_num = int(K / 4)
    reduce_num = int(K ** 0.5)
    Iteration = 0

    #k_radii = []
    while True:
        centers, radii = update_centers_1(data, K, data_indices)
        # distances that each data point to all centers
        #distances_matrix = distance.cdist(data, centers)
        #distances = np.min(distances_matrix, axis=1)
        if max(radii) <= R:
            #removed_center = np.argmin(radii)
            
            removed_center = np.argsort(radii)[:reduce_num]
            #removed_center = np.random.choice(np.arange(K), size=reduce_num)
            # elif K>5 and K<9:
            # removed_center = np.random.choice(len(centers))#删除中心的index
            """
            # else:
            #raise ValueError("Invalid removal strategy")
            if reduce_num == 1:
                removed_center = np.argmin(radii)
            else:
                removed_center = remove_multi_centers(centers, reduce_num, radii)
            """
            # 删除中心 del centers[removed_center]
            best_centers = centers
            #best_radii = radii

            centers = np.delete(centers, removed_center, axis=0)
            # 最大距离必须大于给定的半径
            best_K = K
            Iteration = 0
            K -= reduce_num
            #if reduce_num != 1:
                #reduce_num = int(reduce_num / 2)
                
            reduce_num = int(reduce_num ** 0.5)
            #reduce_num = int(reduce_num / 2)
            #k_radii = []
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)

        else:
            #print(radii, max(radii))
            #print(1, best_K, K)
            Iteration += 1
            #if any(np.array_equal(radii, arr) for arr in k_radii):
            if Iteration == 1000: #or any(np.array_equal(radii, arr) for arr in k_radii):
                    # if any(is_approx_equal(arr, radii) for arr in k_radii):
                return best_K, best_centers, K, centers, reduce_num
            else:
                #k_radii.append(radii)
                #distances_matrix = distance.cdist(data, centers)
                data_indices = perturbation(data, centers, radii, column_diffs)

#for 1
def DR_noinit_swap1(data, K, data_indices, reduce_num, column_diffs):
    #k_radii = []
    Iteration = 0
    while True:
        centers, radii = update_centers_1(data, K, data_indices)
        #distances that each data point to all centers
        #distances_matrix = distance.cdist(data, centers)
        #distances = np.min(distances_matrix, axis=1)
        if max(radii) <= R:
            #removed_center = np.argmin(radii)
            removed_center = np.argsort(radii)[:reduce_num]   
            #elif K>5 and K<9:
                #removed_center = np.random.choice(len(centers))#删除中心的index 
            #else:
                #raise ValueError("Invalid removal strategy")
                
            # 删除中心 del centers[removed_center]
            best_centers = np.copy(centers)
            #best_radii = radii
            centers = np.delete(centers, removed_center, axis=0)
            #最大距离必须大于给定的半径
            best_K = K
            Iteration = 0
            K -= reduce_num
            
            reduce_num = int(reduce_num ** 0.5)
            #reduce_num = int(reduce_num / 2)
            #k_radii = []
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)
            
        else:
            #print(radii, max(radii))
            Iteration += 1
            if Iteration == 1000: #or any(np.array_equal(radii, arrx) for arrx in k_radii) or min(radii) > R:
            #if any(is_approx_equal(arr, radii) for arr in k_radii):
                return best_K, best_centers, K, centers, reduce_num
            else:
                #k_radii.append(radii)
                #distances_matrix = distance.cdist(data, centers)
                data_indices = perturbation(data, centers, radii, column_diffs)
#for 2    
def DR_noinit_2(data, K, data_indices, reduce_num, column_diffs):
    #k_radii = []
    Iteration = 0
    while True:
        centers, radii = update_centers_1(data, K, data_indices)
        # distances that each data point to all centers
        #distances_matrix = distance.cdist(data, centers)
        #distances = np.min(distances_matrix, axis=1)
        # print(radii)
        if max(radii) <= R:
            #removed_center = np.argmin(radii)
            removed_center = np.argsort(radii)[:reduce_num]
            """
            if reduce_num == 1:
                removed_center = np.argmin(radii)
            else:
                removed_center = remove_multi_centers(centers, reduce_num, radii)
            """
            # 删除中心 del centers[removed_center]
            best_centers = np.copy(centers)
            #best_radii = radii

            centers = np.delete(centers, removed_center, axis=0)
            # 最大距离必须大于给定的半径
            Iteration = 0
            best_K = K
            K -= reduce_num

            #if reduce_num != 1:
                #reduce_num = int(reduce_num / 2)
                
            reduce_num = int(reduce_num ** 0.5)

            #k_radii = []
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)

        else:
            #print(2, best_K, K)
            Iteration += 1
            #if any(np.array_equal(radii, arr) for arr in k_radii):
            if Iteration == 1000: #or any(np.array_equal(radii, arr) for arr in k_radii):
                # if any(is_approx_equal(arr, radii) for arr in k_radii):
                return best_K, best_centers, K, centers, reduce_num
            else:
                #k_radii.append(radii)
                #distances_matrix = distance.cdist(data, centers)
                data_indices = perturbation(data, centers, radii, column_diffs)


def add_centers_swap1(data, R, centers):

    for center in centers:
        data = remove_elements_within_radius(data, center, R)
    while len(data) != 0:

        # 计算每个数据点到最近中心的距离 distances
        #distances = np.min(np.linalg.norm(data - centers[:, np.newaxis], axis=2), axis=0)
        distances_matrix = distance.cdist(data, centers)
        distances = np.min(distances_matrix, axis=1)
        # 选择下一个中心，如果距离最大的点的距离大于radius
        center_index = np.argmax(distances)

        centers = np.vstack((centers, data[center_index]))
        # centers.append(data[center_index])
        data = remove_elements_within_radius(data, data[center_index], R)
        # if distances[center_index] > R:
        # if len(data) != 0:
        # centers.append(data[center_index])
        # else:
        # break
    return centers


def DR_pertur_swap1(data, R, num_populations, column_diffs):

    ori_K, ori_centers, new_K, new_centers, reduce_num = DR_1_swap1(
        data, R, num_populations, column_diffs)

    while True:
        if ori_K - new_K == 1: #max(ori_radii) <= R and ori_K - new_K == 1:
            return ori_K, ori_centers

        else:
            
            # 1
            #removed_center = np.argsort(ori_radii)[:reduce_num]
            #centers = np.delete(ori_centers, removed_center, axis=0)
            #K = ori_K - reduce_num
            #distances_matrix = distance.cdist(data, centers)
            #data_indices = np.argmin(distances_matrix, axis=1)
            distances_matrix = distance.cdist(data, ori_centers)
            data_indices = np.argmin(distances_matrix, axis=1)
            ori_K, ori_centers, new_K, new_centers, reduce_num = DR_noinit_swap1(data, ori_K, data_indices, reduce_num, column_diffs)
            """
            # 2
            #if reduce_num != 1:
                #reduce_num = int(reduce_num / 2)
            #print(reduce_num)    
            #reduce_num = int(reduce_num ** 0.5)
            
            centers = add_centers(data, R, new_centers)
            K = len(centers)
            distances_matrix = distance.cdist(data, centers)
            data_indices = np.argmin(distances_matrix, axis=1)
            ori_K, ori_centers, new_K, new_centers, reduce_num = DR_noinit_2(
                data, K, data_indices, reduce_num, column_diffs)

"""


def set_euclidean_distance(X, Y):
    return np.sqrt(np.sum(np.power(X - Y, 2), axis=1))
                    
def perturbation_center(data, centers, radii, data_index):
    
    # 计算每个数据点到中心点的距离
    #distances = np.linalg.norm(data[:, np.newaxis, :] - centers, axis=2)
    # 找到每个数据点所属的簇索引（即距离最近的中心点索引）
    #cluster_indices = np.argmin(distances, axis=1)
    
    which_circle_idx = np.argmax(radii)
    clust_idx = np.where(data_index == which_circle_idx)[0]
    
    clus_data = data[clust_idx]
    maxcircle_distances = set_euclidean_distance(clus_data, centers[which_circle_idx])
    #maxcircle_distances_distances = max(maxcircle_distances) - maxcircle_distances
    Pc = maxcircle_distances / np.sum(maxcircle_distances)
    new_idx = np.random.choice(range(len(maxcircle_distances)), p=Pc.ravel())
    #new_idx = np.argmax(inverse_distances)
    
    chosen_idx = clust_idx[new_idx]
    #将最大圆的圆心替换为选定需求点
    centers[which_circle_idx] = data[chosen_idx]
    
    centers = np.array([x for x in centers if len(x) > 0])
    
    distances_matrix = distance.cdist(data, centers)
    data_indices = np.argmin(distances_matrix, axis=1)
    
    return data_indices

def update_centers_swap2(data, num_clusters, cluster_index):
    
    #cluster_index = np.argmin(np.linalg.norm(data[:, np.newaxis] - circle_center, axis=2), axis=1)
    cluster_centers = []
    radii = []
    for idx in range(num_clusters):
        clust_idx = np.where(cluster_index == idx)[0]
        if len(clust_idx) == 0:
            continue
        elif len(clust_idx) == 1:
            center = data[clust_idx][0]
            radius = 0
        elif len(clust_idx) == 2:
            center = (data[clust_idx][0] + data[clust_idx][1])/2
            radius = distance.euclidean(center, data[clust_idx][0])
        else:
            one_cluster_data = data[clust_idx]
            #一个最小圆的圆心
            #nsphere = welzl(one_cluster_data)
            #center = nsphere.center
            """
            if len(one_cluster_data) > 500:
                one_cluster_data = melkman_algorithm(one_cluster_data)
                center, radius = get_minimum_enclosing_circle_1(one_cluster_data)
            else:
                """
            center, radius = get_minimum_enclosing_circle_1(one_cluster_data)
            
        cluster_centers.append(center)
        radii.append(radius)
    return cluster_centers, radii, cluster_index, num_clusters

#以下为DR+drop+swap2
def DR_1_swap2(data, R, num_populations):

    K, data_indices = init_upperbound_1(data, R, num_populations)
    reduce_num = int(K ** 0.5)
    Iteration = 0
    #k_radii = []
    while True:
        centers, radii, data_index, K = update_centers_swap2(data, K, data_indices)
        #distances that each data point to all centers
        #distances_matrix = distance.cdist(data, centers)
        #distances = np.min(distances_matrix, axis=1)
        #print(radii)
        if max(radii) <= R:

            #removed_center = np.argmin(radii)
            removed_center = np.argsort(radii)[:reduce_num]
            #else:
                #raise ValueError("Invalid removal strategy")
            # 删除中心 del centers[removed_center]
            best_centers = np.copy(centers)
            best_radii = radii

            centers = np.delete(centers, removed_center, axis=0)

            #最大距离必须大于给定的半径
            best_K = K
            Iteration = 0
            K -= reduce_num
            
            reduce_num = int(reduce_num ** 0.5)
            #k_radii = []
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)
            
        else:
            Iteration += 1
            if Iteration == 1000: #or any(np.array_equal(radii, arrx) for arrx in k_radii) or min(radii) > R:
            #if any(is_approx_equal(arr, radii) for arr in k_radii):
                return best_K, best_centers, best_radii, K, centers, reduce_num
            else:
                #k_radii.append(radii)
                #distances_matrix = distance.cdist(data, centers)
                data_indices = perturbation_center(data, centers, radii, data_index)
#for 1
def DR_noinit_swap2(data, K, data_indices, ori_centers, ori_radii, reduce_num):
    
    #k_radii = []
    Iteration = 0
    best_K = len(ori_centers)
    best_centers = np.copy(ori_centers)
    best_radii = ori_radii
    while True:
        centers, radii, data_index, K = update_centers_swap2(data, K, data_indices)
        #distances that each data point to all centers
        #distances_matrix = distance.cdist(data, centers)
        #distances = np.min(distances_matrix, axis=1)
        #print(radii)
        if max(radii) <= R:
            #removed_center = np.argmin(radii)
            removed_center = np.argsort(radii)[:reduce_num]   
            #elif K>5 and K<9:
                #removed_center = np.random.choice(len(centers))#删除中心的index
                
            #else:
                #raise ValueError("Invalid removal strategy")
            # 删除中心 del centers[removed_center]
            best_centers = np.copy(centers)
            best_radii = radii
            centers = np.delete(centers, removed_center, axis=0)
            #最大距离必须大于给定的半径
            best_K = K
            Iteration = 0
            K -= reduce_num
            
            reduce_num = int(reduce_num ** 0.5)
            #k_radii = []
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)
            
        else:
            #print(radii, max(radii))
            Iteration += 1
            if Iteration == 1000: #or any(np.array_equal(radii, arrx) for arrx in k_radii) or min(radii) > R:
            #if any(is_approx_equal(arr, radii) for arr in k_radii):
                if len(best_centers) - len(centers) == reduce_num:
                    reduce_num = int(reduce_num ** 0.5)
                return best_K, best_centers, best_radii, K, centers, reduce_num
            else:
                #k_radii.append(radii)
                #distances_matrix = distance.cdist(data, centers)
                data_indices = perturbation_center(data, centers, radii, data_index)
#for 2             
def DR_noinit_2_swap2(data, K, data_indices, reduce_num):
    #k_radii = []
    Iteration = 0
    while True:
        centers, radii, data_index, K = update_centers_swap2(data, K, data_indices)
        #distances that each data point to all centers
        #distances_matrix = distance.cdist(data, centers)
        #distances = np.min(distances_matrix, axis=1)
        #print(radii)
        if max(radii) <= R:
            #removed_center = np.argmin(radii)
            removed_center = np.argsort(radii)[:reduce_num]   
            #elif K>5 and K<9:
                #removed_center = np.random.choice(len(centers))#删除中心的index    
            #else:
                #raise ValueError("Invalid removal strategy")
            # 删除中心 del centers[removed_center]
            best_centers = np.copy(centers)
            best_radii = radii
            centers = np.delete(centers, removed_center, axis=0)
            #最大距离必须大于给定的半径
            best_K = K
            Iteration = 0
            K -= reduce_num
            
            reduce_num = int(reduce_num ** 0.5)
            #k_radii = []
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)
            
        else:
            #print(radii, max(radii))
            Iteration += 1
            if Iteration == 1000: #or any(np.array_equal(radii, arrx) for arrx in k_radii) or min(radii) > R:
            #if any(is_approx_equal(arr, radii) for arr in k_radii):
                return best_K, best_centers, best_radii, K, centers, reduce_num
            else:
                #k_radii.append(radii)
                #distances_matrix = distance.cdist(data, centers)
                data_indices = perturbation_center(data, centers, radii, data_index)

def add_centers(data, R, centers):
    
    for center in centers:
        data = remove_elements_within_radius(data, center, R)
    while len(data) != 0:
       
        # 计算每个数据点到最近中心的距离 distances
        #distances = np.min(np.linalg.norm(data - centers[:, np.newaxis], axis=2), axis=0)
        distances_matrix = distance.cdist(data, centers)
        distances = np.min(distances_matrix, axis=1)
        # 选择下一个中心，如果距离最大的点的距离大于radius
        center_index = np.argmax(distances)
        centers = np.vstack((centers, data[center_index]))
        #centers.append(data[center_index])
        data = remove_elements_within_radius(data, data[center_index], R)
        #if distances[center_index] > R:
        #if len(data) != 0:
            #centers.append(data[center_index])
        #else:
            #break   
    return centers
                    
def DR_pertur_swap2(data, R, num_populations):
    
    ori_K, ori_centers, ori_radii, new_K, new_centers, reduce_num = DR_1_swap2(data, R, num_populations)
    
    while True:
        if ori_K - new_K == 1:
            return ori_K, ori_centers
        
        else:
            #1
            
            removed_center = np.argsort(ori_radii)[:reduce_num]
            centers = np.delete(ori_centers, removed_center, axis=0)
            K = ori_K - reduce_num
            distances_matrix = distance.cdist(data, centers)
            data_indices = np.argmin(distances_matrix, axis=1)
            ori_K, ori_centers, ori_radii, new_K, new_centers, reduce_num = DR_noinit_swap2(data, K, data_indices, ori_centers, ori_radii, reduce_num)

#以下是DR+drop
def DR_1_drop(data, R, num_populations, column_diffs):

    K, data_indices = init_upperbound_1(data, R, num_populations)
    #reduce_num = int(K / 4)
    reduce_num = int(K ** 0.5)
    Iteration = 0

    #k_radii = []
    while True:
        centers, radii = update_centers_1(data, K, data_indices)
        # distances that each data point to all centers
        #distances_matrix = distance.cdist(data, centers)
        #distances = np.min(distances_matrix, axis=1)
        if max(radii) <= R:
            #removed_center = np.argmin(radii)
            
            removed_center = np.argsort(radii)[:reduce_num]
            #removed_center = np.random.choice(np.arange(K), size=reduce_num)
            # elif K>5 and K<9:
            # removed_center = np.random.choice(len(centers))#删除中心的index
            """
            # else:
            #raise ValueError("Invalid removal strategy")
            if reduce_num == 1:
                removed_center = np.argmin(radii)
            else:
                removed_center = remove_multi_centers(centers, reduce_num, radii)
            """
            # 删除中心 del centers[removed_center]
            best_centers = centers
            #best_radii = radii

            centers = np.delete(centers, removed_center, axis=0)
            # 最大距离必须大于给定的半径
            best_K = K
            Iteration = 0
            K -= reduce_num
            #if reduce_num != 1:
                #reduce_num = int(reduce_num / 2)
                
            reduce_num = int(reduce_num ** 0.5)
            #reduce_num = int(reduce_num / 2)
            #k_radii = []
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)

        else:
            #print(radii, max(radii))
            #print(1, best_K, K)
            Iteration += 1
            #if any(np.array_equal(radii, arr) for arr in k_radii):
            if Iteration == 1000: #or any(np.array_equal(radii, arr) for arr in k_radii):
                    # if any(is_approx_equal(arr, radii) for arr in k_radii):
                return best_K, best_centers, K, centers, reduce_num
            else:
                distances_matrix = distance.cdist(data, centers)
                data_indices = np.argmin(distances_matrix, axis=1)
                #data_indices = perturbation(data, centers, radii, column_diffs)

#for 1
def DR_noinit_drop(data, K, data_indices, reduce_num, column_diffs):
    #k_radii = []
    Iteration = 0
    while True:
        centers, radii = update_centers_1(data, K, data_indices)
        #distances that each data point to all centers
        #distances_matrix = distance.cdist(data, centers)
        #distances = np.min(distances_matrix, axis=1)
        if max(radii) <= R:
            #removed_center = np.argmin(radii)
            removed_center = np.argsort(radii)[:reduce_num]   
            #elif K>5 and K<9:
                #removed_center = np.random.choice(len(centers))#删除中心的index 
            #else:
                #raise ValueError("Invalid removal strategy")
                
            # 删除中心 del centers[removed_center]
            best_centers = np.copy(centers)
            #best_radii = radii
            centers = np.delete(centers, removed_center, axis=0)
            #最大距离必须大于给定的半径
            best_K = K
            Iteration = 0
            K -= reduce_num
            
            reduce_num = int(reduce_num ** 0.5)
            #reduce_num = int(reduce_num / 2)
            #k_radii = []
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)
            
        else:
            #print(radii, max(radii))
            Iteration += 1
            if Iteration == 1000: #or any(np.array_equal(radii, arrx) for arrx in k_radii) or min(radii) > R:
            #if any(is_approx_equal(arr, radii) for arr in k_radii):
                return best_K, best_centers, K, centers, reduce_num
            else:
                distances_matrix = distance.cdist(data, centers)
                data_indices = np.argmin(distances_matrix, axis=1)
                #data_indices = perturbation(data, centers, radii, column_diffs)
                
def DR_drop(data, R, num_populations, column_diffs):

    ori_K, ori_centers, new_K, new_centers, reduce_num = DR_1_drop(
        data, R, num_populations, column_diffs)

    while True:
        if ori_K - new_K == 1: #max(ori_radii) <= R and ori_K - new_K == 1:
            return ori_K, ori_centers

        else:
            
            # 1
            #removed_center = np.argsort(ori_radii)[:reduce_num]
            #centers = np.delete(ori_centers, removed_center, axis=0)
            #K = ori_K - reduce_num
            #distances_matrix = distance.cdist(data, centers)
            #data_indices = np.argmin(distances_matrix, axis=1)
            distances_matrix = distance.cdist(data, ori_centers)
            data_indices = np.argmin(distances_matrix, axis=1)
            ori_K, ori_centers, new_K, new_centers, reduce_num = DR_noinit_drop(data, ori_K, data_indices, reduce_num, column_diffs)

#original DR
def original_DR(data, R, num_populations):

    K, data_indices = init_upperbound_1(data, R, num_populations)
    Iteration = 0

    #k_radii = []
    while True:
        centers, radii = update_centers_1(data, K, data_indices)
        #distances that each data point to all centers
        #distances_matrix = distance.cdist(data, centers)
        #distances = np.min(distances_matrix, axis=1)
        #print(radii)
        if max(radii) <= R:
            removed_center = np.argmin(radii)
            #removed_center = np.random.choice(len(centers))    
            #elif K>5 and K<9:
                #removed_center = np.random.choice(len(centers))#删除中心的index
                
            #else:
                #raise ValueError("Invalid removal strategy")
            # 删除中心 del centers[removed_center]
            best_centers = centers
            centers = np.delete(centers, removed_center, axis=0)
            #最大距离必须大于给定的半径
            Iteration = 0
            best_K = K
            K -= 1
            #k_radii = []
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)
            
        else:
            #print(radii, max(radii))
            Iteration += 1
            if  Iteration == 1000: #or any(np.array_equal(radii, arr) for arr in k_radii):
            #if any(is_approx_equal(arr, radii) for arr in k_radii):
                return best_K, best_centers
            else:
                #k_radii.append(radii)
                distances_matrix = distance.cdist(data, centers)
                data_indices = np.argmin(distances_matrix, axis=1)


if __name__ == "__main__":

    R = 15
    num_populations = 1
    #removal_strategy = 'min_circle'

    #file_path = r"3038.txt"  # 1291,1889,2319, 3038   3795
    #data_raw = np.loadtxt(file_path, delimiter=" ")
    
    np.random.seed(10)
    data_raw = np.random.rand(1000, 2) * 100
    column_diffs = calculate_column_difference(data_raw)
    

    k_x = []
    time_x = []
    k_maxcircle_1 = []
    time_maxcircle_1 = []
    k_mincircle_1 = []
    time_mincircle_1 = []
    
    k_X = []
    time_X = []
    k_maxcircle_01 = []
    time_maxcircle_01 = []
    k_mincircle_01 = []
    time_mincircle_01 = []
    
    k_y= []
    time_y = []
    k_maxcircle_2 = []
    time_maxcircle_2 = []
    k_mincircle_2 = []
    time_mincircle_2 = []
    
    k_z= []
    time_z = []
    k_maxcircle_3 = []
    time_maxcircle_3 = []
    k_mincircle_3 = []
    time_mincircle_3 = []

    for i in range(1000):
        #data_raw = np.random.rand(1000, 2) * 100
        """
        start = time()
        min_number_disk_random, locations_random = DR(data_raw, R, num_populations, 'random')
        end = time()
        t = end - start
        time_random.append(t)
        k_random.append(min_number_disk_random)

        start = time()
        min_number_disk_max, locations_max = DR(data_raw, R, num_populations, 'max_circle')
        end = time()
        t = end - start
        time_maxcircle.append(t)
        k_maxcircle.append(min_number_disk_max)

        start = time()
        min_number_disk_min, locations_min = DR(data_raw, R, num_populations, 'min_circle')
        end = time()
        t = end - start
        time_mincircle.append(t)
        k_mincircle.append(min_number_disk_min)
        """

        start1 = time()
        min_number_disk_1, locations_1 = DR_pertur_swap1(
            data_raw, R, num_populations, column_diffs)
        end1 = time()
        t1 = end1 - start1
        time_x.append(t1)
        k_x.append(min_number_disk_1)
        
        start01 = time()
        min_number_disk_01, locations_01 = DR_pertur_swap2(
            data_raw, R, num_populations)
        end01 = time()
        t01 = end01 - start01
        time_X.append(t01)
        k_X.append(min_number_disk_01)
        
        start2 = time()
        min_number_disk_2, locations_2 = DR_drop(
            data_raw, R, num_populations, column_diffs)
        end2 = time()
        t2 = end2 - start2
        time_y.append(t2)
        k_y.append(min_number_disk_2)
        
        start3 = time()
        min_number_disk_3, locations_3 = original_DR(
            data_raw, R, num_populations)
        end3 = time()
        t3 = end3 - start3
        time_z.append(t3)
        k_z.append(min_number_disk_3)
        
        
        """ 
        ax = plt.subplot(111)
        # plt.legend()

        distances_matrix = distance.cdist(data_raw, locations)
        data_indices = np.argmin(distances_matrix, axis=1)
        # print(np.unique(data_indices))
        for i in range(min_number_disk):
            indices = np.where(data_indices == i)[0]
            found_data = data_raw[indices]
            plt.scatter(found_data[:, 0], found_data[:, 1], s=2)
            cir1 = plt.Circle(
                (locations[i, 0], locations[i, 1]), R, color="black", fill=False)
            ax.add_patch(cir1)

        #plt.xlim(-300, 4300)
        #plt.ylim(-400, 3400)
        #plt.xlim(-800, 20800)
        #plt.ylim(2000, 16000)
        #plt.xlim(2500, 9500)
        #plt.ylim(1500, 7500)
        plt.xlim(-750, 3450)
        plt.ylim(-500, 4500)
        # plt.xticks([0,1000,2000,3000,4000])

        # plt.yticks([0,1000,2000,3000])
        # plt.xticks(rotation=70)
        # ax.set_aspect(abs(3321500-3303000)/abs(9009500-8994500))
        plt.ticklabel_format(style='sci', axis='both',
                             scilimits=(0, 0), useMathText=True)
        ax.set_aspect(0.84*abs(7000)/abs(6000))
        plt.show()
        
        #if min_number_disk == 20:
            #break
      
    count_random = pd.value_counts(k_random)
    aver_time_random = sum(time_random)/len(time_random)
    print('count_random={}'.format(count_random))
    print('aver_time_random={}'.format(aver_time_random))
    #print('k_random={},count_random={}'.format(k_random, count_random))
    #print('time_random={},aver_time_random={}'.format(time_random, aver_time_random))
    
    count_maxcircle = pd.value_counts(k_maxcircle)
    aver_time_maxcircle = sum(time_maxcircle)/len(time_maxcircle)
    print('count_maxcircle={}'.format(count_maxcircle))
    print('aver_time_maxcircle={}'.format(aver_time_maxcircle))
    #print('k_maxcircle={},count_maxcircle={}'.format(k_maxcircle, count_maxcircle))
    #print('time_maxcircle={},aver_time_maxcircle={}'.format(time_maxcircle, aver_time_maxcircle))
    
    count_mincircle = pd.value_counts(k_mincircle)
    aver_time_mincircle = sum(time_mincircle)/len(time_mincircle)
    print('count_mincircle={}'.format(count_mincircle))
    print('aver_time_mincircle={}'.format(aver_time_mincircle))
    #print('k_mincircle={},count_mincircle={}'.format(k_mincircle, count_mincircle))
    #print('time_mincircle={},aver_time_mincircle={}'.format(time_mincircle, aver_time_mincircle))
    """

    #print(k_z)
    count_z = pd.value_counts(k_z)
    aver_time_z= sum(time_z)/len(time_z)
    print('count_original={}'.format(count_z))
    print('aver_time_original={}'.format(aver_time_z))
    
    #print(k_y)
    count_y = pd.value_counts(k_y)
    aver_time_y = sum(time_y)/len(time_y)
    print('count_drop={}'.format(count_y))
    print('aver_drop={}'.format(aver_time_y))
    
    #print(k_x)
    count_x = pd.value_counts(k_x)
    aver_time_x = sum(time_x)/len(time_x)
    print('count_drop_swap1={}'.format(count_x))
    print('aver_time_drop_swap1={}'.format(aver_time_x))
    #print('k_random_1={},count_random_1={}'.format(k_random_1, count_random))
    #print('time_random_1={},aver_time_random_1={}'.format(time_random_1, aver_time_random))
    
    #print(k_X)
    count_X = pd.value_counts(k_X)
    aver_time_X = sum(time_X)/len(time_X)
    print('count_drop_swap2={}'.format(count_X))
    print('aver_time_drop_swap2={}'.format(aver_time_X))
    
    