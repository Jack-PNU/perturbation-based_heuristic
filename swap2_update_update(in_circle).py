# -*- coding: utf-8 -*-
"""
Created on Fri Nov 24 15:45:35 2023

@author: GAO
"""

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
    C, r2  = center - q0, bound.square_radii[-1]
    Qm, M = pt - q0, bound.projector
    Qm_bar = M * Qm
    residue, e = Qm - Qm_bar, sqdist(Qm, C) - r2
    z, tol = 2 * sqnorm(residue), np.finfo(float).eps * max(r2, 1.0)
    isstable = np.abs(z) > tol
    if isstable:
        center_new  = center + (e / z) * residue
        r2new = r2 + (e * e) / (2 * z)
        bound.projector.push(residue / np.linalg.norm(residue))
        bound.centers = np.append(bound.centers, np.array([center_new]), axis=0)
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
    return r2 <= R2 or np.isclose(r2, R2, atol=atol**2,rtol=rtol**2)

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
        if  err > err_max:
            err_max, k_max = err, k + k1
    return err_max, k_max - 1

#最小圆的圆心在平面的任意位置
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
        #if distances[center_index] > R:
        #if len(data) != 0:
            #centers.append(data[center_index])
        #else:
            #break
    return centers

def init_upperbound(data, R, num_populations):
    
    # 第一次初始中心作为upperbound
    best_centers = initialize_centers(data, R)
    upperbound_k = len(best_centers)

    #在重复初始值选择最佳的一个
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
    
    return upperbound_k, data_indices, distances#max(distances)
    
def circumcircle(p_1, p_2, p_3):
    """
    :return:  x0 and y0 is center of a circle, r is radius of a circle
    """
    x1, y1 = p_1
    x2, y2 = p_2
    x3, y3 = p_3
    x0 = 1/2*((x1**2+y1**2)*(y3-y2)+(x2**2+y2**2)*(y1-y3)+(x3**2+y3**2)*(y2-y1))/(x1*(y3-y2)+x2*(y1-y3)+x3*(y2-y1))
    y0 = 1/2*((x1**2+y1**2)*(x3-x2)+(x2**2+y2**2)*(x1-x3)+(x3**2+y3**2)*(x2-x1))/(y1*(x3-x2)+y2*(x1-x3)+y3*(x2-x1))
    center = np.array([x0,y0])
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
    if np.all(np.round(distance.cdist([center], points),5) <= np.round(radius,5)):
        return center

    # Step 2 and Step 3
    else:
        center_distances = distance.cdist([center], points)
        max_cendis_idx = np.unravel_index(np.argmax(center_distances), center_distances.shape)
        p3 = points[max_cendis_idx[1]]
        center, radius = circumcircle(p1, p2, p3)

        # Check if all points are covered
        #print(distance.cdist([center], points),radius)
        if np.all(np.round(distance.cdist([center], points),5) <= np.round(radius,5)):
            return center
        
        else:
            center_distances = distance.cdist([center], points)
            max_cendis_idx = np.unravel_index(np.argmax(center_distances), center_distances.shape)
            p4 = points[max_cendis_idx[1]]
            
            #print(p1,p2,p3,p4)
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
            #一个最小圆的圆心
            #nsphere = welzl(one_cluster_data)
            #center = nsphere.center
            center = get_minimum_enclosing_circle(one_cluster_data)
        cluster_centers.append(center)
        
    return np.array(cluster_centers)

#这个是移除一个中心的函数，在这里没有用到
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
        #distances that each data point to all centers
        #distances_matrix = np.linalg.norm(data[:, np.newaxis] - centers, axis=2)
        distances_matrix = distance.cdist(data, centers)
        distances = np.min(distances_matrix, axis=1)

        # 选择离最近中心的最远距离的数据点的索引 [0.3 0.7  0.36055513 0.72801099]
        bigdisc_data = np.argmax(distances)
        
        # 将每个数据点分配给最近中心的索引 [0 0 1 1]
        assigned_indices = np.argmin(distances, axis=1)
        
        removed_center = assigned_indices[bigdisc_data]  #删除中心的index
        
    elif removal_strategy == 'S':
        # 删除 S 所在的中心
        #distances = np.max(np.linalg.norm(data - np.array(centers)[:, np.newaxis], axis=2), axis=0)
        # Calculate distances between each data point and all centers
        distances = distance.cdist(data, centers)
        # Find the index of the center to which each data point is assigned
        assigned_indices = np.argmin(distances, axis=1)
        
        # Find the maximum distance from each center to the data points assigned to it
        max_distances = np.array([np.max(distances[assigned_indices == i, i]) for i in range(len(centers))])
        # Find the minimum of the maximum distances
        removed_center = np.argmin(max_distances)  #删除中心的index
        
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

        #distances that each data point to all centers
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
                removed_center = assigned_indices[bigdisc_data]  #删除中心的index
            
            elif removal_strategy == 'min_circle':
                # Find the index of the center to which each data point is assigned
                assigned_indices = np.argmin(distances_matrix, axis=1)
                
                # Find the maximum distance from each center to the data points assigned to it
                max_distances = np.array([np.max(distances_matrix[assigned_indices == i, i]) for i in range(len(centers))])
                # Find the minimum of the maximum distances
                removed_center = np.argmin(max_distances)  #删除中心的index
                
            else:
                raise ValueError("Invalid removal strategy")
            
            # 删除中心 del centers[removed_center]
            best_centers = centers
            centers = np.delete(centers, removed_center, axis=0)
            #最大距离必须大于给定的半径
            best_K = K
            K -= 1
            #distances_matrix = np.linalg.norm(data[:, np.newaxis] - best_centers, axis=2)
            distances_matrix = distance.cdist(data, centers)
            # Find the index of the center to which each data point is assigned
            data_indices = np.argmin(distances_matrix, axis=1)
            
        else:
            print(distances, max(distances))
            #if max(distances) == max_distance:
            if np.array_equal(radii, distances): #np.allclose(radii, distances, rtol=1e-01, atol=1e-03): #(radii == distances).all(): 
                return best_K, best_centers
            else:
                #max_distance = max(distances)
                #diff_elements = np.setdiff1d(radii, distances) #检测两个数组中不同的元素
                #print(len(diff_elements))
                itera += 1
                if itera % 2 == 0:
                    radii = distances
                data_indices = np.argmin(distances_matrix, axis=1)
                
#用需求点到最近中心的最远距离比较        
def DR_mix(data, R, num_populations, removal_strategy):
    
    K, data_indices, distances = init_upperbound(data, R, num_populations)
    max_distance = max(distances)
    k_radii = []
    
    while True:
        centers = update_centers(data, K, data_indices)
        
        #distances that each data point to all centers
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
                removed_center = assigned_indices[bigdisc_data]  #删除中心的index
            
            elif removal_strategy == 'min_circle':
                # Find the index of the center to which each data point is assigned
                assigned_indices = np.argmin(distances_matrix, axis=1)
                
                # Find the maximum distance from each center to the data points assigned to it
                max_distances = np.array([np.max(distances_matrix[assigned_indices == i, i]) for i in range(len(centers))])
                # Find the minimum of the maximum distances
                removed_center = np.argmin(max_distances)  #删除中心的index
                
            else:
                raise ValueError("Invalid removal strategy")
            
            # 删除中心 del centers[removed_center]
            best_centers = centers
            centers = np.delete(centers, removed_center, axis=0)
            #最大距离必须大于给定的半径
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
                #if any(np.array_equal(distances, arr) for arr in k_radii):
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
        
        #distances that each data point to all centers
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
                removed_center = assigned_indices[bigdisc_data]  #删除中心的index
            
            elif removal_strategy == 'min_circle':
                # Find the index of the center to which each data point is assigned
                assigned_indices = np.argmin(distances_matrix, axis=1)
                
                # Find the maximum distance from each center to the data points assigned to it
                max_distances = np.array([np.max(distances_matrix[assigned_indices == i, i]) for i in range(len(centers))])
                # Find the minimum of the maximum distances
                removed_center = np.argmin(max_distances)  #删除中心的index
                
            else:
                raise ValueError("Invalid removal strategy")
            
            # 删除中心 del centers[removed_center]
            best_centers = centers
            centers = np.delete(centers, removed_center, axis=0)
            #最大距离必须大于给定的半径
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
            #if any(is_approx_equal(arr, distances) for arr in k_radii):
                return best_K, best_centers
            else:
                k_radii.append(distances)
                data_indices = np.argmin(distances_matrix, axis=1)
                
                    
def init_upperbound_1(data, R, num_populations):
    
    # 第一次初始中心作为upperbound
    best_centers = initialize_centers(data, R)
    upperbound_k = len(best_centers)

    #在重复初始值选择最佳的一个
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
    
    return upperbound_k, data_indices#distances#max(distances)
                                       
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

def is_right_turn(p1, p2, p3):
    # Check if the three points make a right turn
    return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0]) < 0
def melkman_algorithm(points):
    # Sort the points based on x-coordinate
    #sorted_points = sorted(points)
    sorted_points = points[np.lexsort(points[:,::-1].T)]
    # Initialize the output lists for upper and lower hulls
    upper_hull = []
    lower_hull = []

    # Build the upper hull
    for point in sorted_points:
        while len(upper_hull) >= 2 and is_right_turn(upper_hull[-2], upper_hull[-1], point):
            upper_hull.pop()
        upper_hull.append(point)

    # Build the lower hull
    for point in reversed(sorted_points):
        while len(lower_hull) >= 2 and is_right_turn(lower_hull[-2], lower_hull[-1], point):
            lower_hull.pop()
        lower_hull.append(point)

    # Combine the upper and lower hulls
    hull = upper_hull + lower_hull[1:-1]

    return np.array(hull)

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

#用簇形成的最大圆的半径       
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
        #distances that each data point to all centers
        #distances_matrix = distance.cdist(data, centers)
        #distances = np.min(distances_matrix, axis=1)
        if max(radii) <= R:
            if K>13:
                removed_center = np.argmin(radii)
                
            elif K>7 and K<14:
                removed_center = np.random.choice(len(centers))#删除中心的index
            
            elif K<8:
                removed_center = np.argmax(radii)  #删除中心的index
                
            else:
                raise ValueError("Invalid removal strategy")
            
            # 删除中心 del centers[removed_center]
            best_centers = centers
            centers = np.delete(centers, removed_center, axis=0)
            #最大距离必须大于给定的半径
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
                #if any(np.array_equal(radii, arr) for arr in k_radii):
                print(any(is_approx_equal(arr, radii) for arr in k_radii))
                if any(is_approx_equal(arr, radii) for arr in k_radii):
                    return best_K, best_centers
                else:
                    k_radii.append(radii)
                    distances_matrix = distance.cdist(data, centers)
                    data_indices = np.argmin(distances_matrix, axis=1)
                    
def set_euclidean_distance(X, Y):
    return np.sqrt(np.sum(np.power(X - Y, 2), axis=1))
                    
def perturbation_center(data, centers, radii, data_index):
    
    # 计算每个数据点到中心点的距离
    #distances = np.linalg.norm(data[:, np.newaxis, :] - centers, axis=2)
    # 找到每个数据点所属的簇索引（即距离最近的中心点索引）
    #cluster_indices = np.argmin(distances, axis=1)
    
    which_circle_idx = np.argmin(radii)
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

def DR_1(data, R, num_populations):

    K, data_indices = init_upperbound_1(data, R, num_populations)
    reduce_num = int(K ** 0.5)
    Iteration = 0
    #k_radii = []
    while True:
        centers, radii, data_index, K = update_centers_1(data, K, data_indices)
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
def DR_noinit(data, K, data_indices, ori_centers, ori_radii, reduce_num):
    
    #k_radii = []
    Iteration = 0
    best_K = len(ori_centers)
    best_centers = np.copy(ori_centers)
    best_radii = ori_radii
    while True:
        centers, radii, data_index, K = update_centers_1(data, K, data_indices)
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
def DR_noinit_2(data, K, data_indices, reduce_num):
    #k_radii = []
    Iteration = 0
    while True:
        centers, radii, data_index, K = update_centers_1(data, K, data_indices)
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
                    
def DR_pertur(data, R, num_populations):
    
    ori_K, ori_centers, ori_radii, new_K, new_centers, reduce_num = DR_1(data, R, num_populations)
    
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
            ori_K, ori_centers, ori_radii, new_K, new_centers, reduce_num = DR_noinit(data, K, data_indices, ori_centers, ori_radii, reduce_num)
            """
            #2
            centers = add_centers(data, R, new_centers)
            K = len(centers)
            distances_matrix = distance.cdist(data, centers)
            data_indices = np.argmin(distances_matrix, axis=1)
            ori_K, ori_centers, ori_radii, new_K, new_centers, reduce_num = DR_noinit_2(data, K, data_indices, reduce_num)
            """
                
if __name__ == "__main__":
    
    R = 10
    num_populations = 1
    #removal_strategy = 'min_circle'
    
    #file_path = r"2319.txt"  #1291,1889,2319, 3038 3795
    #data_raw = np.loadtxt(file_path, delimiter = " ")
    np.random.seed(10)
    data_raw = np.random.rand(1000, 2) * 100
    #column_diffs = calculate_column_difference(data_raw)
    
    k_random = []
    time_random = []
    k_maxcircle = []
    time_maxcircle = []
    k_mincircle = []
    time_mincircle = []
    
    k_x= []
    time_x = []
    k_maxcircle_1 = []
    time_maxcircle_1 = []
    k_mincircle_1 = []
    time_mincircle_1 = []
    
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
        
        
        start = time()
        min_number_disk, locations = DR_pertur(data_raw, R, num_populations)
        end = time()
        t = end - start
        time_x.append(t)
        k_x.append(min_number_disk)
        """
        ax = plt.subplot(111)
        #plt.legend()

        distances_matrix = distance.cdist(data_raw, locations)
        data_indices = np.argmin(distances_matrix, axis=1)
        #print(np.unique(data_indices))
        for i in range(min_number_disk):
            indices = np.where(data_indices == i)[0]
            found_data = data_raw[indices]
            plt.scatter(found_data[:,0],found_data[:,1], s=2)
            cir1 = plt.Circle((locations[i,0], locations[i,1]), R, color="black",fill=False)
            ax.add_patch(cir1)
            
        #plt.xlim(-300, 4300)
        #plt.ylim(-400, 3400)
        #plt.xlim(-800, 20800)
        #plt.ylim(2000, 16000)
        #plt.xlim(2500, 9500)
        #plt.ylim(1500, 7500)
        plt.xlim(-750, 3450)
        plt.ylim(-500, 4500)
        #plt.xticks([0,1000,2000,3000,4000]) 
    
        #plt.yticks([0,1000,2000,3000])
        #plt.xticks(rotation=70)
        #ax.set_aspect(abs(3321500-3303000)/abs(9009500-8994500))
        plt.ticklabel_format(style='sci', axis='both', scilimits=(0,0), useMathText=True)
        ax.set_aspect(0.84*abs(7000)/abs(6000))
        plt.show()
        """
    """   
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
    
    print(k_x)
    count_x = pd.value_counts(k_x)
    aver_time_x = sum(time_x)/len(time_x)
    print('count_random_1={}'.format(count_x))
    print('aver_time_random_1={}'.format(aver_time_x))
    #print('k_random_1={},count_random_1={}'.format(k_random_1, count_random))
    #print('time_random_1={},aver_time_random_1={}'.format(time_random_1, aver_time_random))
