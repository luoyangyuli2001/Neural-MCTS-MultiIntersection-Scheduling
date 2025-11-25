import random
from src.config import INVALID
import json
import numpy as np
from platoon import Platoon

HIGH_LVL_MAX_ROUTE = 8
# vehicle_index:lane_id
MAX_PLATOON_NUM = 6
# b_list = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
b_list = [i for i in range(8)]

c_dict = {'A': '#f70707', 'B': '#07f71b', 'C': '#0f0f0f', 'D': '#d8b9eb',
          'E': '#f7f70a', 'F': '#10c9ba', 'G': '#0b0be3', 'H': '#f7a40a'}

# two lanes collide on one points
one_collision = [['E2','E8'],['E2','E15'],['E2','E8'],['E2','E20'],['E2','E21'],
                 ['E3','E9'],['E3','E14'],['E3','E21'],
                 ['E8', 'E14'],
                 ['E9', 'E14'],['E9', 'E15'],['E9', 'E20'],
                 ['E14', 'E20'],
                 ['E15', 'E20'],['E15', 'E21']]
# three lanes collide on one points
one_collision_= [['E3','E9','E14'],['E3','E8','E21'],['E9','E15','E20'],['E2','E15','E21']]
# three lanes collide on two points
two_collision = [['E2', 'E8', 'E14'],['E2', 'E8', 'E20'], ['E8', 'E14', 'E20'],['E14','E20','E2'],
                 ['E2', 'E3', 'E8'],['E8', 'E9', 'E14'],['E14', 'E15', 'E20'],['E20', 'E21', 'E2']]
# three lanes collide on three points
three_collision = [['E8', 'E3', 'E14'],['E2', 'E21', 'E8'],['E14', 'E9', 'E20'],['E20', 'E15', 'E2']]
# four lanes collide on four point
four_collision = [['E2', 'E8', 'E14', 'E20'],['E3', 'E9', 'E15', 'E21']]
root = r'C:\Users\luoya\Desktop\YuCheng-LuoYang'
# lane_id:collision route
# collisionRouteMap = {'E2': ['A', 'D', 'F'],
#                      'E3': ['B', 'E'],
#                      'E8': ['C', 'B', 'A'],
#                      'E9': ['E', 'G'],
#                      'E14': ['H', 'E', 'C'],
#                      'E15': ['G', 'D'],
#                      'E20': ['F', 'G', 'H'],
#                      'E21': ['D', 'B']
#                      }

# collisionAreas = {   
#         'E2':{
#             'A':[8,10],
#             'D':[11,17],
#             'F':[18,20]
#                 },
#         'E3':{
#             'B':[5.32,10.92],
#             'E':[13.02,18.72]
#                 },
#         'E8':{
#             'C':[8,10],
#             'B':[11,17],
#             'A':[18,20]
#                 },
#         'E9':{
#             'E':[5.32,10.92],
#             'G':[13.02,18.72]
#                 },
#         'E14':{
#             'H':[8,10],
#             'E':[11,17],
#             'C':[18,20]
#                 },
#         'E15':{
#             'G':[5.32,10.92],
#             'D':[13.02,18.72]
#                 },
#         'E20':{
#             'F':[8,10],
#             'G':[11,17],
#             'H':[18,20]
#                 },
#         'E21':{
#             'D':[5.32,10.92],
#             'B':[13.02,18.72]
#                 }
#     }

# collisionPoints = {'A': (-5.0, 5.0),
#                   'B': (0.0, 5.0),
#                   'C': (5.0, 5.0),
#                   'D': (-5.0, 0.0),
#                   'E': (5.0, 0.0),
#                   'F': (-5.0, -5.0),
#                   'G': (0.0, -5.0),
#                   'H': (5.0, -5.0),
#                   }

# collisionAreas = {   
#         'E2':{
#             'A':[(-5,6),(-5,4)],
#             'D':[(-5,2),(-5,-2)],
#             'F':[(-5,-4),(-5,-6)]
#                 },
#         'E3':{
#             'B':[(0,8),(2,5)],
#             'E':[(5,2),(8,0)]
#                 },
#         'E8':{
#             'C':[(6,5),(4,5)],
#             'B':[(2,5),(-2,5)],
#             'A':[(-4,5),(-6,5)]
#                 },
#         'E9':{
#             'E':[(8,0),(5,-2)],
#             'G':[(2,-5),(0,-8)]
#                 },
#         'E14':{
#             'H':[(5,-6),(5,-4)],
#             'E':[(5,-2),(5,2)],
#             'C':[(5,4),(5,6)]
#                 },
#         'E15':{
#             'G':[(0,-8),(-2,-5)],
#             'D':[(-5,-2),(-8,0)]
#                 },
#         'E20':{
#             'F':[(-6,-5),(-4,-5)],
#             'G':[(-2,-5),(2,-5)],
#             'H':[(4,-5),(6,-5)]
#                 },
#         'E21':{
#             'D':[(-8,0),(-5,2)],
#             'B':[(-2,5),(0,-8)]
#                 }
#     }



intersection_entrance = {'E2': (-5.0, 14.0),
                         'E3': (-1.7, 14),
                         'E8': (14.0, 5.0),
                         'E9': (14.0, 1.7),
                         'E14': (5.0, -14.0),
                         'E15': (1.7, -14.0),
                         'E20': (-14.0, -5.0),
                         'E21': (-14.0, -1.7)}


from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import numpy as np

from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from collections import defaultdict



import xml.etree.ElementTree as ET

def get_junctions_in_bounding_box(net_file, top_left, bottom_right):
    # Parse the network file
    tree = ET.parse(net_file)
    root = tree.getroot()
    
    # Calculate bounding box limits
    min_x = min(top_left[0], bottom_right[0])
    max_x = max(top_left[0], bottom_right[0])
    min_y = min(top_left[1], bottom_right[1])
    max_y = max(top_left[1], bottom_right[1])
    
    # List to store junction IDs within the bounding box
    junction_ids = []
    
    # Iterate through all junction elements in the net.xml file
    for junction in root.findall('junction'):
        x = float(junction.get('x'))
        y = float(junction.get('y'))
        
        # Check if the junction's coordinates are within the bounding box
        if min_x <= x <= max_x and min_y <= y <= max_y:
            junction_ids.append(junction.get('id'))
    
    return junction_ids


import xml.etree.ElementTree as ET
import math
import xml.etree.ElementTree as ET
import math

def find_nearest_junctions_with_box(net_file, center, num_junctions):
    # Parse the network file
    tree = ET.parse(net_file)
    root = tree.getroot()
    
    # List to store junction IDs, their distances to the center, and coordinates
    junctions_with_distance = []
    
    # Iterate through all junction elements in the net.xml file
    for junction in root.findall('junction'):
        x = float(junction.get('x'))
        y = float(junction.get('y'))
        
        # Calculate the Euclidean distance from the center
        distance = math.sqrt((x - center[0])**2 + (y - center[1])**2)
        
        # Append tuple (distance, junction_id, x, y) to the list
        junctions_with_distance.append((distance, junction.get('id'), x, y))
    
    # Sort junctions by distance
    junctions_with_distance.sort(key=lambda x: x[0])
    
    # Select the top `num_junctions` nearest junctions
    nearest_junctions = junctions_with_distance[:num_junctions]
    nearest_junction_ids = [junction_id for _, junction_id, _, _ in nearest_junctions]
    
    # Calculate the bounding box for the selected junctions
    min_x = min(x for _, _, x, _ in nearest_junctions)
    max_x = max(x for _, _, x, _ in nearest_junctions)
    min_y = min(y for _, _, _, y in nearest_junctions)
    max_y = max(y for _, _, _, y in nearest_junctions)
    
    # Define the top-left and bottom-right corners of the bounding box
    top_left = (min_x, max_y)
    bottom_right = (max_x, min_y)
    
    return nearest_junction_ids, top_left, bottom_right

# Example usage
# net_file = r'E:\WorkShare\DCC.net.xml'  # Replace with the path to your netfile
# center = (3836, 2663)    # Replace x1, y1 with the coordinates of the top-left corner
# num_junctions = 200  # Replace with the desired number of nearest junctions
# nearest_junction_ids, top_left, bottom_right = find_nearest_junctions_with_box(net_file, center, num_junctions)
# print("Nearest junction IDs:", len(nearest_junction_ids))
# print("Top-left corner of bounding box:", top_left)
# print("Bottom-right corner of bounding box:", bottom_right)


# top_left = (2703, 3333)    # Replace x1, y1 with the coordinates of the top-left corner
# bottom_right = (4498, 1867) # Replace x2, y2 with the coordinates of the bottom-right corner
# junction_ids_in_box = get_junctions_in_bounding_box(net_file, top_left, bottom_right)
# print("Junction IDs in bounding box:", len(junction_ids_in_box))




def cluster_and_plot_intersections(intersection_results, eps=3, min_samples=1,plot=0):
    """
    Plots and returns cluster details for intersection points with annotations of centroids.

    Parameters:
    - intersection_results (dict): Dictionary where keys are junction IDs and values are lists of (x, y) coordinates.
    - eps (float): The maximum distance between two samples for them to be considered as in the same neighborhood.
    - min_samples (int): The number of samples in a neighborhood for a point to be considered as a core point.

    Returns:
    - dict: A dictionary containing details about clusters for each junction, including centroid and radius.
    """
    cluster_details = defaultdict(list)
    collision_points = defaultdict(list)
    if plot:
        plt.figure(figsize=(10, 6))
    # Define a list of distinct colors for each cluster using a colormap
    color_map = plt.cm.get_cmap('tab20')  # Use a larger colormap if more than 20 clusters are expected
    num_colors = 20  # Adjust based on the expected number of clusters

    # Get a list of colors from the color map
    colors = [color_map(i) for i in range(num_colors)]
    
    for junction_id, points in intersection_results.items():
        points_array = np.array(points)
        clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(points_array)
        labels = clustering.labels_
        
        
        unique_labels = set(labels)
        id =0
        for k in unique_labels:
            if k == -1:
                # Black used for noise.
                col = 'k'
            else:
                col = colors[k % num_colors]

            class_member_mask = (labels == k)
            xy = points_array[class_member_mask]
            centroid = np.mean(xy, axis=0)
            
            cluster_details[junction_id].append({'centriod': centroid, 'radius': eps})
            collision_points[junction_id].append((float(centroid[0]),centroid[1]))
            
            if plot:
                
                ax = plt.gca()  # Get current axes instance
                circle = Circle(centroid, radius=eps, color=col, fill=False, linestyle='dashed')
                ax.add_patch(circle)
                plt.plot(xy[:, 0], xy[:, 1], 'o', markerfacecolor=col, markeredgecolor='k', markersize=8)
                offset_x = 0.5  # Adjust this value to move text right (positive) or left (negative)
                offset_y = -1  # Adjust this value to move text up (positive) or down (negative)
                # plt.text(centroid[0] + offset_x, centroid[1] + offset_y, f'({centroid[0]:.2f}, {centroid[1]:.2f})', color='black')
                plt.text(centroid[0] + offset_x, centroid[1] + offset_y, f'{id}', color='black')
                id+=1


        if plot:
            plt.title(f"Clustered Intersection Points for Junction {junction_id}")
            plt.xlabel("X Coordinate")
            plt.ylabel("Y Coordinate")
            plt.grid(True)
            ax.set_aspect('equal', adjustable='datalim')
            plt.show()

    return cluster_details,collision_points

import xml.etree.ElementTree as ET
from shapely.geometry import LineString
from itertools import combinations

def process_xml_and_group_intersections(filepath,debug = []):
    # Load and parse the XML file
    tree = ET.parse(filepath)
    root = tree.getroot()

    # Dictionary to map junction IDs to lists of LineStrings
    junctions = {}
    junctions_full = {}

    # Extract data for each lane
    for edge in root.findall('.//edge'):
        edge_id = edge.get('id')
        # Extract the junction ID (all before the last underscore)
        junction_id = '_'.join(edge_id.split('_')[:-1])
        res = junction_id.split(':')
        if len(res)>1:
            junction_id = res[1]
        if debug :
            if  junction_id == debug:
                for lane in edge.findall('.//lane'):
                    lane_id = lane.get('id')
                    shape_data = lane.get('shape')
                    points = [tuple(map(float, p.split(','))) for p in shape_data.split()]
                    line_string = LineString(points)
                    
                    # Add the line string to the correct junction ID
                    if junction_id not in junctions:
                        junctions[junction_id] = []
                        junctions_full[junction_id] = {}
                    junctions[junction_id].append(line_string)
                    junctions_full[junction_id][lane_id] = line_string
              
                    
                        
        else:   
            for lane in edge.findall('.//lane'):
                lane_id = lane.get('id')
                shape_data = lane.get('shape')
                points = [tuple(map(float, p.split(','))) for p in shape_data.split()]
                line_string = LineString(points)
                
                # Add the line string to the correct junction ID
                if junction_id not in junctions:
                    junctions[junction_id] = []
                    junctions_full[junction_id] = {}
                junctions[junction_id].append(line_string)
                junctions_full[junction_id][lane_id] = line_string

    # Now find intersections within each junction, ignoring endpoints
    intersection_results = {}
    for junction_id, lines in junctions.items():
        if junction_id != '':
            intersections = []
            for line1, line2 in combinations(lines, 2):
                if line1.intersects(line2):
                    intersection_point = line1.intersection(line2)
                    if intersection_point.geom_type == 'Point':
                        # Retrieve start and end coordinates directly from the LineString
                        line1_start, line1_end = line1.coords[0], line1.coords[-1]
                        line2_start, line2_end = line2.coords[0], line2.coords[-1]
                        point_coords = (intersection_point.x, intersection_point.y)

                        # Check if the intersection is not at the end points of either line
                        if not (point_coords == line1_start or
                                point_coords == line1_end or
                                point_coords == line2_start or
                                point_coords == line2_end):
                            intersections.append(point_coords)
            
            if intersections:
                intersection_results[junction_id] = intersections

    # Return the grouped intersections
    return junctions_full,intersection_results

def waypoints_through_circles(waypoints, circles,offset=1):
    """
    Function to determine which waypoints (linestrings) pass through given circles (centroids with radii).

    Parameters:
    - waypoints (dict): A dictionary where keys are lane_ids and values are shapely LineStrings.
    - circles (list): A list of dictionaries, each containing a 'centroid' (tuple) and 'radius' (float).

    Returns:
    - dict: A dictionary where each key is a lane_id and each value is a list of circle ids that the linestring passes through.
    """
    
    junction_ids = list(waypoints.keys())
    res = {}
    for junction_id in junction_ids:
        temp = {}
        waypoint = waypoints[junction_id]
        circle = circles[junction_id]
        # Create buffers for each circle
        circle_buffers = [(i, Point(centroid['centriod']).buffer(centroid['radius']-offset), Point(centroid['centriod'])) 
                        for i, centroid in enumerate(circle)]
        
        # Iterate through each waypoint
        for lane_id, linestring in waypoint.items():
            intersected_circles = []
            # Iterate through each circle to check intersections
            for idx, buffer, centroid in circle_buffers:
                if linestring.intersects(buffer):
                    # Calculate the distance from the linestring's start point to the circle's centroid
                    distance = linestring.project(centroid)
                    intersected_circles.append((idx, distance))
            
            # Sort the intersected circles based on distance from the linestring's start point
            intersected_circles.sort(key=lambda x: x[1])
            # Store only the circle IDs in the result, preserving the geometric sequence
            if intersected_circles:
                temp[lane_id] = [circle_id for circle_id, _ in intersected_circles]

                
        res[junction_id] = temp
            
    return res

from shapely.geometry import LineString, Point
from shapely.ops import split
def waypoints_through_circles_v2(waypoints, circles,):
    """
    Function to determine which waypoints (linestrings) pass through given circles (centroids with radii).

    Parameters:
    - waypoints (dict): A dictionary where keys are lane_ids and values are shapely LineStrings.
    - circles (list): A list of dictionaries, each containing a 'centroid' (tuple) and 'radius' (float).

    Returns:
    - dict: A dictionary where each key is a lane_id and each value is a list of circle ids that the linestring passes through.
    """
    
    junction_ids = list(waypoints.keys())
    res = {}
    for junction_id in junction_ids:
        temp = {}
        waypoint = waypoints[junction_id]
        circle = circles[junction_id]
        # Create buffers for each circle
    # Create buffers for each circle and keep the centroids for distance calculation
        circle_buffers = [(i, Point(centroid['centriod']).buffer(centroid['radius'])) 
                        for i, centroid in enumerate(circle)]
        
        # Iterate through each waypoint
        for lane_id, linestring in waypoint.items():
            details = {}
            # Iterate through each circle to check intersections
            for idx, buffer in circle_buffers:
                if linestring.intersects(buffer):
                    # Calculate intersection
                    intersection = linestring.intersection(buffer)
                    # Split the linestring at the points where it enters and exits the circle
                    if not intersection.is_empty:
                        fragments = split(linestring, intersection.boundary)
                        entry_distance = linestring.project(intersection.boundary.geoms[0])
                        exit_distance = linestring.project(intersection.boundary.geoms[-1])
                        details[idx] = [entry_distance, exit_distance]
            
            # Sort the details dictionary by the entry distances
            if details:
                sorted_details = {k: v for k, v in sorted(details.items(), key=lambda item: item[1][0])}
                temp[lane_id] = sorted_details
               
        res[junction_id] = temp
            
    return res


def parse_connections(xml_file):
    # Parse the XML file once and build detailed mapping from 'via' IDs to lane details
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    connections_map = {}
    lane_connection_map = defaultdict(dict)  # This will store the detailed from-to lane mapping

    for connection in root.findall('connection'):
        via_id = connection.get('via')
        state = connection.get('state')
        from_edge = connection.get('from')

            
        from_lane_index = connection.get('fromLane')
        to_edge = connection.get('to')
        to_lane_index = connection.get('toLane')

        from_lane_id = f"{from_edge}_{from_lane_index}"
        to_lane_id = f"{to_edge}_{to_lane_index}"
        connection_key = f"{from_lane_id}/{to_lane_id}"
        
        connections_map[via_id] = connection_key
        lane_connection_map[from_lane_id][to_edge] = f"{to_edge}_{to_lane_index}"

    return connections_map, lane_connection_map

def replace_keys_with_from_v2(xml_file, input_dict):
    # Build the connections and detailed lane connection maps from the XML
    connections_map, lane_connection_map = parse_connections(xml_file)

    # Prepare the updated dictionary
    updated_dict = defaultdict(dict)
    for junction_id, vias in input_dict.items():
        for via_id, value in vias.items():
            # Use the connection key if available; otherwise, retain the original via_id
            connection_key = connections_map.get(via_id, via_id)
            updated_dict[junction_id][connection_key] = value

    return updated_dict, lane_connection_map

def replace_keys_with_from(xml_file, input_dict):

    

    def find_from_to(xml_file, via_id,lane_connection_map):
        # Parse the XML file
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # Iterate through all 'connection' elements
        for connection in root.findall('connection'):
            # Check if the 'via' attribute matches the given via_id
            if connection.get('via') == via_id:
                from_value = connection.get('from')
                from_lane_index= connection.get('fromLane')
                to_value = connection.get('to')
                to_lane_index= connection.get('toLane')
                lane_connection_map[from_value+'_'+from_lane_index][to_value] = to_value+'_'+to_lane_index
                
                return from_value+'_'+from_lane_index, to_value+'_'+to_lane_index,from_value+'_'+from_lane_index+'/'+to_value+'_'+to_lane_index,lane_connection_map
        
        # Return None if no match is found
        return None, None
    
    updated_dict = defaultdict(dict)
    lane_connection_map = defaultdict(dict)
    for junction_id in list(input_dict.keys()):
        for via_id, value in input_dict[junction_id].items():
            from_lane_id, to_lane_id,from_to,lane_connection_map = find_from_to(xml_file, via_id,lane_connection_map)
            if from_to is not None:
                updated_dict[junction_id][from_to] = value
            else:
                updated_dict[junction_id][via_id] = value  # Keep the original key if no match is found

    return updated_dict,lane_connection_map

def change_route_file_for_CoTV(input_file, output_file):
    import xml.etree.ElementTree as ET
    # Parse the input XML file
    tree = ET.parse(input_file)
    root = tree.getroot()

    # Create a new XML tree for the output
    new_root = ET.Element("routes")

    # Process each vehicle in the original file
    for vehicle in root.findall('vehicle'):
        # Extract the necessary attributes from the original vehicle element
        depart = vehicle.get('depart')
        type_id = vehicle.get('type')
        vehicle_id = vehicle.get('id')

        # Create a new vehicle element with the modified format
        new_vehicle = ET.SubElement(new_root, 'vehicle', {
            'id': f"{vehicle_id}_{depart}",
            'type': type_id,
            'depart': f"{float(depart):06.2f}",
            'departLane': "best",
            'departPos': "random_free",
            'departSpeed': "max",
            'arrivalPos': "max",
            'route': vehicle.find('route').get('edges').replace(' ', '_to_')  # Example conversion logic
        })

    # Process routes separately if needed
    # Example route conversion (This section would need to be customized based on specific logic for route IDs)
    for vehicle in root.findall('vehicle'):
        route = vehicle.find('route')
        new_route = ET.SubElement(new_root, 'route', {
            'id': route.get('edges').replace(' ', '_to_'),  # Simplified conversion, likely needs real logic
            'edges': route.get('edges')  # Simplified: this would need actual conversion logic
        })

    # Write the new XML tree to the output file
    new_tree = ET.ElementTree(new_root)
    new_tree.write(output_file, encoding='utf-8', xml_declaration=True)




import xml.etree.ElementTree as ET

def find_tl_junctions(xml_file, auto_junction_ids):
    # Parse the XML file
    traffic_light_junction_ids = []
    tree = ET.parse(xml_file)
    root = tree.getroot()

    # # Find and remove <tlLogic> elements with the specified IDs
    # for tlLogic in root.findall('tlLogic'):
    #     if tlLogic.get('id') in tlLogic_ids_to_remove:
    #         root.remove(tlLogic)

    # Find and modify <junction> elements with the specified IDs
    for junction in root.findall('junction'):
        if junction.get('id') in auto_junction_ids and junction.get('type') == 'traffic_light':
            traffic_light_junction_ids.append(junction.get('id'))
    return traffic_light_junction_ids
           

def extract_tl_logic(input_file, output_file, query_ids):
    # Parse the XML file
    tree = ET.parse(input_file)
    root = tree.getroot()

    # Create a new XML root for the output
    new_root = ET.Element("additional")

    # Iterate through each tlLogic element and check if its id is in the list of query_ids
    for tl_logic in root.findall('tlLogic'):
        if tl_logic.attrib['id'] in query_ids:
            new_root.append(tl_logic)

    # Create a new tree from the new root
    new_tree = ET.ElementTree(new_root)

    # Write the new tree to an output file
    new_tree.write(output_file, encoding='utf-8', xml_declaration=True)

import random
import matplotlib.pyplot as plt
import random
import matplotlib.pyplot as plt

def generate_cyclic_square_functions(N):
    periods_per_function = 6
    duration = 600  # seconds per period
    value_range = list(range(400, 1300, 100))  # Values from 400 to 1200 with step of 100
    
    function_list = []
    for _ in range(N):
        function_values = []
        for _ in range(periods_per_function):
            value = random.choice(value_range)
            function_values.append((value, duration))
        function_list.append(function_values)
    
    return function_list

def plot_functions(function_list):
    plt.figure(figsize=(10, 6))
    for function_idx, function in enumerate(function_list):
        times = [0]
        values = [function[0][0]]  # Start with the first value to ensure correct plotting
        for value, duration in function:
            # Append current end time and the value
            current_time = times[-1] + duration
            times.extend([current_time, current_time])
            values.extend([value, value])
        # Remove the last redundant time and value
        times.pop()
        values.pop()
        plt.step(times, values, where='post', label=f'Function {function_idx + 1}')
    
    plt.xticks(range(0, 3601, 600))  # Set x-axis ticks at each 600 seconds up to 3600 seconds
    plt.xlabel('Time (s)')
    plt.ylabel('Value')
    plt.title('Cyclic Square Wave Functions')
    plt.legend()
    plt.grid(True)
    plt.show()


import random
import xml.etree.ElementTree as ET

def generate_cyclic_square_functions(N):
    periods_per_function = 6
    duration = 600  # seconds per period
    value_range = list(range(400, 1300, 100))  # Values from 400 to 1200 with step of 100
    function_list = []
    for _ in range(N):
        function_values = []
        for _ in range(periods_per_function):
            value = random.choice(value_range)
            function_values.append(value)
        function_list.append(function_values)
    return function_list



import numpy as np
import matplotlib.pyplot as plt
import random

# Function to generate cyclic square wave functions
def generate_cyclic_square_functions(N, periods_per_function=6, value_range=None):
    if value_range is None:
        value_range = list(range(400, 1300, 100))  # Default values from 400 to 1200 with step of 100

    function_list = []
    for _ in range(N):
        function_values = [random.choice(value_range) for _ in range(periods_per_function)]
        function_list.append(function_values)
    return function_list

# Function to generate sine wave functions based on flow rate functions
def generate_sine_wave_functions():
    # Parameters for the sine wave
    A = 400  # Amplitude
    B = np.pi / 300  # Frequency
    D = 600  # Baseline value

    # Flow rate functions for each route
    flow_rate_functions = {
        "north_south": lambda x: A * np.sin(B * (x - 0)) + D,
        "north_east": lambda x: A * np.sin(B * (x - 50)) + D,
        "north_west": lambda x: A * np.sin(B * (x - 100)) + D,
        "south_north": lambda x: A * np.sin(B * (x - 150)) + D,
        "south_east": lambda x: A * np.sin(B * (x - 200)) + D,
        "south_west": lambda x: A * np.sin(B * (x - 250)) + D,
        "east_north": lambda x: A * np.sin(B * (x - 300)) + D,
        "east_south": lambda x: A * np.sin(B * (x - 350)) + D,
        "east_west": lambda x: A * np.sin(B * (x - 400)) + D,
        "west_north": lambda x: A * np.sin(B * (x - 450)) + D,
        "west_south": lambda x: A * np.sin(B * (x - 500)) + D,
        "west_east": lambda x: A * np.sin(B * (x - 500)) + D,
    }

    return flow_rate_functions

# Main plotting function
def plot_traffic_directions(functions, directions, function_type="cyclic_square", save_dir=r'C:/Users/shiyu/OneDrive/Desktop/MCTS0923/Trajectory_planning_torch_v2/sim/output/'):
    time_per_period = 600  # seconds
    x = np.linspace(0, time_per_period * 6, 1000)  # Fine-grained time steps for smooth sine waves

    for idx, direction in enumerate(directions):
        plt.figure(figsize=(8, 6))  # Separate plot for each direction

        if function_type == "cyclic_square":
            y = functions[idx] + [functions[idx][-1]]  # Extend the last value for step continuity
            x_extended = np.arange(len(functions[idx]) + 1) * time_per_period
            plt.step(x_extended, y, where='post', linewidth=2.5, label=f"{direction.capitalize()} ({function_type})")

        elif function_type == "sine_wave":
            flow_rate_function = functions[direction]
            y_values = [flow_rate_function(t) for t in x]
            plt.plot(x, y_values, linewidth=2.5, label=f"{direction.capitalize()} ({function_type})")

        plt.title(f"{direction.capitalize()} Direction", fontsize=24)
        plt.xlabel("Time (seconds)", fontsize=20)
        plt.ylabel("Flow Rate", fontsize=20)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.grid()
        # plt.legend()
        plt.tight_layout()

        file_name = f"{idx}_{function_type}_plot.png"
        plt.savefig(save_dir + file_name)  # Save each plot separately
        # plt.show()

# Directions list
directions = [
    "north_south", "north_east", "north_west", "south_north",
    "south_east", "south_west", "east_north", "east_south",
    "east_west", "west_north", "west_south", "west_east"
]

# # Generate and plot cyclic square functions
# cyclic_functions = generate_cyclic_square_functions(len(directions))
# plot_traffic_directions(cyclic_functions, directions, function_type="cyclic_square")

# # Generate and plot sine wave functions
# sine_functions = generate_sine_wave_functions()
# plot_traffic_directions(sine_functions, directions, function_type="sine_wave")


import numpy as np
import xml.etree.ElementTree as ET
import math

def generate_sin_flows(output_file=r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\Trajectory_planning_torch_v2\sim\sin.rou.xml'):
    # Define the simulation parameters
    simulation_time = 3600  # in seconds

    # Flow rate functions for each route, defined as examples
    A = 400
    B = np.pi / 300
    D = 600
    flow_rate_functions = {
        "north_south": lambda x: A * np.sin(B * (x - 0)) + D,
        "north_east": lambda x: A * np.sin(B * (x - 50)) + D,
        "north_west": lambda x: A * np.sin(B * (x - 100)) + D,
        "south_north": lambda x: A * np.sin(B * (x - 150)) + D,
        "south_east": lambda x: A * np.sin(B * (x - 200)) + D,
        "south_west": lambda x: A * np.sin(B * (x - 250)) + D,
        "east_north": lambda x: A * np.sin(B * (x - 300)) + D,
        "east_south": lambda x: A * np.sin(B * (x - 350)) + D,
        "east_west": lambda x: A * np.sin(B * (x - 400)) + D,
        "west_north": lambda x: A * np.sin(B * (x - 450)) + D,
        "west_south": lambda x: A * np.sin(B * (x - 500)) + D,
        "west_east": lambda x: A * np.sin(B * (x - 500)) + D,
    }


    # Initialize XML for routes
    root = ET.Element('routes')
    ET.SubElement(root, 'vType', id="passenger", minGap="3.0", carFollowModel="IDM", sigma="0.5", tau="0.5", accel="2.6", decel="4.5",  length="5" ,maxSpeed="33.33").tail = "\n"
    step = 1
    # Generate flows for each route
    for second in range(0,simulation_time,step):
        for route, rate_function in flow_rate_functions.items():
        
            rate_per_h = rate_function(second)

            flow_id = f"{route}_{second}"
            flow_element = ET.SubElement(root, 'flow', id=flow_id, type="passenger", route=route, begin=str(second), end=str(second + step),
                            period=str(3600/rate_per_h))
            flow_element.tail = "\n"

    # Save to XML file
    tree = ET.ElementTree(root)
    tree.write(output_file)


def get_simulation_times(config_file_path):
    """
    Reads the simulation times (start, end, and step length) from a SUMO configuration file.
    
    :param config_file_path: Path to the SUMO configuration file (.sumocfg)
    :return: A tuple containing (start_time, end_time, step_length)
    """
    # Load and parse the XML file
    tree = ET.parse(config_file_path)
    root = tree.getroot()

    # Initialize variables for simulation start and end time
    sim_start_time = None
    sim_end_time = None
    step_length = None

    # Navigate through XML to find time settings
    for time_element in root.findall('time'):
        # Get the 'begin' time
        begin = time_element.find('begin')
        if begin is not None:
            sim_start_time = float(begin.attrib['value'])

        # Get the 'end' time
        end = time_element.find('end')
        if end is not None:
            sim_end_time = float(end.attrib['value'])
        
        # Get the 'step-length'
        step = time_element.find('step-length')
        if step is not None:
            step_length = float(step.attrib['value'])

    # Return the results as a tuple
    return sim_start_time, sim_end_time, step_length

# Example usage:
# start_time, end_time, step_length = get_simulation_times('path/to/your/sumo_config_file.sumocfg')
# print(f"Simulation Start Time: {start_time}")
# print(f"Simulation End Time: {end_time}")
# print(f"Simulation Step Length: {step_length}")


# generate_sin_flows()

# Example usage
# change_route_file_for_CoTV(r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\Trajectory_planning_torch_v2\sim\output\PPO_res\traffic_light\1000\intersection1000.rou.xml', r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\Trajectory_planning_torch_v2\sim\output\PPO_res\traffic_light\1000\CoTV_intersection1000.rou.xml')

# Usage example
net_file_path = root+r'\sim\DCC.net.xml'
# net_file_path = root+r'\sim\single_4_3.net.xml'
# net_file_path = root+r'\sim\intersection.net.xml'
# backup full urban network

junction_shapes,junction_intersections = process_xml_and_group_intersections(net_file_path)

cas,collisionPoints = cluster_and_plot_intersections(junction_intersections,plot=0)
all_junction_ids = list(collisionPoints.keys())
res = waypoints_through_circles(junction_shapes,cas)
# print(res)  

collisionRouteMap, lane_connection_map= replace_keys_with_from_v2(net_file_path,res)

c=0
# auto junctions are junction within 8*8 and have intersected inner lane
auto_junction_ids = []
oversize_junction_ids= []
fine_tune_junction_ids = []

for j_id in collisionRouteMap.keys():
    n_connection = len(list(collisionRouteMap[j_id]))
    temp = []
    for v in list(collisionRouteMap[j_id].values()):
        temp.extend(v)
    n_ca = max(temp)
    if n_connection>HIGH_LVL_MAX_ROUTE or n_ca>HIGH_LVL_MAX_ROUTE:
        # print(v)
        oversize_junction_ids.append(j_id)
        c +=1
    else:
        auto_junction_ids.append(j_id)
print(c)

res1 = waypoints_through_circles_v2(junction_shapes,cas)
# print(res1)

collisionAreas,_ = replace_keys_with_from_v2(net_file_path,res1)




# output_file = r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\Trajectory_planning_torch_v2\sim\DCC.net.xml'
tl_junctions_to_convert = find_tl_junctions(net_file_path, auto_junction_ids)
tl_junctions_to_activate = find_tl_junctions(net_file_path, oversize_junction_ids)
# Call the function with the specified parameters
extract_tl_logic(f'{root}\sim\DCC_trafficlights.add.xml', 
                 f'{root}\sim\DCC_trafficlights_trim.add.xml', tl_junctions_to_activate)
m=0


center = (3836, 2663)   
nearest_junction_ids, top_left, bottom_right = find_nearest_junctions_with_box(net_file_path, center, 500)
fine_tune_junction_ids = [item for item in nearest_junction_ids if item in auto_junction_ids]

scope_junction_ids = []
nearest_junction_ids_, top_left, bottom_right = find_nearest_junctions_with_box(net_file_path, center, 2000)
scope_junction_ids = [item for item in nearest_junction_ids_ if item in auto_junction_ids]

class PlatoonJSONEncoder(json.JSONEncoder):
    def default(self, o: Platoon):
        # 返回字典类型
        return {"id": o.id, "start": o.start, "veh_num": o.veh_num, "lane_id": o.lane_id, "speed": o.speed}

    # def encode(self, o: Person):
    #     # 直接返回字典，
    #     return str({"age": o.age, "name": o.name})


class PlatoonJSONDecoder(json.JSONDecoder):
    def decode(self, s: str):
        obj_dict = json.loads(s)
        # return Person(obj_dict['age'], obj_dict['age'])
        return Platoon(**obj_dict)


def randrange_float(start, stop, step):
    return random.randint(0, int(round((stop - start) / step))) * step + start

def generate_board_v2(junction_id,board_info, rebuild,inter_slot_gap):

    temp_platoon_list = []
    initial_board = []
    nested_list = [[[-1, -1] for _ in range(HIGH_LVL_MAX_ROUTE)] for _ in range(HIGH_LVL_MAX_ROUTE)]
    
    if rebuild:
        for info in board_info:
            id = info[0]
            start_dis = info[1]
            veh_num = info[2]
            lane_id = info[3]
            speed = info[4]

            p = Platoon(id, start_dis, veh_num, lane_id, speed,inter_slot_gap)
            temp_platoon_list.append([p])
            col = p.calc_board_v2(b_list, collisionRouteMap[junction_id],collisionAreas[junction_id])
            initial_board.append(col)
            nested_list[id] = col

        # if len(initial_board) < 8:
        #     for n in range(len(initial_board), 8):
        #         col = []
        #         for i in range(0, len(b_list)):
        #             col.append([INVALID, INVALID])
        #         initial_board.append(col)
        #         a = 1
        return nested_list,temp_platoon_list,board_info
    else:
        board_info = []
        
        dict_size = len(collisionRouteMap[junction_id])

        # Generate a random number for n between 1 and dict_size
        n = random.randint(1, dict_size)

        # Extract keys from the dictionary
        keys = list(collisionRouteMap[junction_id].keys())

        # Pick n unique keys
        picked_keys = random.sample(keys, n)

        # Create a new dictionary containing the picked keys and values
        working_collision_map = {key: collisionRouteMap[junction_id][key] for key in picked_keys}
        pid = 0
        for lane_id, collision_area in working_collision_map.items():
                
                if lane_id in ['E2', 'E8', 'E14', 'E20']:
                    speed = 5
                else:
                    speed = 4

                veh_num = random.randint(1, 5)

                start_dis = randrange_float(1, 15, 0.5)

                p = Platoon(pid, start_dis, veh_num, lane_id, speed,3)
                

                temp_platoon_list.append([p])

                board_info.append([p.id,p.start,p.veh_num,p.lane_id,p.speed,n])

                col = p.calc_board_v2(b_list, collisionRouteMap[junction_id],collisionAreas[junction_id])

                initial_board.append(col)
                pid+=1
            
        if len(initial_board) < HIGH_LVL_MAX_ROUTE:
            for n in range(len(initial_board), HIGH_LVL_MAX_ROUTE):
                col = []
                for i in range(0, len(b_list)):
                    col.append([INVALID, INVALID])
                initial_board.append(col)
                a = 1
        return initial_board,temp_platoon_list,board_info








# def generate_board(b_id,r=0, r_c=0, r_p=0, sd=[], pii=[], rebuild=False):
#     if rebuild:
#         r=r
#         r_c=r_c
#         r_p=r_p
#         sd = sd
#         pii = pii
#     else:
#         r=0
#         r_c=0
#         r_p=0
#         sd = []
#         pii = []

#     collision_pattern = []
#     platoon_pattern = []
#     initial_board = []
#     platoon_list = []
#     id = 0
#     if not rebuild:
#         r = random.randint(1, 5)
#     if r == 1:
#         collision_pattern = one_collision
#         platoon_pattern = [[1, 1], [1, 2], [2, 1], [1, 3], [3, 1]]
#     elif r == 2:
#         collision_pattern = one_collision_
#         platoon_pattern = [[1, 1, 1], [1, 1, 2], [1, 2, 1], [2, 1, 1]]
#     elif r == 3:
#         collision_pattern = two_collision
#         platoon_pattern = [[1, 1, 1], [1, 1, 2], [1, 2, 1], [2, 1, 1]]
#     elif r == 4:
#         collision_pattern = three_collision
#         platoon_pattern = [[1, 1, 1], [1, 1, 2], [1, 2, 1], [2, 1, 1]]
#     elif r == 5:
#         collision_pattern = four_collision
#         platoon_pattern = [[1, 1, 1, 1]]
#     if not rebuild:
#         r_c = random.randint(0, len(collision_pattern) - 1)
#         r_p = random.randint(0, len(platoon_pattern) - 1)
#         pii = []

#     for indx, i in enumerate(zip(collision_pattern[r_c], platoon_pattern[r_p])):

#         if rebuild:
#             start_dis = sd[indx]
#         else:
#             start_dis = randrange_float(1, 15, 0.5)
#             sd.append(start_dis)

#         temp_platoon_list = []
#         temp = []
#         lane_id = i[0]
#         if lane_id in ['E2', 'E8', 'E14', 'E20']:
#             speed = 5
#         else:
#             speed = 4
#         p_pattern = i[1]

#         for ind, j in enumerate(range(0, p_pattern)):
#             if rebuild:
#                 veh_num = pii[indx][ind][0]
#             else:
#                 veh_num = random.randint(1, 5)

#             p = Platoon(id, start_dis, veh_num, lane_id, speed,3)

#             temp_platoon_list.append(p)

#             col = p.calc_board_v2(b_list, collisionRouteMap, collisionPoints, intersection_entrance,collisionAreas)
#             initial_board.append(col)
#             if rebuild:
#                 num_gap_slot = pii[indx][ind][1]
#             else:
#                 num_gap_slot = random.randint(0, 3)

#             if not rebuild:
#                 temp.append([veh_num, num_gap_slot])

#             start_dis = start_dis + p.length + num_gap_slot * 6
#             id += 1



#         if p_pattern == 2:
#             temp_platoon_list[0].next = temp_platoon_list[1]
#             temp_platoon_list[1].pre = temp_platoon_list[0]

#         elif p_pattern > 2:
#             temp_platoon_list[0].next = temp_platoon_list[1]
#             temp_platoon_list[len(temp_platoon_list) - 1].pre = temp_platoon_list[len(temp_platoon_list) - 2]
#             for k in range(1, len(temp_platoon_list) - 1):
#                 temp_platoon_list[k].next = temp_platoon_list[k + 1]
#                 temp_platoon_list[k].pre = temp_platoon_list[k - 1]

#         platoon_list.append(temp_platoon_list)
#         if not rebuild:
#             pii.append(temp)

#     if len(initial_board) < MAX_PLATOON_NUM:
#         for n in range(len(initial_board), MAX_PLATOON_NUM):
#             col = []
#             for i in range(0, len(b_list)):
#                 col.append([INVALID, INVALID, INVALID])
#             initial_board.append(col)
#             a = 1

#     return initial_board, platoon_list,[r, r_c, r_p, sd, pii]


initial_board_0 = [
    [[5.0, 5.0, 11.0], [INVALID, INVALID, INVALID], [INVALID, INVALID, INVALID], [5.0, 6.0, 12.0],
     [INVALID, INVALID, INVALID], [5.0, 7.0, 13.0], [INVALID, INVALID, INVALID], [INVALID, INVALID, INVALID]],
    [[5.0, 9.0, 11.0], [5.0, 8.0, 10.0], [5.0, 7.0, 9.0], [INVALID, INVALID, INVALID], [INVALID, INVALID, INVALID],
     [INVALID, INVALID, INVALID], [INVALID, INVALID, INVALID], [INVALID, INVALID, INVALID]],
    [[5.0, 11.0, 13.0], [5.0, 10.0, 12.0], [5.0, 9.0, 11.0], [INVALID, INVALID, INVALID], [INVALID, INVALID, INVALID],
     [INVALID, INVALID, INVALID], [INVALID, INVALID, INVALID], [INVALID, INVALID, INVALID]],
    [[5.0, 13.0, 15.0], [5.0, 12.0, 14.0], [5.0, 11.0, 13.0], [INVALID, INVALID, INVALID], [INVALID, INVALID, INVALID],
     [INVALID, INVALID, INVALID], [INVALID, INVALID, INVALID], [INVALID, INVALID, INVALID]]
]

p0 = Platoon(0, 25, 4, 'E2', 5,3)
p1 = Platoon(1, 35, 1, 'E8', 5,3)
p2 = Platoon(2, 45, 1, 'E8', 5,3)
p3 = Platoon(3, 55, 1, 'E8', 5,3)
p1.next = p2
p2.pre = p1
p2.next = p3
p3.pre = p2
platoon_list_0 = [[p0], [p1, p2, p3]]
# create nnet for this game
v1 = {
    'location': (11, 7.5),
    'length': 3,
    'width': 2,
    'angle': 270,
    'velocity': 10,
    'direction': 0
}
v2 = {
    'location': (2.5, -15),
    'length': 3,
    'width': 2,
    'angle': 0,
    'velocity': 8,
    'direction': 0
}
v3 = {
    'location': (2.5, -25),
    'length': 3,
    'width': 2,
    'angle': 0,
    'velocity': 8,
    'direction': 1
}
v4 = {
    'location': (-7.5, 15),
    'length': 3,
    'width': 2,
    'angle': 180,
    'velocity': 8,
    'direction': 0
}
