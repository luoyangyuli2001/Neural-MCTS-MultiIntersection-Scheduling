import os
import sys
from sumolib import checkBinary
from shapely.geometry import LineString

import sys
import time
from sumolib import checkBinary
import sumolib
import os
import copy
import numpy
import threading
from xml.dom import minidom
from shapely.geometry import Point, LineString, MultiLineString, MultiPoint
import heapq
import math
import queue


USE_TRACI =1

if USE_TRACI == 1:
    import traci
else:
    import libsumo as traci




R = 150
TotalSimTime = 3600
BatchNumber = 3
decelRate = 0.2
isOccupied = False
access_register = {}
intersection_compatible_list_2D = []
flag = 0
access_lane = None
compatible_lane = None
access_register_bck = {}
intersection_internal_lane_dict = {}
intersection_connection_dict = {}
junction_pois = {}
arrival_check_q = queue.Queue()

approching_lanes = ['-E0','-E1','-E2','-E3']

J0_2_0_=[ (7.14,-0.69),(13.99,-1.67)]
J0_8_0_= [(-7.14,0.69) ,(-13.99,1.67)]

def phrase_network(network_file):
    doc = minidom.parse(network_file)
    edges = doc.getElementsByTagName("edge")
    junctions = doc.getElementsByTagName("junction")
    connections = doc.getElementsByTagName("connection")
    internal_lanes= []
    junction_edges = []

    for junction in junctions:
        if junction.getAttribute("type") == 'priority':
            junction_id = junction.getAttribute("id")
            intersection_connection_dict[junction_id] = ''


    for connection in connections:
            if connection.getAttribute("from") in approching_lanes:
                internal_lanes.append(connection.getAttribute("via").split(":")[1])

    internal_lanes = list(set(internal_lanes))


    
    for internal_lane_id in internal_lanes:
        temp_dict = {}
        shape_coords = []
        for edge in edges:
            if edge.getAttribute("function") == 'internal':
                lane = edge.getElementsByTagName("lane")[0]
                lane_id = lane.getAttribute("id")[1:]
                if internal_lane_id == lane_id:
                    speed = lane.getAttribute("speed")
                    length = lane.getAttribute("length")
                    shape = lane.getAttribute("shape")
                    temp_dict['speed'] = float(speed)
                    temp_dict['length'] = float(length)
                    for c in shape.split(' '):
                        coords = (float(c.split(',')[0]), float(c.split(',')[1]))
                        shape_coords.append(coords)
                    if lane_id == 'J0_2_0':
                        shape_coords.extend(J0_2_0_)
                    if lane_id == 'J0_8_0':
                        shape_coords.extend(J0_8_0_)
                    temp_dict['shape'] = copy.deepcopy(shape_coords)
                    dtemp_dict = copy.deepcopy(temp_dict)
                    intersection_internal_lane_dict[internal_lane_id] = dtemp_dict
                    shape_coords.clear()
                    break
    temp_dict.clear()
    for edge in edges:
        if edge.getAttribute("from") in intersection_connection_dict.keys() or \
                edge.getAttribute("to") in intersection_connection_dict.keys():
            edge_id = edge.getAttribute("id")
            junction_edges.append(edge_id)
            for connection in connections:
                if edge_id == connection.getAttribute("from"):
                    intersection_internal_lane_dict[connection.getAttribute("via")[1:]]['from'] = \
                        connection.getAttribute("from") + "_" + connection.getAttribute("fromLane")
                    intersection_internal_lane_dict[connection.getAttribute("via")[1:]]['to'] = \
                        connection.getAttribute("to") + "_" + connection.getAttribute("toLane")
                    intersection_internal_lane_dict[connection.getAttribute("via")[1:]]['dir'] = \
                        connection.getAttribute("dir")
    djunction_edges = copy.deepcopy(junction_edges)
    intersection_internal_lane_dict['edges'] = djunction_edges
    junction_edges.clear()
    intersection_connection_dict[junction_id] = intersection_internal_lane_dict
    a = 1


def get_lane_ids_at_junction(junction_id):
    """Get the IDs of lanes at a junction."""
    # Get the IDs of edges connected to the junction

    net = sumolib.net.readNet('./sim/intersection.net.xml')
    incoming_edges = net.getNode(junction_id).getIncoming()
   
    # Extract edge ids
    incoming_edge_ids = [edge.getID() for edge in incoming_edges]

    return incoming_edge_ids

def get_vehicles_around_junction(junction_id, radius, edge_ids,ign_veh_ids):
    """Get the IDs of vehicles around a junction in SUMO within a certain radius."""
    
    # Get the position of the junction
    junction_x, junction_y = traci.junction.getPosition(junction_id)
    
    # Initialize list to store vehicle ids
    vehicle_ids = []

    for edge_id in edge_ids:
        lane_ids = traci.edge.getLaneNumber(edge_id)
        for lane_index in range(lane_ids):
            lane_id = f"{edge_id}_{lane_index}"
            lane_vehicle_ids = traci.lane.getLastStepVehicleIDs(lane_id)

            for vehicle_id in lane_vehicle_ids:
                # Get the position of the vehicle
                vehicle_x, vehicle_y = traci.vehicle.getPosition(vehicle_id)

                # Compute the Euclidean distance to the junction
                distance = math.sqrt((vehicle_x - junction_x) ** 2 + (vehicle_y - junction_y) ** 2)

                # If the vehicle is within the radius of the junction, add it to the list
                if distance <= radius:
                    vehicle_ids.append(vehicle_id)

    res = set(vehicle_ids) - (set(vehicle_ids)&set(ign_veh_ids))
    return list(res)

def group_vehicles(vehicle_ids):
    vehicle_groups = {}

    for vehicle_id in vehicle_ids:
        lane_id = traci.vehicle.getLaneID(vehicle_id)
        if lane_id not in vehicle_groups:
            vehicle_groups[lane_id] = []

        # Group the vehicles by distance
        if not vehicle_groups[lane_id] or traci.vehicle.getLanePosition(vehicle_id) - traci.vehicle.getLanePosition(vehicle_groups[lane_id][-1][-1]) > 5:
            vehicle_groups[lane_id].append([vehicle_id])
        else:
            vehicle_groups[lane_id][-1].append(vehicle_id)

        # Limit the group size to 5 vehicles
        if len(vehicle_groups[lane_id][-1]) > 5:
            overflow_vehicle = vehicle_groups[lane_id][-1].pop()
            vehicle_groups[lane_id].append([overflow_vehicle])

    return vehicle_groups

def get_lane_shape(junction_id,lane_id):
    for item in intersection_connection_dict[junction_id]:
        for value in item.values():
            if value['from']== lane_id:
                return value['shape']



def get_conflict_platoons(platoons, junction_id,ignore_veh_ids):

    conflict_platoons = {}
    lane_ids = list(platoons.keys())
    if len(lane_ids) ==1:
        for platoon in platoons[lane_ids[0]]:
            ignore_veh_ids.extend(platoon)
        return conflict_platoons,ignore_veh_ids
    
    for i in range(len(lane_ids)):
        f=0
        p = get_lane_shape(junction_id,platoons[lane_ids[i]])
        line1 = LineString(p)
        for j in range(i+1, len(lane_ids)):
            q = get_lane_shape(junction_id,platoons[lane_ids[j]])

            # Create LineStrings from the lists
            
            line2 = LineString(q)

            # Check if the lines intersect
            if line1.intersects(line2):
                conflict_platoons[lane_ids[i]] = copy.deepcopy(platoons[lane_ids[i]])
                f =1
                break
                # If they do, get the point(s) of intersection
                intersection = line1.intersection(line2)
                print(intersection)
        if f ==0:
            for platoon in platoons[lane_ids[i]]:
                ignore_veh_ids.extend(platoon)
    
    return conflict_platoons,ignore_veh_ids





def run():
    """execute the TraCI control loop"""
    junction_id = 'J0'
    radius= 50
    incoming_edge_ids = get_lane_ids_at_junction(junction_id)
    ignore_veh_ids = []
    

    step = 0
    while traci.simulation.getMinExpectedNumber() > 0:
        veh_dis = get_vehicles_around_junction(junction_id, radius, incoming_edge_ids,ignore_veh_ids)
        if veh_dis:
            pltoons = group_vehicles(veh_dis)
            conflict_platoons,ignore_veh_ids =  get_conflict_platoons(pltoons,junction_id,ignore_veh_ids)
            a =1

        traci.simulationStep()
        step += 1

    traci.close()
    sys.stdout.flush()

def start_sumo():

    if 'SUMO_HOME' in os.environ:
        tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
        sys.path.append(tools)
    else:
        sys.exit("please declare environment variable 'SUMO_HOME'")

    show_gui = True

    if not show_gui:
        sumoBinary = checkBinary('sumo')
    else:
        sumoBinary = checkBinary('sumo-gui')

    sumo_cfg_file = "./sim/exa.sumocfg"

    traci.start([sumoBinary, "-c", sumo_cfg_file])

if __name__ == '__main__':
    phrase_network("./sim/intersection.net.xml")
    start_sumo()
    run()
