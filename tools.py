import math
import numpy as np
import traci
from shapely.geometry import MultiPolygon, Polygon, LineString
from src.config import PARENT_ROOT
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

logdir = PARENT_ROOT + "runs/eval/" + datetime.now().strftime("%Y%m%d-%H%M%S")
writer = SummaryWriter(logdir)

class Tools:
    def __init__(self):
        pass

    def calc_distance_2D(self, start, end):
        # distance = traci.simulation.getDistance2D(start[0], start[1], end[0], end[1], isGeo=False, isDriving=False)
        distance = math.sqrt((start[0] - end[0]) ** 2 + (start[1] - end[1]) ** 2)
        return distance

    def dict_slice(self, adict, start, end):
        keys = adict.keys()
        dict_slice = {}
        for k in list(keys)[start:end]:
            dict_slice[k] = adict[k]

        return dict_slice

    # clockwise degree to North [0,360]
    def angle_to_north(self, cur_loc, next_loc):
        angle = math.atan2((next_loc[0] - cur_loc[0]), (next_loc[1] - cur_loc[1]))
        theta = angle * (180 / math.pi)
        if theta < 0:
            return 360 + theta
        return theta

    def get_vehicle_vertex(self, w, h, cur, angle):
        # get vehicle central pos
        dd = h / 2
        angle = 180 - (360 - angle)
        cen_x = np.around(cur[0] + dd * (math.sin(math.radians(angle))), decimals=5)
        cen_y = np.around(cur[1] + dd * (math.cos(math.radians(angle))), decimals=5)

        theta = math.radians(angle)
        a_x = np.around(cen_x + w / 2 * math.cos(theta) - h / 2 * math.sin(theta), decimals=5)
        a_y = np.around(cen_y - w / 2 * math.sin(theta) - h / 2 * math.cos(theta), decimals=5)

        b_x = np.around(cen_x - w / 2 * math.cos(theta) - h / 2 * math.sin(theta), decimals=5)
        b_y = np.around(cen_y + w / 2 * math.sin(theta) - h / 2 * math.cos(theta), decimals=5)

        c_x = np.around(cen_x - w / 2 * math.cos(theta) + h / 2 * math.sin(theta), decimals=5)
        c_y = np.around(cen_y + w / 2 * math.sin(theta) + h / 2 * math.cos(theta), decimals=5)

        d_x = np.around(cen_x + w / 2 * math.cos(theta) + h / 2 * math.sin(theta), decimals=5)
        d_y = np.around(cen_y - w / 2 * math.sin(theta) + h / 2 * math.cos(theta), decimals=5)

        return (a_x, a_y), (b_x, b_y), (c_x, c_y), (d_x, d_y)

    def vehicle_overlap(self):
        pass

    def caliber_location(self, waypoint_list, next, cur):
        prev = waypoint_list[waypoint_list.index(next)-1]
        prev_x, prev_y = prev
        next_x, next_y = next
        cur_x,cur_y = cur
        if next_y - prev_y == 0 or next_x - prev_x == 0:
            return cur
        else:
            K = (next_y - prev_y) / (next_x - prev_x)
            B = prev_y - K * prev_x
            cur_y = K*cur_x+B
            return (cur_x, cur_y)
