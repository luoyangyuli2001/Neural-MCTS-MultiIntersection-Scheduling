from src.config import INVALID,INTER_SLOT_GAP
import math


class Platoon:

    def __init__(self, id, start, veh_num, lane_id, speed,inter_slot_gap):
        # self.slot_size = 6
        self.id = id
        self.veh_num = veh_num
        self.length = self.veh_num*5+(self.veh_num-1)*inter_slot_gap
        # self.length = self.veh_num*8
        self.start = start
        self.lane_id = lane_id
        self.speed = speed
        self.next = None
        self.pre = None

    def cacl_Distance(self, p1, p2):
        return math.sqrt(((p1[0] - p2[0]) ** 2) + ((p1[1] - p2[1]) ** 2))
    
    def calc_board_v2(self, b_list, collisionRoute,collisionAreas):
        col = []
       
        for i in range(0, len(b_list)):
            col.append([INVALID, INVALID])

        route = collisionRoute[self.lane_id]
        for ca in route:


            ca_enter_dis = collisionAreas[self.lane_id][ca][0]
            dis1 = ca_enter_dis + self.start
            # dis1 = ca_enter_dis 
            ca_ent_time = round(dis1 / self.speed, 2)

            ca_exit_dis = collisionAreas[self.lane_id][ca][1]
            dis2 = ca_exit_dis+ self.length+ self.start
            ca_ext_time = round(dis2 / self.speed, 2)

            ca_ind = b_list.index(ca)
            # col[ca_ind][0] = self.speed
            # col[ca_ind][1] = ca_ent_time
            # col[ca_ind][2] = ca_ext_time
                       
            col[ca_ind][0] = ca_ent_time
            col[ca_ind][1] = ca_ext_time

        return col
    
    # def calc_board(self, b_list, collisionRoute, collisionPoints, intersection_entrance,collisionAreas):
    #     col = []
    #     ent_loc = intersection_entrance[self.lane_id]
    #     for i in range(0, len(b_list)):
    #         col.append([INVALID, INVALID])

    #     route = collisionRoute[self.lane_id]
    #     for ca in route:
    #         ca_loc = collisionPoints[ca]
    #         dis = self.cacl_Distance(ent_loc, ca_loc) + self.start
    #         dis1 = dis - R
    #         ca_ent_time = round(dis1 / self.speed, 2)
    #         dis2 = dis + R + self.length
    #         ca_ext_time = round(dis2 / self.speed, 2)
    #         ca_ind = b_list.index(ca)
    #         # col[ca_ind][0] = self.speed
    #         # col[ca_ind][1] = ca_ent_time
    #         # col[ca_ind][2] = ca_ext_time
                       
    #         col[ca_ind][0] = ca_ent_time
    #         col[ca_ind][1] = ca_ext_time

    #     return col

    def get_id(self):
        return self.id

    def get_speed(self):
        return self.speed

    def get_lane_id(self):
        return self.lane_id

    def get_length(self):
        return self.length

    def get_next_platoon(self):
        return self.next

    def get_next_platoon(self):
        return self.next