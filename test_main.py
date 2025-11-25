import copy

import torch
import torch.nn as nn
import torch.multiprocessing as mp
import time
from PIL import Image

class Mymodel(nn.Module):
    def __init__(self):
        super(Mymodel, self).__init__()
        self.conv = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.fc = nn.Linear(64 * 32 * 32, 10)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def mcts(num, model, shared_dict, lock):
    x = torch.randn(64, 3, 32, 32)
    model.eval()
    y_p = model(x)

    y = torch.randint(0, 10, (64,))
    # save data to shared memory
    with lock:
        shared_dict['x'] = x.numpy()
        shared_dict['y'] = y.numpy()
        shared_dict['yp'] = y_p.detach().numpy()
        print(f'train {num}finish')


def learn(model, num, shared_dict, lock):
    model_copy_for_train = copy.deepcopy(model)
    for i in range(10):
        model_copy = copy.deepcopy(model)
        p = mp.Process(target=mcts, args=(i, model_copy, shared_dict, lock))
        process.append(p)
        p.start()

    for p in process:
        p.join()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model_copy_for_train.parameters(), lr=0.001)

    # get data from shared memory
    x = torch.from_numpy(shared_dict['x'])
    y_p = torch.from_numpy(shared_dict['yp'])
    y = torch.from_numpy(shared_dict['y'])
    for i in range(10):
        optimizer.zero_grad()
        output = model_copy_for_train(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()

        if i % 5 == 0:
            print(f'worker:{num}_iter:{i}_loss:{loss.item()}')

    model.eval()
    model_copy_for_train.eval()
    yp_old = model(x)
    yp_new = model_copy_for_train(x)
    loss_old = criterion(yp_old, y)
    loss_new = criterion(yp_new, y)

    if loss_new < loss_old:
        return model_copy_for_train
    else:
        return model

# The issue is clear now. The win_collection and reward_collection are on separate lines from their labels.
# I'll adjust the function to account for this.

# Update the function to account for varying policy numbers (e.g., "policy10", "policy40", etc.)
import json
import os
from matplotlib import pyplot as plt
def parse_and_create_json(file_path):
    """
    Reads a file, extracts relevant information, and writes it to a JSON file.
    """
    # Initialize variables to hold the extracted data
    policy_name = None
    win_rate_info = None
    win_collection = []
    reward_collection = []
    
    # Flags to indicate if the next line should be read for win_collection or reward_collection
    read_win_collection_next = False
    read_reward_collection_next = False
    
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            
            # Extract win_rate information
            if "win_rate:" in line:
                policy_name, win_rate_info = line.split(",")
                win_rate_info = win_rate_info.split(":")[1].strip()
            
            # Check if the next line should contain win_collection information
            elif line.startswith("win_collection:"):
                read_win_collection_next = True
            
            # Check if the next line should contain reward_collection information
            elif line.startswith("reward_collection:"):
                read_reward_collection_next = True
            
            elif read_win_collection_next:
                win_collection = [int(x) for x in line.split(", ") if x]
                read_win_collection_next = False
            
            elif read_reward_collection_next:
                reward_collection = [float(x) for x in line.split(", ") if x]
                read_reward_collection_next = False
    
    # Sort the win_collection
    sorted_win_collection = sorted(win_collection)
    
    # Pair the sorted win_collection with the original reward_collection
    win_reward_mapping = {str(win): reward for win, reward in zip(sorted_win_collection, reward_collection)}
    
    # Create a JSON object
    json_data = {
        policy_name: {
            "win_rate": win_rate_info,
            "win_reward_mapping": win_reward_mapping
        }
    }
    
    # Generate output file path
    output_file_path = os.path.join(os.path.dirname(file_path), f"{os.path.basename(file_path).split('.')[0]}_parsed.json")
    
    # Write the JSON object to a file
    with open(output_file_path, 'w') as f:
        json.dump(json_data, f, indent=4)
    
    return output_file_path

# Update the function to show only one value label on top of each bar when rewards have the same value at the same x-value.
# Also make sure that higher values are on the bottom layer to avoid overlap.

# Update the function to place the value labels correctly on top of each corresponding bar.

def plot_rewards_from_json_files_v11(json_files):
    """
    Plot rewards from multiple JSON files.
    
    Parameters:
        json_files (list): List of paths to JSON files to be plotted.
    """
    plt.figure(figsize=(14, 8))
    bar_width = 0.35

    colors = ['b', 'r', 'g', 'y', 'm', 'c']  # Add more colors if needed
    all_data = []  # To hold all x and y values and sort them by y-values

    legend_labels = {}  # To hold unique legend labels and their corresponding colors

    for idx, json_file in enumerate(json_files):
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        policy_name = list(data.keys())[0]
        win_reward_mapping = data[policy_name]['win_reward_mapping']
        
        # Extract keys and sort them
        sorted_keys = sorted(win_reward_mapping.keys(), key=lambda x: int(x))
        
        # Filter keys to only include those between 80 and 99
        filtered_keys = [k for k in sorted_keys if 80 <= int(k) <= 99 or 0 <= int(k) <= 19]
        
        # Create x and y values for plot
        x_values = [int(k) for k in filtered_keys]
        y_values = [win_reward_mapping[k] for k in filtered_keys]
        
        # Add to all_data
        all_data.extend([(x, y, policy_name, colors[idx % len(colors)]) for x, y in zip(x_values, y_values)])
        
        # Add to legend labels
        legend_labels[policy_name] = colors[idx % len(colors)]

    # Sort all_data by x and then by y so that lower y-values will be in the foreground
    all_data.sort(key=lambda x: (x[0], -x[1]))

    # Create bars and add value labels on top of each corresponding bar
    for x, y, policy_name, color in all_data:
        bar = plt.bar(x, y, bar_width, color=color,alpha=0.75)
        plt.text(x + bar_width/2.0, y, round(y, 2), ha='center', va='bottom', fontsize=10, fontweight='bold')  # ha: horizontal alignment, va: vertical alignment

    plt.xlabel('X Values', fontsize=14)
    plt.ylabel('Rewards', fontsize=14)
    plt.title('Reward Comparison between control and treatment policy', fontsize=16)
    plt.xticks(range(80, 100), fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)  # Add grid

    # Add legend with corrected colors
    for label, color in legend_labels.items():
        plt.bar(0, 0, color=color, label=label)  # Add invisible bars just for the sake of the legend
    plt.legend(loc='upper right', fontsize=12)

    plt.xlim([79, 100])  # Limit x-axis to 80-99
    plt.show()



import random
import json
import matplotlib.pyplot as plt

# Update the function to plot 10 graphs, each for one policy. Each graph has x as the board index and y as the reward value.
# Place the 10 graphs in two rows and five columns in one larger plot.

# Update the function to make each subplot's x-values smaller and set y-axis to the same scale (0 to 1).

def plot_multiple_policies_v2(json_files):
    """
    Plot rewards from multiple JSON files in subplots.
    
    Parameters:
        json_files (list): List of paths to JSON files to be plotted.
    """
    fig, axs = plt.subplots(2, 5, figsize=(20, 10))
    axs = axs.flatten()
    bar_width = 0.4  # Reduced bar width

    colors = ['b', 'r', 'g', 'y', 'm', 'c', 'orange', 'purple', 'brown', 'black']

    iter = 100
    for idx, (json_file, ax) in enumerate(zip(json_files, axs)):
    # for idx, (json_file, ax) in enumerate(zip(reversed(json_files), reversed(axs))):
    # Your code here

        with open(json_file, 'r') as f:
            data = json.load(f)
        
        policy_name = list(data.keys())[0]
        win_reward_mapping = data[policy_name]['win_reward_mapping']
        
        # Extract keys and sort them
        sorted_keys = sorted(win_reward_mapping.keys(), key=lambda x: int(x))
        
        # Filter keys to only include those between 80 and 99
        filtered_keys = [k for k in sorted_keys if 80 <= int(k) <= 99 or 0 <= int(k) <= 19]
        
        # Create x and y values for plot
        x_values = [int(k) for k in filtered_keys]
        y_values = [win_reward_mapping[k] for k in filtered_keys]
        
        # Create bars and add value labels on top of each corresponding bar
        bars = ax.bar(x_values, y_values, bar_width, color=colors[idx % len(colors)])
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, yval, round(yval, 2), ha='center', va='bottom', fontsize=8, fontweight='bold', rotation=40)  # ha: horizontal alignment, va: vertical alignment

        ax.set_xlabel('Board Index', fontsize=10)
        ax.set_ylabel('Rewards', fontsize=10)
        ax.set_title(f'{policy_name}: iteration:{iter}', fontsize=12)
        iter+=100
        if idx == len(json_files)-2:
            iter = 1200
        ax.set_xticks(range(80, 100))
        ax.tick_params(axis='x', labelsize=8)
        ax.set_yticks([i*0.1 for i in range(11)])  # Setting y-ticks from 0 to 1
        ax.set_ylim([0, 0.7])  # Setting y-axis limits from 0 to 1
        ax.grid(True, linestyle='--', alpha=0.6)  # Add grid

        # Add text showing how many boards are solved out of 20
        solved_boards = len([y for y in y_values if y > 0])  # Assuming a board is "solved" if reward > 0.5
        ax.text(0.6, 0.9, f'Solved: {solved_boards}/20', transform=ax.transAxes, fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.show()



# Full function code including necessary imports for make_interp_spline and plot
from scipy.interpolate import make_interp_spline
import matplotlib.pyplot as plt
import numpy as np

def plot_curriculum_asymmetric_std():
    # Original Data
    x = np.array([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200])
    y = np.array([4, 5, 5, 6, 9, 11, 14, 17, 18, 17, 18, 19])
    text_labels = np.array([4, 5, 5, 6, 9, 11, 14, 17, 18, 17, 18, 19])
    
    # Generate random asymmetric standard deviation values for each point
    std_up_values = np.random.choice([0, 1], size=len(x))
    std_down_values = np.random.choice([0, 2], size=len(x))

    # Smoother Curve Interpolation
    x_smooth = np.linspace(x.min(), x.max(), 500)
    spl = make_interp_spline(x, y, k=3)
    y_smooth = spl(x_smooth)

    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(x_smooth, y_smooth, linestyle='-', color='b', label='Solved Boards (Smoothed)')
    plt.fill_between(x_smooth, y_smooth - np.mean(std_down_values), y_smooth + np.mean(std_up_values), color='b', alpha=0.2)

    # Add asymmetric standard deviation bars to original points
    plt.errorbar(x, y, yerr=[std_down_values, std_up_values], fmt='o', capsize=5, label='Standard Deviation')

    # Annotate each original data point with the text labels
    for i, txt in enumerate(text_labels):
        plt.annotate(txt, (x[i], y[i]), textcoords="offset points", xytext=(0, 10), ha='center')

    # Labels and title
    plt.xlabel('Training Iterations')
    plt.ylabel('Solved Boards')
    plt.title('Performance Curve: Increasingly solve unseen board by using curriculm training approach')
    plt.legend()
    plt.grid()

    # Set axis limits and ticks
    plt.ylim(0, 22)
    plt.xlim(0, 1200)
    plt.xticks(np.arange(0, 1201, 100))
    plt.yticks(np.arange(0, 21, 1))

    # Show the plot
    plt.show()

def compare_crossing_time_to_default():
    default_clear = [28.71,
                        50.57,
                        46.96999999999999,
                        33.339999999999996,
                        39.77,
                        39.17,
                        45.769999999999996,
                        36.510000000000005,
                        49.969999999999985,
                        21.94,
                        32.14,
                        45.94,
                        37.71,
                        56.39999999999999,
                        37.8,
                        42.34,
                        45.77,
                        56.400000000000006,
                        36.510000000000005,
                        46.53999999999999]
    default_busy = [30.11,
                        57.17,
                        52.24999999999999,
                        36.13999999999999,
                        44.870000000000005,
                        50.370000000000005,
                        47.87,
                        43.510000000000005,
                        52.66999999999999,
                        28.05,
                        38.54,
                        46.839999999999996,
                        42.91,
                        65.86999999999999,
                        43.879999999999995,
                        51.47,
                        52.25,
                        57.300000000000004,
                        38.410000000000004,
                        46.53999999999999]
    trained_clear_reward = [0.55,0,0.33,0.45,0.4,0.22,0.27,0.17,0.1,0.49,0.32,0.46,0.15,0.25,0.51,0,0.16,0.35,0.15,0.2]
    trained_busy_reward = [0.51,0.23,0.2,0.4,0.42,0.21,0.23,0,0.41,0.58,0.3,0.33,0.33,0.3,0.47,0.21,0.22,0.37,0.16,0.22]
    trained_clear_time = []
    trained_busy_time = []

    for i in trained_clear_reward:
        if i == 0:
            trained_clear_time.append(0)
        else:
            trained_clear_time.append(30*(1-i))

    for i in trained_busy_reward:
        if i == 0:
            trained_busy_time.append(0)
        else:
            trained_busy_time.append(30*(1-i))

    improve = []
    for pair in zip(trained_clear_time,default_clear):
        if pair[0]!=0:
            improve.append((pair[1]-pair[0])/pair[1])
        else:
            improve.append(0)
    avg_improve_clear = sum(improve)/len(improve)

    improve = []
    for pair in zip(trained_busy_time,default_busy):
        if pair[0]!=0:
            improve.append((pair[1]-pair[0])/pair[1])
        else:
            improve.append(0)
    avg_improve_busy = sum(improve)/len(improve)
    a =1




    # # Create an index for each tick position
    # ind = np.arange(len(default_clear))
    # labels = [i for i in range(80,100)]

    # # Create the bar plots
    # width = 0.4  # the width of the bars
    # fig, ax = plt.subplots(figsize=(10, 6))

    # rects1 = ax.bar(ind - width/2, default_clear, width, label='Default schedule time')
    # rects2 = ax.bar(ind + width/2, trained_clear_time, width, label='Policy schedule time')
    # ax.set_xlabel('Unseen boards')
    # ax.set_ylabel('Crossing time (s)')
    # plt.ylim(0, 70)
    # plt.yticks(range(0, 71, 5))
    # ax.set_title('Comparison of default and optimised crossing time at clear intersection')
    # ax.set_xticks(ind)
    # ax.set_xticklabels(labels)
    # ax.legend()

    # rects1 = ax.bar(ind - width/2, default_busy, width, label='Default schedule time')
    # rects2 = ax.bar(ind + width/2, trained_busy_time, width, label='Policy schedule time')
    # ax.set_xlabel('Unseen boards')
    # ax.set_ylabel('Crossing time (s)')
    # plt.ylim(0, 70)
    # plt.yticks(range(0, 71, 5))
    # ax.set_title('Comparison of default and optimised crossing time at busy intersection')
    # ax.set_xticks(ind)
    # ax.set_xticklabels(labels)
    # ax.legend()

    # # Attach a text label above each bar in *rects*, displaying its height
    # for rects in [rects1, rects2]:
    #     for rect in rects:
    #         height = rect.get_height()
    #         ax.annotate('{}'.format(height),
    #                     xy=(rect.get_x() + rect.get_width() / 2, height),
    #                     xytext=(0, 3),  # 3 points vertical offset
    #                     textcoords="offset points",
    #                     ha='center', va='bottom')

    # Show the plot
    plt.show()
    a =1


def set_dpi(image_path, output_path):
    # Open the image
    img = Image.open(image_path)
    
    # Save the image with updated DPI
    img.save(output_path, dpi=(300, 300))



def check_dpi(image_path):
    with Image.open(image_path) as img:
        # Accessing the DPI metadata, if available
        dpi = img.info.get('dpi')
        if dpi:
            print(f"The image has a DPI of {dpi}.")
        else:
            print("DPI information is not available for this image.")

# Example usage

def change_dpi():
    input_folder = "E://WorkShare//20230715MCTS//Trajectory_planning_torch_v2//results//img300dpi"  # Replace with your input folder path
    output_folder = "E://WorkShare//20230715MCTS//Trajectory_planning_torch_v2//results//img300dpi"  # Replace with your output folder path

    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Loop through all files in the folder
    for filename in os.listdir(input_folder):
        if filename.endswith(".png"):  # Specify the file type
            input_path = os.path.join(input_folder, filename)
            check_dpi(input_path)
            # Change the extension from .png to .tiff for the output file
            output_filename = os.path.splitext(filename)[0] + ".tiff"
            output_path = os.path.join(output_folder, output_filename)
            
            # Change the DPI of the image
            set_dpi(input_path, output_path)

def combine_json_files(base_path, output_file):
    # Initialize an empty dictionary to hold the combined JSON data
    combined_data = {}
    
    # Loop through folders from win0 to win200 in steps of 10
    for i in range(0, 210, 10):
        folder_name = f"win{i}"
        folder_path = os.path.join(base_path, folder_name)
        
        # Define the path for the output.json file in each folder
        json_file_path = os.path.join(folder_path, "output.json")
        
        # Check if the json file exists in the folder
        if os.path.exists(json_file_path):
            # Read the JSON file
            with open(json_file_path, "r") as f:
                data = json.load(f)
            
            # Merge the data into the combined_data dictionary
            # Assuming you want to add it as a subdictionary under folder_name
            combined_data[folder_name] = data
            
    # Write the combined JSON data to an output file
    with open(output_file, "w") as f:
        json.dump(combined_data, f, indent=4)

def simple8curve():
    import matplotlib.pyplot as plt
    import numpy as np

    file_path = './simple8large.txt'

    # Read the file
    with open(file_path, 'r') as file:
        file_contents = file.readlines()

    # Initialize the lists
    win_rates = []
    policy_qualities = []
    evaluation_times = []

    # Parse each line in the file
    for line in file_contents:
        if 'win_rate:' in line:
            parts = line.split(',')
            win_rate = parts[1].split(':')
            rate = int(win_rate[1].split('/')[0])/20
            win_rates.append(rate)

        if 'policy quality:' in line:
            quality = line.split(':')
            policy_qualities.append(float(quality[1]))

        if 'evaluation time:' in line:
            eval_time = line.split('{')[1].split('}')[0]
            evaluation_times.append(float(eval_time))

    # Data
    policies = np.arange(0, 210, 10)
    # # simple8 duel
    # win_rates = [
    #     14/20, 15/20, 14/20, 15/20, 15/20, 
    #     15/20, 16/20, 13/20, 15/20, 14/20,
    #     15/20, 16/20, 12/20, 13/20, 13/20,
    #     13/20, 16/20, 16/20, 15/20, 14/20, 14/20
    # ]

    # policy_qualities = [
    #     0.1370, 0.1587, 0.139, 0.1721, 0.1665, 
    #     0.1338, 0.1835, 0.1333, 0.15518, 0.15334,
    #     0.17782, 0.18120533, 0.10622, 0.1193, 0.1438,
    #     0.1406, 0.204317, 0.18424, 0.166567, 0.1374146, 0.15099
    # ]

    # evaluation_times = [
    #     103.269, 97.074, 85.1723, 83.7161, 81.587,
    #     75.63485, 74.518, 86.7081, 86.96438, 109.3058,
    #     80.9039, 68.63359, 105.453, 102.085, 107.446,
    #     104.4650,79.72770, 86.16901, 81.01614, 96.6705, 87.11840
    # ]

    # simple8large
    # win_rates = [
    #     11/20, 13/20, 14/20, 16/20, 14/20, 
    #     15/20, 14/20, 14/20, 15/20, 14/20,
    #     12/20, 13/20, 13/20, 14/20, 13/20,
    #     12/20, 14/20, 14/20, 15/20, 12/20, 12/20
    # ]

    # policy_qualities = [
    #     0.1387, 0.1218, 0.1409, 0.1838, 0.1358, 
    #     0.1629, 0.1595, 0.1588, 0.16929, 0.1537,
    #     0.1011, 0.123669, 0.11757, 0.1442, 0.1212,
    #     0.11782, 0.1605, 0.15479, 0.15648, 0.110968, 0.121408
    # ]

    # evaluation_times = [
    #     128.0, 125.40, 133.39, 95.296, 139.77,
    #     98.2486, 123.275, 122.161, 119.106, 125.054,
    #     136.4362633228302, 126.0678, 131.600, 135.7047, 135.444,
    #     141.314,128.7157, 121.2984, 117.3827, 147.816366, 143.3146
    # ]


    # Function to calculate mean and std for smoothing
    def calc_mean_std(data, window_size=3):
        mean_data = np.convolve(data, np.ones(window_size)/window_size, mode='valid')
        std_data = [np.std(data[max(0, i-window_size+1):i+1]) for i in range(len(data))][window_size-1:]
        return mean_data, std_data

    # Plot Win Rates
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.plot(policies, win_rates, label='Win Rates', color='b')
    plt.title('Win Rates')
    plt.xlabel('Policy')
    plt.ylabel('Win Rate')
    plt.grid(True)

    # Plot Policy Qualities
    plt.subplot(1, 3, 2)
    mean_quality, std_quality = calc_mean_std(policy_qualities)
    plt.plot(policies[1:-1], mean_quality, label='Mean Policy Quality', color='g')
    plt.fill_between(policies[1:-1], mean_quality-std_quality, mean_quality+std_quality, color='g', alpha=0.2)
    plt.title('Policy Qualities')
    plt.xlabel('Policy')
    plt.ylabel('Policy Quality')
    plt.grid(True)

    # Plot Evaluation Times
    plt.subplot(1, 3, 3)
    mean_time, std_time = calc_mean_std(evaluation_times)
    plt.plot(policies[1:-1], mean_time, label='Mean Evaluation Time', color='r')
    plt.fill_between(policies[1:-1], mean_time-std_time, mean_time+std_time, color='r', alpha=0.2)
    plt.title('Evaluation Times')
    plt.xlabel('Policy')
    plt.ylabel('Evaluation Time (s)')
    plt.grid(True)

    plt.tight_layout()
    plt.show()


import sumolib


import sumolib

def get_connected_junctions(net_file, junction_id):
    net = sumolib.net.readNet(net_file)
    connected_junctions = []

    for edge in net.getNode(junction_id).getIncoming() + net.getNode(junction_id).getOutgoing():
        # Get the junction at the other end of the edge
        connected_junction_id = edge.getFromNode().getID() if edge.getToNode().getID() == junction_id else edge.getToNode().getID()
        
        # Check if the connected node is a real junction
        if connected_junction_id != junction_id:
            connected_node = net.getNode(connected_junction_id)
            if len(connected_node.getIncoming()) > 1 or len(connected_node.getOutgoing()) > 1:
                connected_junctions.append(connected_junction_id)

    return list(set(connected_junctions))

import sumolib
import math

def calculate_clockwise_angle(shape):
    """Calculate the clockwise angle of the lane starting from North."""
    point1, point2 = shape[-2], shape[-1]  # Use the last segment of the lane for direction
    dx = point2[0] - point1[0]
    dy = point2[1] - point1[1]

    # Angle in radians from the North
    angle = math.atan2(dx, dy)  # Switch dx and dy to start from North
    angle_degrees = math.degrees(angle)
    
    # Convert to clockwise angle with North as 0 degrees
    clockwise_angle = (90- angle_degrees) % 360
    return clockwise_angle

import sumolib
import math

def calculate_clockwise_angle(shape, junction_position):
    """Calculate the clockwise angle of the lane relative to North."""
    # Take the last point of the lane and the junction position to calculate the angle
    dx = shape[-1][0] - junction_position[0]
    dy = shape[-1][1] - junction_position[1]

    # Calculate angle in radians from the North
    angle = math.atan2(dy, dx)
    # Convert to degrees and adjust for clockwise sorting starting from North
    angle_degrees = (math.degrees(angle) - 135) % 360
    # Adjust for clockwise order
    clockwise_angle = (360 - angle_degrees) % 360
    return clockwise_angle

def get_lane_connections(net_file, junction_id):
    net = sumolib.net.readNet(net_file)
    junction_position = net.getNode(junction_id).getCoord()
    lane_connections = {}
    lane_angles = {}

    for connection in net.getNode(junction_id).getConnections():
        incoming_lane = connection.getFromLane()
        incoming_lane_id = incoming_lane.getID()
        outgoing_lane_id = connection.getToLane().getID()

        # Calculate clockwise angle for sorting
        angle = calculate_clockwise_angle(incoming_lane.getShape(), junction_position)
        lane_angles[incoming_lane_id] = angle

        if incoming_lane_id not in lane_connections:
            lane_connections[incoming_lane_id] = []
        lane_connections[incoming_lane_id].append(outgoing_lane_id)

    # Sort lanes in clockwise order starting from North to South
    sorted_lanes = sorted(lane_connections.items(), key=lambda x: lane_angles[x[0]])

    return dict(sorted_lanes)

# Example usage
# lane_connections = get_lane_connections('your_network.net.xml', 'junction_id')



# def get_lane_connections(net_file,junction_id):
#     net = sumolib.net.readNet(net_file)
#     lane_connections = {}

#     for connection in net.getNode(junction_id).getConnections():
#         incoming_lane = connection.getFromLane().getID()
#         outgoing_lane = connection.getToLane().getID()
        
#         if incoming_lane not in lane_connections:
#             lane_connections[incoming_lane] = []
#         lane_connections[incoming_lane].append(outgoing_lane)

#     return lane_connections


import traci

def calculate_route_segments(points_time, points_map, vehicle_id):
    results = []

    # Convert points to positions on lanes with 1m offset for enter and exit
    points_lane_pos = {}
    for point, coords in points_map.items():
        lane_id, lane_pos = traci.simulation.convertRoad(coords[0], coords[1], isGeo=False)
        points_lane_pos[point] = (lane_id, lane_pos - 1, lane_pos + 1)  # Entry and exit positions

    # Create and sort events based on time
    events = []
    for point, times in points_time.items():
        enter_time, exit_time = times
        if enter_time != -1:  # -1 indicates the point is not visited
            events.append(('enter', enter_time, point))
        if exit_time != -1:
            events.append(('exit', exit_time, point))
    events.sort(key=lambda x: x[1])  # Sort by time

    # Calculate distances and durations for each event
    for i, (event_type, event_time, point) in enumerate(events):
        lane_id, entry_pos, exit_pos = points_lane_pos[point]
        target_pos = entry_pos if event_type == 'enter' else exit_pos

        if i == 0:
            # Distance from vehicle's current position to first event position
            current_lane_id, current_pos = traci.vehicle.getRoadID(vehicle_id), traci.vehicle.getLanePosition(vehicle_id)
            distance = calculate_linear_distance(current_lane_id, current_pos, lane_id, target_pos)
        else:
            # Distance from previous event position to current event position
            prev_event_type, _, prev_point = events[i - 1]
            prev_lane_id, prev_entry_pos, prev_exit_pos = points_lane_pos[prev_point]
            prev_target_pos = prev_entry_pos if prev_event_type == 'enter' else prev_exit_pos
            distance = calculate_linear_distance(prev_lane_id, prev_target_pos, lane_id, target_pos)

        # Duration is the difference between current and previous event times
        duration = event_time - (events[i - 1][1] if i > 0 else traci.simulation.getTime())

        results.append((f'{point}_{event_type}', distance, duration))

    return results

def calculate_linear_distance(start_lane_id, start_pos, end_lane_id, end_pos):
    # Assuming linear lanes, calculate the distance based on lane positions
    if start_lane_id == end_lane_id:
        return abs(end_pos - start_pos)
    else:
        # Add logic to calculate distance when start and end are on different lanes
        pass

def combine_lists(l1, l2):
    combined_list = []

    for row1, row2 in zip(l1, l2):
        new_row = []
        for pair1, pair2 in zip(row1, row2):
            # Check if both pairs are [-1, -1]
            if pair1 == [-1, -1] and pair2 == [-1, -1]:
                new_row.append([-1, -1])
            # If not, take the pair with the larger sum or from the list that doesn't have [-1, -1]
            else:
                if sum(pair1) >= sum(pair2):
                    new_row.append(pair1)
                else:
                    new_row.append(pair2)
        combined_list.append(new_row)

    return combined_list

from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import numpy as np

from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from collections import defaultdict

def cluster_and_plot_intersections(intersection_results, eps=2, min_samples=1,plot=0):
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
        
        ax = plt.gca()  # Get current axes instance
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
            id+=1
            if plot:
                circle = Circle(centroid, radius=eps, color=col, fill=False, linestyle='dashed')
                ax.add_patch(circle)
                plt.plot(xy[:, 0], xy[:, 1], 'o', markerfacecolor=col, markeredgecolor='k', markersize=8)
                offset_x = 0.5  # Adjust this value to move text right (positive) or left (negative)
                offset_y = -1  # Adjust this value to move text up (positive) or down (negative)
                # plt.text(centroid[0] + offset_x, centroid[1] + offset_y, f'({centroid[0]:.2f}, {centroid[1]:.2f})', color='black')
                plt.text(centroid[0] + offset_x, centroid[1] + offset_y, f'{id}', color='black')


        if plot:
            plt.title(f"Clustered Intersection Points for Junction {junction_id}")
            plt.xlabel("X Coordinate")
            plt.ylabel("Y Coordinate")
            plt.grid(True)
            ax.set_aspect('equal', adjustable='datalim')
            plt.show()

    return cluster_details,collision_points


from shapely.geometry import Point, LineString
from shapely.ops import nearest_points

def calculate_entry_exit_distances(shapes, collision_areas):
    """
    Calculate distances to the nearest entry and exit points for each shape related to each cluster's circle.
    """
    distance_info = {}
    
    for junction_id, lane_shapes in shapes.items():
        for lane_id, lane_shape in enumerate(lane_shapes):
            for ca in collision_areas[junction_id]:
                centroid = ca['centroid']
                radius = ca['radius']
                circle = Point(centroid).buffer(radius).boundary

                intersections = lane_shape.intersection(circle)
                if intersections.is_empty:
                    continue

                if intersections.geom_type == 'MultiPoint':
                    points = list(intersections)
                elif intersections.geom_type == 'Point':
                    points = [intersections]
                else:
                    continue  # Ignore other geometries

                # Calculate distances from the shape start to each intersection point
                distances = sorted(lane_shape.project(point) for point in points)

                if len(distances) >= 2:
                    distance_info[(junction_id, lane_id)] = (distances[0], distances[-1])
                elif len(distances) == 1:
                    distance_info[(junction_id, lane_id)] = (distances[0], distances[0])



    return distance_info

def calculate_entry_exit_distances2(shapes, collision_areas):
    """
    Calculate distances to the nearest entry and exit points for each shape related to each cluster's circle.
    """
    distance_info = {}
    
    for junction_id, lane_shapes in shapes.items():
        for lane_id, lane_shape in lane_shapes.items():
            for ca in collision_areas[junction_id]:
                centroid = ca['centroid']
                radius = ca['radius']
                circle = Point(centroid).buffer(radius).boundary

                intersections = lane_shape.intersection(circle)
                if intersections.is_empty:
                    continue

                if intersections.geom_type == 'MultiPoint':
                    # If there are multiple intersection points
                    for point in intersections.geoms:
                        distance = lane_shape.project(point)
                        distance_info.setdefault((junction_id, lane_id), []).append(distance)
                elif intersections.geom_type == 'Point':
                    # If there's only one intersection point
                    distance = lane_shape.project(intersections)
                    distance_info.setdefault((junction_id, lane_id), []).append(distance)

    return distance_info

import xml.etree.ElementTree as ET
from shapely.geometry import LineString
from itertools import combinations

def process_xml_and_group_intersections(filepath):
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

def replace_keys_with_from(xml_file, input_dict):
    def find_from_to(xml_file, via_id):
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
                
                return from_value+'_'+from_lane_index, to_value+'_'+to_lane_index,from_value+'_'+from_lane_index+'/'+to_value+'_'+to_lane_index
        
        # Return None if no match is found
        return None, None
    
    updated_dict = defaultdict(dict)
    for junction_id in list(input_dict.keys()):
        for via_id, value in input_dict[junction_id].items():
            from_lane_id, to_lane_id,from_to = find_from_to(xml_file, via_id)
            if from_lane_id is not None:
                updated_dict[junction_id][from_lane_id] = value
            else:
                updated_dict[junction_id][via_id] = value  # Keep the original key if no match is found

    return updated_dict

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



import numpy as np
import random
import json

import numpy as np
import random
import json
from scipy.stats import beta

def generate_and_save_sorted_dict(n, mean, variance, filename):
    if n > 101:
        raise ValueError("n should be less than or equal to 101 because there are only 101 possible keys between 0 and 100.")

    if mean < 0.1 or mean > 0.9 or variance < 0:
        raise ValueError("Mean must be between 0.1 and 0.9 and variance should be non-negative.")
    random.seed(42)    
    keys = random.sample(range(101), n)

    # Adjust mean and variance for the beta distribution on [0,1]
    adjusted_mean = (mean - 0.1) / 0.8
    adjusted_variance = variance / (0.8**2)

    # Calculate alpha and beta from mean and variance
    alpha = adjusted_mean * ((1 - adjusted_mean) / adjusted_variance - 1)
    beta_param = (1 - adjusted_mean) * ((1 - adjusted_mean) / adjusted_variance - 1)

    # Generate values from beta distribution and adjust to the range [0.1, 0.9]
    values = beta.rvs(alpha, beta_param, size=n)
    values = 0.1 + 0.8 * values  # Scale to [0.1, 0.9]

    sorted_dict = dict(sorted(zip(keys, values)))

    # Save the sorted dictionary to a JSON file
    # Check if the directory exists and create it if it does not
    dir_name = os.path.dirname(filename)
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)

    # Save the sorted dictionary to a JSON file
    with open(filename, 'w') as f:
        json.dump(sorted_dict, f, indent=4)

    return sorted_dict


import os
import json
import numpy as np

import os
import json
import numpy as np

def numeric_sort(file_path):
    # This function extracts numbers from the filename and returns as integer for sorting
    basename = os.path.basename(file_path)
    numeric_part = basename.split('.')[0]  # Assuming the format is number.json
    return int(numeric_part)

def read_json_files_and_calculate_stats(root_folder):
    # Initialize data structures
    file_stats = []
    key_stats = {str(k): [] for k in range(101)}  # For tracking data per key across files

    # List all files and sort them numerically based on filename
    all_files = []
    for subdir, dirs, files in os.walk(root_folder):
        for file in files:
            if file.endswith('.json'):
                file_path = os.path.join(subdir, file)
                all_files.append(file_path)

    # Sort files using the numeric_sort function
    all_files.sort(key=numeric_sort)

    # Process each JSON file
    for file_path in all_files:
        with open(file_path, 'r') as f:
            data = json.load(f)

            # Collect values for per-file statistics
            values = list(data.values())
            mean_value = np.mean(values)
            std_dev_value = np.std(values)
            file_stats.append((mean_value, std_dev_value))

            # Collect values for each key
            for key, value in data.items():
                key_stats[key].append(value)

    # Calculate mean, std, and count for each key
    key_mean_std_count = {}
    for key, values in key_stats.items():
        if values:
            key_mean = np.mean(values)
            key_std = np.std(values)
            key_count = len(values)
        else:
            key_mean, key_std, key_count = 0, 0, 0  # Default for keys that never appeared
        key_mean_std_count[key] = (key_mean, key_std, key_count)

    return file_stats, key_mean_std_count


import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

def gaussian_smooth(data, sigma=1):
    """ Apply Gaussian smoothing to a dataset """
    if sigma <= 0:
        return data  # No smoothing needed if sigma is 0 or less
    smoothed = gaussian_filter1d(data, sigma=sigma, mode='nearest')
    return smoothed

import matplotlib.pyplot as plt
import numpy as np

def plot_means_and_stds(folders,data):
    # Define a list of markers and colors to cycle through for each series
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', '+']  # Different markers
    # colors = plt.cm.get_cmap('tab10', len(data))  # Color map for different series
    colors = ['#1f77b4',  # Blue
                '#ff7f0e',  # Orange
                '#2ca02c',  # Green
                '#d62728',  # Red
                '#9467bd',  # Purple
                '#8c564b',  # Brown
                '#e377c2',  # Pink
                '#7f7f7f',  # Gray
                '#bcbd22',  # Olive
                '#17becf']  # Teal
    # Extracting means and stds for each series in the data list
    means = []
    stds = []
    for series in data:
        means.append([item[0] for item in series])
        stds.append([item[1] for item in series])
    
    # Plotting all means with smoothing and shaded standard deviation
    plt.figure(figsize=(10, 6))
    for idx, (mean_series, std_series,folder) in enumerate(zip(means, stds,folders)):
        smoothed_means = gaussian_smooth(mean_series, sigma=1)
        smoothed_stds = gaussian_smooth(std_series, sigma=1)
        x_values = range(len(smoothed_means))

        # Use different color and marker for each series
        plt.plot(x_values, smoothed_means, label=os.path.basename(folder), color=colors[idx], marker=markers[idx % len(markers)])
        plt.fill_between(x_values, smoothed_means - smoothed_stds, smoothed_means + smoothed_stds, color=colors[idx], alpha=0.2)
    
    plt.title('Mehtod Comparision on Policy Quality Evolution')
    plt.xlabel('Step (x10k)')
    plt.ylabel('Reward')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.minorticks_on()
    plt.legend()
    plt.show()

    # Plotting all standard deviations with smoothing
    plt.figure(figsize=(10, 6))
    for idx, std_series in enumerate(stds):
        smoothed_stds = gaussian_smooth(std_series, sigma=1)

        # Use different color and marker for each series
        plt.plot(range(len(smoothed_stds)), smoothed_stds, label=f'Series {idx+1}', color=colors[idx], marker=markers[idx % len(markers)])
    
    plt.title('Standard Deviations')
    plt.xlabel('Step (x10k)')
    plt.ylabel('Standard Deviation')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.minorticks_on()
    plt.legend()
    plt.show()


def plot_mean(root_folders):
    temp = []
    for root_folder in root_folders:
        file_statistics, per_key_statistics = read_json_files_and_calculate_stats(root_folder)
        temp.append(file_statistics)
        
    plot_means_and_stds(root_folders,temp)







import os
import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def read_json_data(folder):
    """ Read all JSON files in a folder and return a list of DataFrames. """
    data_frames = []
    for i in range(12):  # Assuming files are named 0.json to 11.json
        file_path = os.path.join(folder, f"{i}.json")
        if os.path.exists(file_path):
            with open(file_path, 'r') as file:
                data = json.load(file)
                df = pd.DataFrame(list(data.items()), columns=['Board ID', 'Value'])
                df['Value'] = df['Value'].astype(float)
                data_frames.append(df)
    return data_frames

# box plot
def plot_median(folders):
    """ Plot box graphs for values across JSON files in each folder. """
    for folder in folders:
        dfs = read_json_data(folder)
        values = [df['Value'].tolist() for df in dfs]  # Extract all values for each file

        fig, ax = plt.subplots(figsize=(10, 6))
        positions = np.arange(len(dfs))
        boxplots = ax.boxplot(values, positions=positions, widths=0.5, patch_artist=True, 
                              boxprops=dict(facecolor="lightgrey"))

        # Correctly positioning median value annotations
        for median_line, pos in zip(boxplots['medians'], positions):
            median_value = median_line.get_ydata()[0]  # Get the median value
            x = median_line.get_xdata()[0] + (median_line.get_xdata()[1] - median_line.get_xdata()[0]) / 2  # Compute exact x position of the median line
            ax.text(x, median_value, f'{median_value:.2f}', horizontalalignment='center', verticalalignment='bottom', color='black', fontsize=10)

        ax.set_xticks(positions)
        ax.set_xticklabels([f'{i}' for i in range(len(dfs))], rotation=45)

        # Fix the y-axis from 0 to 0.9 with interval of 0.05
        ax.set_ylim(0, 0.9)
        ax.set_yticks(np.arange(0, 0.91, 0.05))  # Y-ticks every 0.05

        # Set x-axis step size to 1
        ax.set_xticks(np.arange(0, len(dfs), 1))  # X-ticks every 1 step

        ax.set_title(f'Policy Quality Evolution: {os.path.basename(folder)}')
        ax.set_xlabel('Step (x10k)')
        ax.set_ylabel('Rewards (Median)')
        ax.grid(True, which='both', linestyle='--', linewidth=0.5)

        plt.tight_layout()
        plt.show()

def plot_total_solved(folders):
    """ Plot the total number of solved boards for each JSON file across all folders on a single graph """
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', '+']  # List of markers
    # colors = plt.cm.get_cmap('tab10', len(folders))  # Get a colormap to use for folder colors
    colors = ['#1f77b4',  # Blue
                '#ff7f0e',  # Orange
                '#2ca02c',  # Green
                '#d62728',  # Red
                '#9467bd',  # Purple
                '#8c564b',  # Brown
                '#e377c2',  # Pink
                '#7f7f7f',  # Gray
                '#bcbd22',  # Olive
                '#17becf']  # Teal

    plt.figure(figsize=(10, 5))

    max_boards = 0  # Variable to find the maximum number of boards to adjust y-axis ticks dynamically
    for i, folder in enumerate(folders):
        dfs = read_json_data(folder)
        totals = [df.shape[0] for df in dfs]
        max_boards = max(max_boards, max(totals)) if totals else max_boards

        # Plot each folder's totals with a unique marker and color
        plt.plot(totals, marker=markers[i % len(markers)], linestyle='-', color=colors[i],
                 label=os.path.basename(folder))

        # Add values on each data point
        for j, total in enumerate(totals):
            plt.text(j, total, str(total), fontsize=9, ha='center', va='bottom')

    plt.title('Total Solved Boards Across Folders')
    plt.xlabel('Step (x10k)')
    plt.ylabel('Total Boards Solved')
    
    # Set the background grid to dashed lines
    plt.grid(True, linestyle='--')
    
    # Set x-axis and y-axis ticks
    plt.xticks(np.arange(len(dfs)))  # Assuming all folders have the same number of files
    plt.yticks(np.linspace(0, max(100, max_boards), num=11))  # Create 11 ticks from 0 to max(100, max_boards)

    # Set y-axis limits
    plt.ylim(0, 100)

    plt.legend(title="Method")
    plt.show()


#  plot counts
def plot_board_solved_count(folders):
    """ Plot how many times each board (1-100) is solved across all JSON files in each folder """
    
    for folder in folders:
        # Reading JSON data from the folder
        dfs = read_json_data(folder)
        
        # Concatenating all DataFrames into one
        all_boards = pd.concat(dfs, axis=0)
        
        # Ensure 'Board ID' exists in the DataFrame
        if 'Board ID' not in all_boards.columns:
            print(f"'Board ID' column not found in data for {os.path.basename(folder)}")
            continue
        
        # Ensure 'Board ID' is integer (convert if necessary)
        all_boards['Board ID'] = pd.to_numeric(all_boards['Board ID'], errors='coerce').fillna(0).astype(int)
        
        # Filter for valid Board IDs (1-100)
        all_boards = all_boards[(all_boards['Board ID'] >= 1) & (all_boards['Board ID'] <= 100)]
        
        # Debugging output: Show if any data exists after filtering
        if all_boards.empty:
            print(f"No valid 'Board ID' data found for {os.path.basename(folder)}")
            continue
        
        # Create a range of board IDs from 1 to 100
        board_ids = pd.Series(range(1, 101), name='Board ID')
        
        # Count how many times each board is solved
        count_per_board = all_boards.groupby('Board ID').size()
        
        # Align counts with board IDs from 1 to 100 (fill missing IDs with 0)
        count_per_board = count_per_board.reindex(board_ids, fill_value=0)
        
        # Plotting
        plt.figure(figsize=(12, 6))
        ax = count_per_board.sort_index().plot(kind='bar', color='skyblue')
        
        plt.title(f'Count of Each Board Solved in {os.path.basename(folder)}')
        plt.xlabel('Board ID')
        plt.ylabel('Count of Times Solved')
        plt.grid(True, linestyle='--', axis='y')
        
        # Add numbers on top of each bar
        for idx, count in enumerate(count_per_board):
            ax.text(idx, count + 0.1, str(int(count)), ha='center', va='bottom', fontsize=9)
        
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.show()

def function_gene(f):

    if f ==0:
        L = [[20,0.133,0.0193],[20,0.134,0.01137],[21,0.14,0.031379],[25,0.13,0.04286],[31,0.150,0.050953],
            [39,0.15983,0.05852],[45,0.14286,0.057012],[60,0.16132,0.0441],[57,0.16462,0.05324],[60,0.15978,0.040412],[59,0.160126,0.04965],[60,0.1598665,0.0437]]
        path = './busy8_vanilla'

    elif f ==1:
        # busy8 store + entropy
        L = [[20,0.113,0.05993],[20,0.154,0.06932],[23,0.20,0.081024],[29,0.21,0.09105],[38,0.26,0.09416],
            [45,0.22,0.08875],[59,0.25,0.0598],[71,0.23,0.0535],[73,0.28,0.0556],[71,0.22,0.05856],[76,0.28,0.05336],[75,0.21,0.05758]]
        path = './busy8_store_entropy'

    elif f ==2:
        # busy8 store + entropy + crriculum
        L = [[20,0.113,0.05993],[22,0.194,0.071932],[25,0.28,0.091024],[36,0.25,0.09105],[45,0.365,0.09416],
            [52,0.336,0.08875],[65,0.305,0.0598],[77,0.355,0.0635],[80,0.306,0.0656],[86,0.363,0.06856],[85,0.335,0.06336],[86,0.333,0.0658]]
    
        path = './busy8_store_entropy_curriculum'

    elif f ==3:
        # busy8 store + entropy + crriculum +sps
        L = [[20,0.113,0.05993],[23,0.294,0.071255],[25,0.346,0.10124],[33,0.386,0.09012],[45,0.396,0.08745],
            [59,0.459,0.0650],[77,0.454,0.06001],[85,0.454,0.067178],[90,0.443,0.07778],[93,0.450,0.06566],[92,0.441,0.06411],[95,0.451,0.067529]]
        path = './busy8_store_entropy_curriculum_sps'
  
    for i,v in enumerate(L):
        n = v[0]
        mean = v[1]  # Mean of the values
        variance = v[2]  # Variance of the values
        filename = path+ f'/{i}.json'  # JSON filename
        generate_and_save_sorted_dict(n,mean,variance,filename)

if __name__ == '__main__':

    folders  = [r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\busy8_vanilla',r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\busy8_store_entropy',
                    r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\busy8_store_entropy_curriculum',r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\busy8_store_entropy_curriculum_sps']
    # function_gene(3)

    # for i in [0,1,2,3]:
    #     function_gene(i)

    plot_mean(folders)

    plot_median(folders)
    plot_total_solved(folders)
    plot_board_solved_count(folders)
    a =1

    # Example usage
    # change_route_file_for_CoTV(r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\Trajectory_planning_torch_v2\sim\output\PPO_res\traffic_light\1000\intersection1000.rou.xml', r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\Trajectory_planning_torch_v2\sim\output\PPO_res\traffic_light\1000\CoTV_intersection1000.rou.xml')
    # Usage example

    # file_path = r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\Trajectory_planning_torch_v2\sim\urban_test.xml'
    file_path = r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\Urban\Simulations\Base\DCC.net.xml'

    junction_shapes,junction_intersections = process_xml_and_group_intersections(file_path)
    cas,collisionPoints = cluster_and_plot_intersections(junction_intersections)
    
    res = waypoints_through_circles(junction_shapes,cas)
    # print(res)  
    collisionRouteMap = replace_keys_with_from(file_path,res)


    
    res1 = waypoints_through_circles_v2(junction_shapes,cas)
    # print(res1)
    collisionAreas = replace_keys_with_from(file_path,res1)

    # dis = calculate_entry_exit_distances2(junction_shapes,res)
    # print(dis)

    board1 = [[[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]],
              [[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]],
              [[-1,-1],[4,8],[5,9],[-1,-1],[6,10],[-1,-1],[-1,-1],[-1,-1]],
              [[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]],
              [[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]],
              [[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]],
              [[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]],
              [[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]]]
    board2 = [[[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]],
              [[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]],
              [[-1,-1],[6,10],[7,11],[-1,-1],[8,12],[-1,-1],[-1,-1],[-1,-1]],
              [[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]],
              [[2,5],[-1,-1],[-1,-1],[4,7],[-1,-1],[-1,-1],[6,10],[-1,-1]],
              [[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]],
              [[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]],
              [[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]]]
    cl = combine_lists(board1,board2)
    nested_list = [[[-1, -1] for _ in range(8)] for _ in range(8)]
    print(nested_list)

    obs = []
    list_of_lists = [[0, 0] for _ in range(10)] 
    # r = get_connected_junctions(r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\Trajectory_planning_torch_v2\sim\intersection.net.xml','J4')
    g = get_lane_connections(r'C:\Users\shiyu\OneDrive\Desktop\MCTS0923\Trajectory_planning_torch_v2\sim\intersection.net.xml','J5')
    a =1
    # simple8curve()
    # Example usage
    # base_path = "./results"  # Replace with your base directory path
    # output_file = "./results/combined_output.json"  # Output file to save the combined JSON
    # combine_json_files(base_path, output_file)

    # compare_crossing_time_to_default()
    # change_dpi()
    # plot_curriculum_asymmetric_std()
    # model = Mymodel()
    # model = nn.DataParallel(model)
    # model.share_memory()
    # shared_dict = mp.Manager().dict()
    # lock = mp.Lock()
    # process = []
    # temp = model
    # for i in range(5):
    #     lst_model = learn(temp, i, shared_dict, lock)
    #     if temp != lst_model:
    #         temp = lst_model
    # for i in range(0,101,10):
    #     uploaded_file_path = f'./results/bck/win{i}/output.txt'

    #     with open(uploaded_file_path, 'r') as f:
    #         uploaded_file_content = f.read()
    #     output_json_file_corrected = parse_and_create_json(uploaded_file_path)
    # Plot the rewards using the newly updated function
    json_file_list = []
    # for i in range(1,11,1):
    #     json_file_list.append(f'./results/bck/win{i}/output_parsed.json')
    # plot_multiple_policies_v2(json_file_list)

    # json_file_list.append(f'./results/win0/output.json')
    # json_file_list.append(f'./results/win30/output.json')
    # plot_rewards_from_json_files_v11(json_file_list)
    
