import numpy as np
import matplotlib.pyplot as plt
import collections
cmap = plt.get_cmap('tab20')  # Get the 'tab20' colormap
colors = [cmap(i) for i in np.linspace(0, 1, 20)]  # Generate 20 colors
colors = [
    '#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6', '#bcf60c', '#fabebe', 
    '#008080', '#e6beff', '#ffcac8', '#800000', '#aaffc3', '#808000', '#ffd8b1', '#000075', '#808080', 
    '#ffffff', '#000000', '#0df9eb', '#0f7b8d', '#5d5c61', '#9c6644', '#5b9aa0', '#d64161', '#ff7b7b', '#17b978'
]
count  =0
evl_dict = collections.defaultdict(list)
# Open the file in read mode ('r')
with open('./evaluation_meta.txt', 'r') as file:
    policy_number = 0
    # Iterate over each line in the file
    for line in file:
        # Print each line
        content = line.split(':')
        if (str(content[0]).split(' '))[0]=='evaluate':
            policy_number = int(content[1])
            
        if content[0]== 'win':
            key = int((str(content[1]).split(','))[0])
            value = float(content[2])
            evl_dict[policy_number].append([key,value])
        if content[0]== 'lose':
            key = int((str(content[1]).split(','))[0])
            value = int(-1)
            evl_dict[policy_number].append([key,value])

# for key,value in evl_dict.items():
#     x = [int(b[0]) for b in value]
#     y = [b[1] for b in value]

#     plt.bar(x, y, edgecolor='black',color = colors[count],label = key,alpha=0.2)
#     plt.bar(x, y, color='none', edgecolor='black')
#     plt.xticks(np.arange(min(x), max(x)+1, 1))
#     plt.xlabel('evaluation boards')
#     plt.ylabel('rewards')
#     plt.title('Collection policy result')
#     plt.legend(fontsize='5', loc='lower right')
#     count+=1

# plt.legend(fontsize='5', loc='lower right')
# plt.savefig('./collection_results.png',dpi=1000)

for key,value in evl_dict.items():
    x = [int(b[0]) for b in value]
    y = [b[1] for b in value]

    plt.bar(x, y, edgecolor='black',color = colors[count],label = key,alpha=0.2)
    plt.bar(x, y, color='none', edgecolor='black')
    plt.xticks(np.arange(min(x), max(x)+1, 1))
    plt.xlabel('evaluation boards')
    plt.ylabel('rewards')
    plt.title(f'policy_{key} result')
    plt.legend(fontsize='5', loc='lower right')
    plt.savefig(f'./independ_policy{key}_results.png',dpi=1000)
    plt.cla()
    count+=1
   
# evl_dict2 = collections.defaultdict(list)
# for key,value in evl_dict.items():
#     for b in value:
#         evl_dict2[int(b[0])].append(float(b[1]))

# for key,values in evl_dict2.items():
#     x = [i+1 for i in range(len(values))]
#     plt.bar(x, values, edgecolor='black',color = colors[count])
 
#     plt.xticks(np.arange(min(x), max(x)+1, 1))
#     plt.xlabel('policy')
#     plt.ylabel('rewards')
#     plt.title(f'board {key}solution')
#     plt.legend(fontsize='5', loc='lower right')
#     plt.savefig(f'./board {key}solution.png')
#     plt.cla()
#     count+=1
#     a =1
 
a =1
