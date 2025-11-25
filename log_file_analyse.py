with open("./2023_08_16_17_17_10_log.txt", "r") as file:
    logs = file.readlines()

boards_info = {}
current_iteration = -1

for log in logs:
    # Extract the current iteration from logs
    if "Starting Iter" in log:
        current_iteration = int(log.split("#")[1].split(" ")[0])

    # Process logs with rewards to update board info
    if "reward_" in log:
        parts = log.split("_")
        board_num = int(parts[1])
        
        # Extracting reward
        reward_str = parts[5].split(",")[0]
        reward = float(reward_str)
        
        # Check if the board is already in the dictionary
        if board_num not in boards_info:
            boards_info[board_num] = {"solved": False, "best_reward": -float('inf'), "best_iteration": -1}
        
        # Update the board info
        if reward > 0:
            boards_info[board_num]["solved"] = True
        if reward > boards_info[board_num]["best_reward"]:
            boards_info[board_num]["best_reward"] = reward
            boards_info[board_num]["best_iteration"] = current_iteration

solved_boards = [board for board, info in boards_info.items() if info["solved"]]
unsolved_boards = [board for board, info in boards_info.items() if not info["solved"]]
best_iteration_for_solved_boards = {board: info["best_iteration"] for board, info in boards_info.items() if info["solved"]}


print(f'solved_boards:{solved_boards}')
print(f'unsolved_boards:{unsolved_boards}')
print(f'best_iteration_for_solved_boards:{best_iteration_for_solved_boards}')